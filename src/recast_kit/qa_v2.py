"""Technical QC, optional perceptual diagnostics, and hash-bound release."""
import json
import subprocess
from contextlib import closing
from fractions import Fraction
from pathlib import Path

import numpy as np

from .finish_v2 import delivery_frames
from .masks import read_rgb_video
from .media import _ffprobe_json, probe_video, sha256_file
from .pipeline_v2 import copy_verified, read_json

DECISIONS = ('accept', 'reject_generation', 'reject_track', 'reject_matte', 'reject_timing')


def verify_candidate(path, source, expected_frames=None, fps=30):
    path, source = Path(path), Path(source)
    expected = probe_video(source)
    actual = probe_video(path)
    raw = next(stream for stream in _ffprobe_json(path)['streams']
               if stream['codec_type'] == 'video' and not stream.get('disposition', {}).get('attached_pic'))
    if any(Fraction(raw.get(rate, '0/1')) != fps for rate in ('avg_frame_rate', 'r_frame_rate')):
        raise ValueError(f'Candidate must be exactly {fps} fps')
    count = delivery_frames(source, fps) if expected_frames is None else expected_frames
    if actual['frames'] != count or abs(actual['duration'] - expected['duration']) > 1/fps + 1e-6:
        raise ValueError('Candidate frame count or duration does not match the source timeline')
    if (actual['width'], actual['height']) != (expected['width'], expected['height']):
        raise ValueError('Candidate display dimensions differ from the source')
    if actual['has_audio'] != expected['has_audio']:
        raise ValueError('Candidate audio presence differs from the source')
    if actual['has_audio']:
        def offset(info):
            return ((info['audio_start_time'] or 0.) - info['start_time'])
        if abs(offset(actual) - offset(expected)) > 1/fps + .012:
            raise ValueError('Candidate audio offset differs from the source')
        if expected['audio_duration'] and actual['audio_duration']:
            target_end = min(expected['duration'], offset(expected) + expected['audio_duration'])
            if abs(offset(actual) + actual['audio_duration'] - target_end) > 1/fps + .045:
                raise ValueError('Candidate audio end differs from the source')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2',
                    '-i', str(path), '-map', '0:v:0', '-map', '0:a:0?', '-f', 'null', '-'], check=True)
    return {'sha256': sha256_file(path), 'video': actual, 'full_decode': True}


def validate_review(review, actual_sha):
    if review.get('decision') not in DECISIONS or review.get('candidate_sha256') != actual_sha:
        raise ValueError('Review decision must match the exact candidate SHA-256')
    return review['decision']


def publish_candidate(job, candidate, expected, review_path, output):
    if not Path(review_path).is_file():
        return None
    if sha256_file(candidate) != expected:
        raise ValueError('Candidate content no longer matches its technical report')
    if validate_review(read_json(review_path), expected) != 'accept':
        return None
    names = [job['source'], *job.get('aliases', [])]
    targets = [Path(output) / name for name in names]
    for target in targets:
        if target.is_file() and sha256_file(target) != expected:
            raise ValueError(f'Existing delivery has different content: {target}')
    return [{'name': name, 'sha256': copy_verified(candidate, target, expected)}
            for name, target in zip(names, targets)]


def _summary(values):
    if not values:
        return None
    return {'mean': float(np.mean(values)), 'p05': float(np.percentile(values, 5)),
            'p95': float(np.percentile(values, 95)), 'max': float(max(values))}


def _face_components(qa):
    import cv2

    detector = cv2.FaceDetectorYN.create(str(qa['yunet']), '', (320, 320))
    if qa.get('arcface'):
        from insightface.model_zoo import get_model
        from insightface.utils.face_align import norm_crop

        recognizer = get_model(str(qa['arcface']), providers=['CPUExecutionProvider'])
        recognizer.prepare(ctx_id=-1)

        def extract(image, face):
            crop = norm_crop(image, landmark=face[4:14].reshape(5, 2), image_size=112)
            return recognizer.get_feat(crop).ravel()
    else:
        recognizer = cv2.FaceRecognizerSF.create(str(qa['sface']), '')

        def extract(image, face):
            return recognizer.feature(recognizer.alignCrop(image, face)).ravel()

    return detector, extract


def face_scores(candidate, qa, seams):
    import cv2
    detector, extract = _face_components(qa)

    def embedding(bgr):
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = detector.detect(bgr)
        if faces is None or len(faces) != 1:
            return None
        feature = extract(bgr, faces[0])
        return feature / max(float(np.linalg.norm(feature)), 1e-12)

    gallery = []
    for path in qa['gallery']:
        reference = cv2.imread(str(path))
        value = embedding(reference) if reference is not None else None
        if value is None:
            raise ValueError(f'Expected one detectable reference face in gallery image {path}')
        gallery.append(value)
    if not gallery:
        raise ValueError('SFace requires at least one reference gallery image')
    info = probe_video(candidate)
    width, height = info['width'], info['height']
    scale = min(1, 640 / max(width, height))
    frames_checked = set(range(0, info['frames'], 5)) | {
        frame for point in seams for frame in range(point - 2, point + 3) if 0 <= frame < info['frames']
    }
    scores = {}
    with closing(read_rgb_video(candidate, max(1, round(width * scale)),
                                max(1, round(height * scale)))) as frames:
        for index, frame in enumerate(frames):
            if index in frames_checked:
                vector = embedding(np.ascontiguousarray(frame[:, :, ::-1]))
                if vector is not None:
                    scores[index] = float(max(reference @ vector for reference in gallery))
    return {'model': 'ArcFace' if qa.get('arcface') else 'SFace', 'coverage': len(scores) / len(frames_checked), 'sample_count': len(frames_checked),
            'scores': _summary(list(scores.values())), 'seams': [
                {'frame': point, 'before': scores.get(point - 1), 'after': scores.get(point + 1)}
                for point in seams]}


def background_drift(candidate, source, source_matte, render_size, seams):
    import cv2

    from .batch import _restore_canvas
    info = probe_video(source)
    scale = min(1, 320 / max(info['width'], info['height']))
    size = (max(1, round(info['width'] * scale)), max(1, round(info['height'] * scale)))
    # Restore the exact crop before reducing to QA resolution to exclude the
    # subject in the same coordinates as the delivered source background.
    points = set(range(0, delivery_frames(source), 5)) | {p for seam in seams for p in (seam - 1, seam + 1)}
    scores = {}
    with (closing(read_rgb_video(candidate, *size)) as candidates,
          closing(read_rgb_video(source, *size, fps=30)) as sources,
          closing(read_rgb_video(source_matte, *render_size, fps=30)) as masks):
        for index, (out, original, matte) in enumerate(zip(candidates, sources, masks)):
            if index not in points:
                continue
            subject = _restore_canvas(matte[:, :, 0], size, mask=True) > 127
            background = ~cv2.dilate(subject.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)).astype(bool)
            if np.count_nonzero(background) < .05 * background.size:
                continue
            a, b = (cv2.cvtColor(item.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)
                    for item in (out, original))
            delta = (a[background] - b[background]).mean(axis=0)
            scores[index] = [round(float(value), 4) for value in delta]
    return {'samples': scores, 'delta_l': _summary([abs(value[0]) for value in scores.values()])}


def raft_warping(candidate, checkpoint, seams):
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import raft_small
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = raft_small(weights=None, progress=False).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    info = probe_video(candidate)
    width, height = info['width'], info['height']
    factor = min(1, 384 / max(width, height))
    width, height = (max(128, round(side * factor / 8) * 8) for side in (width, height))
    grid_y, grid_x = torch.meshgrid(torch.arange(height, device=device),
                                    torch.arange(width, device=device), indexing='ij')
    scores = {}
    points = {p for s in seams for p in range(s - 2, s + 3)} | set(range(1, info['frames'], 15))
    previous = None
    with torch.inference_mode(), closing(read_rgb_video(candidate, width, height)) as frames:
        for index, frame in enumerate(frames):
            pixel = torch.from_numpy(frame.copy()).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1
            if previous is not None and index in points:
                flow = model(previous, pixel)[-1][0]
                x = (grid_x + flow[0]) * 2 / (width - 1) - 1
                y = (grid_y + flow[1]) * 2 / (height - 1) - 1
                valid = (x.abs() <= 1) & (y.abs() <= 1)
                if valid.any():
                    warped = F.grid_sample(pixel, torch.stack((x, y), dim=-1)[None], align_corners=True)
                    scores[index] = float((warped - previous).abs()[0, :, valid].mean() / 2)
            previous = pixel
    return {'samples': scores, 'summary': _summary(list(scores.values()))}


def diagnostics(candidate, source, prepared, index_points, qa):
    seams = [round(point * 30 / prepared['fps']) for point in index_points]
    report = {'seams': seams, 'face': {'status': 'unconfigured'}, 'motion': {'status': 'unconfigured'}}
    if qa.get('gallery'):
        report['face'] = face_scores(candidate, qa, seams)
    if qa.get('raft'):
        report['motion'] = raft_warping(candidate, qa['raft'], seams)
    if qa.get('lab'):
        report['background'] = background_drift(candidate, source, prepared['source_matte'],
                                                tuple(prepared['target']), seams)
    if qa.get('dover_command'):
        try:
            process = subprocess.run(
                [part.format(input=str(candidate)) for part in qa['dover_command']],
                check=True, capture_output=True, text=True, timeout=900)
            report['dover'] = {'status': 'advisory', 'scores': json.loads(process.stdout)}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            report['dover'] = {'status': 'unavailable', 'error': str(error)}
    return report
