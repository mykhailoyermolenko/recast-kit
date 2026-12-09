"""Seeded SAM video tracking without area-based subject switching."""
from contextlib import closing

import numpy as np
from PIL import Image

from .masks import SamTracker, read_rgb_video
from .media import probe_video


def select_track(frames, seed, *, min_iou=.25, margin=.10):
    track = None
    for index, candidates in enumerate(frames):
        candidates = [(tid, mask) for tid, mask in candidates if mask.any()]
        if index == 0:
            if seed is None:
                if len(candidates) != 1:
                    raise ValueError('First-frame subject is ambiguous. Provide an approved subject seed.')
                track = candidates[0][0]
            else:
                def score(mask):
                    return np.count_nonzero(mask & seed) / np.count_nonzero(mask | seed)

                matches = sorted(((score(mask), tid) for tid, mask in candidates), reverse=True)
                if not matches or matches[0][0] < min_iou:
                    raise ValueError('No first-frame track overlaps the approved subject seed')
                if len(matches) > 1 and matches[0][0] - matches[1][0] < margin:
                    raise ValueError('First-frame match to the approved subject seed is ambiguous')
                track = matches[0][1]
        selected = {tid: mask for tid, mask in candidates}.get(track)
        if selected is None:
            raise ValueError(f'Subject track {track} missing at frame {index}. Review or provide an explicit mask.')
        yield selected


def _seed_mask(path, size, content):
    from .media import _fit_size
    with Image.open(path) as image:
        mask = image.convert('L')
        if mask.size == content and content != size:
            width, height = _fit_size(*content, *size)
            fitted = Image.new('L', size, 0)
            fitted.paste(mask.resize((width, height), Image.Resampling.NEAREST),
                         ((size[0] - width) // 2, (size[1] - height) // 2))
            mask = fitted
        if mask.size != size:
            raise ValueError('Subject seed dimensions must match source or prepared canvas')
        return np.asarray(mask) > 127


class SubjectTracker:
    def __init__(self, repo, checkpoint):
        self.repo = repo
        self.checkpoint = checkpoint
        self.sam = None

    def segment(self, video, *, source, seed=None, override=None):
        info = probe_video(video)
        size = (info['width'], info['height'])
        if override is not None:
            matte = probe_video(override)
            if ((matte['width'], matte['height']) != size or matte['frames'] != info['frames']
                    or abs(matte['fps'] - info['fps']) > .001):
                raise ValueError('Explicit subject mask must match the full normalized timeline and canvas')
            with closing(read_rgb_video(override, *size)) as frames:
                masks = np.stack([frame[:, :, 0] > 127 for frame in frames])
            if not np.all(masks.any(axis=(1, 2))):
                raise ValueError('Explicit subject mask contains empty frames')
            return masks
        if self.sam is None:
            self.sam = SamTracker(self.repo, self.checkpoint)
        predictor = self.sam.predictor
        predictor.inference_state = {}
        if hasattr(predictor, 'dataset'):
            predictor.dataset = None
        original = probe_video(source) if seed else None
        label = (_seed_mask(seed, size, (original['width'], original['height'])) if seed else None)

        def candidates():
            import cv2
            results = predictor(source=str(video), text=['person'], stream=True)
            try:
                for result in results:
                    if result.masks is None:
                        yield []
                        continue
                    masks = result.masks.data.cpu().numpy()
                    ids = result.boxes.id
                    if ids is None:
                        raise ValueError('Pinned SAM tracker did not return stable object IDs')
                    yield [(int(tid), cv2.resize(mask.astype(np.float32), size) > .5)
                           for tid, mask in zip(ids.cpu().numpy(), masks)]
            finally:
                results.close()

        iterator = candidates()
        try:
            masks = list(select_track(iterator, label))
        finally:
            iterator.close()
        if len(masks) != info['frames']:
            raise ValueError(f'Subject tracker returned {len(masks)} of {info["frames"]} frames')
        return np.stack(masks)

    def close(self):
        if self.sam is not None:
            self.sam.close()
            self.sam = None


def blur_face(frame, subject, bbox, *, padding=.25, sigma=1.5):
    from PIL import ImageFilter
    x, y, w, h = bbox
    height, width = subject.shape
    left = max(0, int(x - w * padding))
    top = max(0, int(y - h * padding))
    right = min(width, int(x + w * (1 + padding)))
    bottom = min(height, int(y + h * (1 + padding)))
    result = frame.copy()
    if right <= left or bottom <= top:
        return result
    region = np.s_[top:bottom, left:right]
    rgb = Image.fromarray(frame[region])
    soft = np.asarray(rgb.filter(ImageFilter.GaussianBlur(sigma)))
    result[region] = np.where(subject[region][..., None], soft, frame[region])
    return result


def blur_conditioning(case, prepared, model):
    """Edit the normalized driving RGB while leaving SAM and source media intact."""
    import cv2

    from .masks import write_rgb_video

    width, height = prepared['target']
    detector = cv2.FaceDetectorYN.create(str(model), '', (width, height), score_threshold=.35)
    output = case / 'blurred.mp4'
    counts = [0, 0]

    def frames():
        last = None
        with (closing(read_rgb_video(case / 'normalized.mp4', width, height)) as video,
              closing(read_rgb_video(case / 'source_matte.mp4', width, height)) as mattes):
            for frame, matte in zip(video, mattes, strict=True):
                subject = matte[:, :, 0] > 127
                _, faces = detector.detect(np.ascontiguousarray(frame[:, :, ::-1]))
                selected = []
                for face in () if faces is None else faces:
                    x, y, w, h = np.rint(face[:4]).astype(int)
                    region = subject[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]
                    if region.size and np.count_nonzero(region) / region.size >= .65:
                        selected.append((x, y, w, h))
                last = blur_face(frame, subject, selected[0]) if len(selected) == 1 else frame
                counts[0] += len(selected) == 1
                counts[1] += 1
                yield last
        if counts[1] != prepared['frames']:
            raise ValueError('Source and face blur timeline disagree')
        for _ in range(prepared['padded_frames'] - prepared['frames']):
            yield last

    write_rgb_video(output, frames(), width, height, fps=prepared['fps'])
    if not counts[0]:
        raise ValueError('Source face blur found no unambiguous face within the tracked subject')
    output.replace(case / 'rendered_v2.mp4')
    return {'blurred_frames': counts[0], 'source_frames': counts[1]}
