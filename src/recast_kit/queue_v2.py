"""Resident Colab queue with durable preparation, window checkpoints, and review."""
import fcntl
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .batch import Budget, prepare_case
from .config import SUBJECT_RGB
from .engine_v2 import WindowEngine, stack_identity
from .finish_v2 import delivery_frames, finish_candidate, finishing_inputs
from .jobs import atomic_json, resolve_source
from .masks import read_rgb_video, write_rgb_video
from .media import sha256_file
from .pipeline_v2 import (
    WindowJournal,
    copy_verified,
    digest,
    next_attempt,
    planned_windows,
    read_json,
    select_window_length,
    settings_for,
    stage_keys,
    validate_v2,
    window_seed,
)
from .qa_v2 import diagnostics, publish_candidate, validate_review, verify_candidate
from .track_v2 import SubjectTracker, blur_conditioning


class PauseRendering(Exception):
    pass


class RestartWorker(Exception):
    pass


@dataclass
class Entry:
    job: dict
    source: Path
    profile: dict
    profile_name: str
    finishing: dict
    keys: dict
    case: Path
    prepared_root: Path
    render_root: Path
    finish_root: Path
    assets: dict
    state: dict

    @property
    def candidate(self):
        return self.finish_root / 'candidate.mp4'

    @property
    def review(self):
        return self.finish_root / 'review.json'


def _read_record(path):
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@contextmanager
def _worker_lock(checkpoint):
    # flock on local scratch is stable even when Drive is mounted via FUSE.
    lock = Path(tempfile.gettempdir()) / f'recast-v2-{digest(str(checkpoint.resolve()))[:20]}.lock'
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another RecastKit worker is using {checkpoint}') from error
        yield


def _asset(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Asset is missing or escapes the reference root: {name}')
    return path


def _job_assets(job, refs):
    assets = {'reference': _asset(refs, job['reference'])}
    for key in ('subject_seed', 'subject_mask', 'face_blur_model'):
        if job.get(key):
            assets[key] = _asset(refs, job[key])
    for index, pair in enumerate(job.get('additional_refs', [])):
        for key in ('image', 'mask'):
            assets[f'additional_{index}_{key}'] = _asset(refs, pair[key])
    return assets


def _finishing_config(job, manifest, refs):
    finishing = dict(manifest['finishing'][job['finish']])
    for name in ('alpha', 'matte_seed', 'clean_plate', 'occlusion', 'contact_matte', 'shadow_matte',
                 'subject_mask_delivery', 'foreground_grade', 'foreground_grain'):
        if name in job:
            finishing[name] = job[name]
    lineage = dict(finishing)
    for key, file in finishing_inputs(finishing).items():
        path = _asset(refs, file)
        lineage[key] = sha256_file(path)
        finishing[key] = str(path)
    for key in ('matte_command', 'vsr_command', 'gimm_command'):
        if finishing.get(key) and not finishing.get(f'{key}_assets'):
            raise ValueError(f'{key} requires a list of pinned adapter assets')
        if finishing.get(key):
            files = [_asset(refs, item) for item in finishing[f'{key}_assets']]
            lineage[f'{key}_assets'] = [sha256_file(file) for file in files]
            finishing[key] = [part.replace('{refs}', str(refs)) for part in finishing[key]]
    lineage['code'] = sha256_file(Path(__file__).with_name('finish_v2.py'))
    return finishing, lineage


def _entry(job, manifest, source, refs, work, checkpoint, paths, stack_resolver, phase):
    assets = _job_assets(job, refs)
    finish, metadata = _finishing_config(job, manifest, refs)
    qa = _qa_config(manifest, refs)
    metadata['qa'] = {
        name: sha256_file(value) if isinstance(value, Path) else
        [sha256_file(path) for path in value] if name in ('gallery', 'dover_assets') else value
        for name, value in qa.items()
    }
    metadata['qa_code'] = sha256_file(Path(__file__).with_name('qa_v2.py'))
    hashes = {name: sha256_file(path) for name, path in assets.items()}
    hashes['prep_code'] = [sha256_file(Path(__file__).with_name(name))
                           for name in ('queue_v2.py', 'batch.py', 'track_v2.py', 'masks.py', 'media.py')]
    hashes['sam'] = paths.get('sam3_sha256') if 'subject_mask' not in assets else None
    state = {'job_id': job['id'], 'source': job['source'], 'status': 'pending',
             'candidate_attempts': []}
    base = manifest['profiles'][job['profile']]['seed']
    rejected = []
    while True:
        attempt = next_attempt(rejected, job['profile'], job.get('alternate'), base)
        if attempt is None:
            state['status'] = 'review_blocked'
            break
        profile_name, seed = attempt
        profile = {**manifest['profiles'][profile_name], 'seed': seed}
        if profile.get('adaptive_windows'):
            frames = delivery_frames(source, profile['render_fps'])
            profile['segment_len'] = select_window_length(frames, profile)
        generation = {} if phase == 'prepare' else stack_resolver(paths, profile['stack'])
        keys = stage_keys(job, profile, hashes, generation, metadata)
        root = checkpoint / 'candidates' / job['id'] / keys['finish']
        candidate = root / 'candidate.mp4'
        review = root / 'review.json'
        certificate = _read_record(root / 'candidate.json')
        state.update(profile=profile_name, seed=seed, fingerprint=keys['render'],
                     candidate=str(candidate), review=str(review), attempt=len(rejected) + 1)
        if certificate and candidate.is_file() and sha256_file(candidate) == certificate.get('sha256'):
            state.update(candidate_sha256=certificate['sha256'], video=certificate['video'],
                         status='pending_review')
            if review.is_file():
                decision = validate_review(read_json(review), certificate['sha256'])
                state['review_decision'] = decision
                if decision != 'accept':
                    rejected.append({'review': decision, 'profile': profile_name, 'seed': seed,
                                     'candidate_sha256': certificate['sha256']})
                    state['candidate_attempts'] = rejected.copy()
                    if next_attempt(rejected, job['profile'], job.get('alternate'), base):
                        for key in ('candidate_sha256', 'review_decision', 'video'):
                            state.pop(key, None)
                        state['status'] = 'pending'
                    continue
        break
    return Entry(job, source, profile, profile_name, finish, keys,
                 work / 'cases' / job['id'] / keys['prepare'],
                 checkpoint / 'prepared' / job['id'] / keys['prepare'],
                 checkpoint / 'windows' / job['id'] / keys['render'],
                 root, assets, state)


def _additional_reference(image, mask, target, destination, index):
    with Image.open(image) as item, Image.open(mask) as matte:
        rgb = item.convert('RGB')
        if rgb.size != matte.size:
            raise ValueError('Additional reference image and mask dimensions differ')
        encoded = np.asarray(matte.convert('RGB'))
        colors = (encoded == SUBJECT_RGB).all(axis=-1)
        if colors.any() and not np.any(encoded[~colors]):
            alpha = Image.fromarray(colors.astype(np.uint8) * 255)
        else:
            alpha = matte.convert('L')
        rgb.putalpha(alpha)
        destination.mkdir()
        source = destination / 'reference-rgba.png'
        rgb.save(source)
    from .masks import reference_inputs
    reference_inputs(source, destination, target)
    names = {'image': f'additional_{index}.png', 'mask': f'additional_{index}_mask.png'}
    (destination / 'ref.png').replace(destination.parent / names['image'])
    (destination / 'ref_mask.png').replace(destination.parent / names['mask'])
    source.unlink()
    destination.rmdir()
    return names


def _prepare(entry, tracker):
    existing = _read_record(entry.prepared_root / 'prepared.json')
    required = {'normalized.mp4', 'rendered_v2.mp4', 'source_matte.mp4', 'replace_mask.mp4',
                'ref.png', 'ref_mask.png', 'prompt.txt'}
    for index in range(len(entry.job.get('additional_refs', []))):
        required.update((f'additional_{index}.png', f'additional_{index}_mask.png'))
    entry.case.mkdir(parents=True, exist_ok=True)
    if existing.get('fingerprint') == entry.keys['prepare'] and set(existing.get('artifacts', {})) == required:
        try:
            for name, expected in existing['artifacts'].items():
                artifact = entry.prepared_root / name
                if sha256_file(artifact) != expected:
                    raise ValueError(f'Prepared artifact checksum mismatch: {name}')
                copy_verified(artifact, entry.case / name, expected)
            return existing
        except (OSError, ValueError):
            pass

    class CaseTracker:
        def segment(self, video):
            return tracker.segment(video, source=entry.source, seed=entry.assets.get('subject_seed'),
                                   override=entry.assets.get('subject_mask'))
    with tempfile.TemporaryDirectory(prefix='recast-prepare-', dir=entry.case.parent) as temporary:
        scratch = Path(temporary)
        prepared = prepare_case(
            entry.job, entry.source, entry.assets['reference'], scratch, settings_for(entry.profile),
            CaseTracker(), final_padded_frame=lambda frames: planned_windows(frames, entry.profile)[-1].end,
        )
        if 'face_blur_model' in entry.assets:
            prepared['face_blur'] = blur_conditioning(scratch, prepared, entry.assets['face_blur_model'])
        prepared['additional_refs'] = [
            _additional_reference(entry.assets[f'additional_{index}_image'],
                                  entry.assets[f'additional_{index}_mask'],
                                  tuple(entry.job['target']), scratch / f'additional-{index}', index)
            for index in range(len(entry.job.get('additional_refs', [])))
        ]
        prepared['fingerprint'] = entry.keys['prepare']
        prepared['artifacts'] = {}
        for name in sorted(required):
            expected = copy_verified(scratch / name, entry.prepared_root / name)
            copy_verified(scratch / name, entry.case / name, expected)
            prepared['artifacts'][name] = expected
        atomic_json(entry.prepared_root / 'prepared.json', prepared)
    return prepared


def _render(entry, prepared, journal, specs, saved, budget, engine, remaining_windows, seconds_per_window):
    loaded = len(saved)
    if loaded == len(specs):
        return saved
    overlap = entry.profile['overlap']
    width, height = tuple(prepared['target'])
    fps = entry.profile['render_fps']
    tail = np.load(journal.paths(loaded - 1)[1], allow_pickle=False) if loaded else None
    estimate = seconds_per_window or 600 * entry.profile['steps'] / 8 * (
        2 if entry.profile['guidance'] > 1 else 1)
    if not budget.can_start(estimate) or remaining_windows[0] == 0:
        raise PauseRendering('Session or window budget reached')
    marked = time.perf_counter()

    def commit(index, frames, metrics):
        nonlocal marked
        window = specs[index]
        total = window.end - window.start
        if frames.shape != (3, total, height, width) or not np.isfinite(frames).all():
            raise ValueError(f'Generated window {index} has invalid dimensions or pixels')
        elapsed = time.perf_counter() - marked
        with tempfile.TemporaryDirectory(prefix='recast-window-', dir=entry.case) as directory:
            video, anchor = (Path(directory) / name for name in ('segment.mkv', 'anchor.npy'))
            cropped = frames[:, window.discard:].transpose(1, 2, 3, 0)
            write_rgb_video(video, (np.rint((pixel.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
                                    for pixel in cropped), width, height, fps=fps)
            np.save(anchor, np.ascontiguousarray(frames[:, -overlap:], dtype=np.float32),
                    allow_pickle=False)
            journal.commit(index, video, anchor, {**metrics, 'generation_wall_seconds': elapsed,
                                                   'seed': window_seed(entry.profile['seed'], index)})
        if remaining_windows[0] is not None:
            remaining_windows[0] -= 1
        if index + 1 < len(specs) and (not budget.can_start(estimate) or remaining_windows[0] == 0):
            raise PauseRendering('Session or window budget reached')
        marked = time.perf_counter()

    engine.render_windows(entry.case, prepared, entry.profile, loaded, tail, commit)
    result = journal.prefix(len(specs))
    if len(result) != len(specs):
        raise ValueError('Worker returned before the requested windows were durably committed')
    return result


def _assemble(entry, prepared, journal, specs, output):
    width, height = tuple(prepared['target'])
    count = prepared['frames']

    def frames():
        remaining = count
        for window in specs:
            path, _, _ = journal.paths(window.index)
            with closing(read_rgb_video(path, width, height)) as stream:
                for frame in stream:
                    yield frame
                    remaining -= 1
                    if not remaining:
                        return
        raise ValueError('Committed window sequence is shorter than the source timeline')

    write_rgb_video(output, frames(), width, height, fps=prepared['fps'])


def _qa_config(manifest, refs):
    config = dict(manifest.get('qa', {}))
    for key in ('yunet', 'sface', 'arcface', 'raft'):
        if config.get(key):
            config[key] = _asset(refs, config[key])
    for key in ('gallery', 'dover_assets'):
        if config.get(key):
            config[key] = [_asset(refs, item) for item in config[key]]
    if config.get('gallery') and not (config.get('yunet') and (config.get('sface') or config.get('arcface'))):
        raise ValueError('Face QA requires YuNet and either SFace or licensed ArcFace weights')
    if config.get('dover_command') and not config.get('dover_assets'):
        raise ValueError('DOVER QA requires a list of pinned local assets')
    return config


def _finish(entry, prepared, journal, specs, qa):
    entry.finish_root.mkdir(parents=True, exist_ok=True)
    prepared = {**prepared, 'source_matte': entry.case / 'source_matte.mp4'}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='recast-candidate-', dir=entry.case) as folder:
        raw, output = (Path(folder) / name for name in ('raw.mkv', 'candidate.mp4'))
        _assemble(entry, prepared, journal, specs, raw)
        finish_candidate(raw, entry.source, prepared, entry.finishing, output)
        certificate = verify_candidate(output, entry.source)
        certificate['diagnostics'] = diagnostics(output, entry.source, prepared,
                                                 [w.start + w.discard for w in specs[1:]
                                                  if w.start + w.discard < prepared['frames']], qa)
        certificate['postprocess_seconds'] = time.perf_counter() - started
        copy_verified(output, entry.candidate, certificate['sha256'])
    atomic_json(entry.finish_root / 'candidate.json', certificate)
    return certificate


def _is_fatal_cuda(error):
    message = str(error).lower()
    return any(key in message for key in ('cuda out of memory', 'cuda error', 'device-side assert',
                                         'cublas_status_execution_failed', 'cudnn_status_execution_failed'))


def _check_capacity(work, checkpoint, prepared, profile):
    width, height = prepared['target']
    # RGB window data and exact float32 anchor, plus room for one scratch copy.
    needed = width * height * (3 * profile['segment_len'] + 12 * profile['overlap'])
    for path in (work, checkpoint):
        if shutil.disk_usage(path).free < needed * 2:
            raise OSError(f'Insufficient disk for a window and continuation anchor at {path}')


def run_queue(manifest, source_root, refs, work, checkpoint, output, repo, paths, *,
              phase='all', label='batch', budget=None, max_windows=None, seconds_per_window=None,
              tracker_factory=SubjectTracker, engine_factory=WindowEngine, stack_resolver=stack_identity):
    validate_v2(manifest)
    if phase not in ('prepare', 'render', 'finish', 'all') or not label.replace('-', '').isalnum():
        raise ValueError('Invalid phase or run label')
    if max_windows is not None and max_windows < 0:
        raise ValueError('Maximum windows must be nonnegative')
    source_root, refs, work, checkpoint, output, repo = (
        Path(path).resolve() for path in (source_root, refs, work, checkpoint, output, repo))
    if any(output.is_relative_to(protected) for protected in (source_root, refs, checkpoint, work)):
        raise ValueError('Delivery directory must be separate from input and checkpoints')
    work.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    budget = budget or Budget()
    remaining_windows = [max_windows]
    report = {'schema_version': 2, 'label': label, 'phase': phase,
              'model_loads': [], 'jobs': []}
    output_report = checkpoint / 'reports' / f'{label}.json'
    with _worker_lock(checkpoint):
        try:
            entries = []
            for job in manifest['jobs']:
                try:
                    source = resolve_source(source_root, job)
                    if sha256_file(source) != job['sha256']:
                        raise ValueError('Source does not match inventory hash')
                    entry = _entry(job, manifest, source, refs, work, checkpoint, paths, stack_resolver, phase)
                    entries.append(entry)
                    report['jobs'].append(entry.state)
                except (OSError, KeyError, ValueError, RuntimeError) as error:
                    report['jobs'].append({'job_id': job['id'], 'source': job['source'],
                                           'status': 'failed_preflight', 'error': str(error)})
            tracker = tracker_factory(repo / 'SCAIL-Pose', paths.get('sam3_path'))
            available = []
            try:
                for entry in entries:
                    if entry.state['status'] in ('pending_review', 'review_blocked'):
                        continue
                    if not _read_record(entry.prepared_root / 'prepared.json') and not budget.can_start(60):
                        entry.state['status'] = 'paused_budget'
                        continue
                    try:
                        started = time.perf_counter()
                        prepared = _prepare(entry, tracker)
                        entry.state.update(status='prepared', render_frames=prepared['frames'],
                                           segment_len=entry.profile['segment_len'],
                                           prepare_seconds=time.perf_counter() - started)
                        specs = planned_windows(prepared['frames'], entry.profile)
                        if specs[-1].end != prepared['padded_frames']:
                            raise ValueError('Prepared frame grid disagrees with render windows')
                        journal = WindowJournal(entry.render_root, entry.keys['render'])
                        available.append((entry, prepared, journal, specs))
                    except Exception as error:
                        entry.state.update(status='failed_prepare', error=str(error))
                        if _is_fatal_cuda(error):
                            raise RestartWorker('CUDA preparation failed; restart the worker') from error
            finally:
                tracker.close()
            if phase == 'prepare':
                return report

            groups = defaultdict(list)
            for row in available:
                entry = row[0]
                name = (tuple(entry.profile['stack']), entry.profile['offload'], entry.profile['t5_cpu'])
                groups[name].append(row)
            for group in groups.values():
                engine = None
                try:
                    for entry, prepared, journal, specs in group:
                        saved = journal.prefix(len(specs))
                        entry.state.update(committed_windows=len(saved), total_windows=len(specs))
                        if len(saved) < len(specs) and phase == 'finish':
                            continue
                        try:
                            if len(saved) < len(specs):
                                estimate = seconds_per_window or 600 * entry.profile['steps'] / 8 * (
                                    2 if entry.profile['guidance'] > 1 else 1)
                                if remaining_windows[0] == 0 or not budget.can_start(estimate):
                                    raise PauseRendering('Session or window budget reached')
                                _check_capacity(work, checkpoint, prepared, entry.profile)
                                if engine is None:
                                    started = time.perf_counter()
                                    engine = engine_factory(repo, paths, entry.profile)
                                    report['model_loads'].append({'stack': entry.profile['stack'],
                                        'seconds': getattr(engine, 'load_seconds', time.perf_counter() - started)})
                                saved = _render(entry, prepared, journal, specs, saved, budget,
                                                engine, remaining_windows, seconds_per_window)
                            entry.state.update(status='rendered', committed_windows=len(saved),
                                render_seconds=sum(row['metrics'].get('generation_wall_seconds', 0.)
                                                   for row in saved),
                                peak_allocated_gib=max((row['metrics'].get('peak_allocated_gib', 0.)
                                                        for row in saved), default=0.))
                        except PauseRendering as error:
                            entry.state.update(status='paused_budget', error=str(error),
                                               committed_windows=len(journal.prefix(len(specs))))
                        except Exception as error:
                            entry.state.update(status='failed_render', error=str(error),
                                               committed_windows=len(journal.prefix(len(specs))))
                            if _is_fatal_cuda(error):
                                raise RestartWorker('CUDA render failed; restart from verified windows') from error
                        atomic_json(output_report, report)
                finally:
                    if engine is not None:
                        engine.close()

            if phase == 'render':
                return report
            qa = _qa_config(manifest, refs)
            for entry, prepared, journal, specs in available:
                if entry.state['status'] != 'rendered':
                    continue
                try:
                    certificate = _finish(entry, prepared, journal, specs, qa)
                    entry.state.update(status='pending_review', candidate_sha256=certificate['sha256'],
                                       video=certificate['video'], postprocess_seconds=certificate['postprocess_seconds'])
                except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
                    entry.state.update(status='failed_finish', error=str(error))
            for entry in entries:
                if entry.state['status'] != 'pending_review':
                    continue
                try:
                    items = publish_candidate(entry.job, entry.candidate, entry.state['candidate_sha256'],
                                              entry.review, output)
                    if items:
                        entry.state.update(status='delivered', outputs=items,
                                           delivery_fingerprint=entry.keys['delivery'])
                except (OSError, ValueError, KeyError) as error:
                    entry.state.update(status='failed_delivery', error=str(error))
            return report
        finally:
            atomic_json(output_report, report)
