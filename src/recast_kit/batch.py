"""Resumable three-stage queue: SAM masks, resident WAN inference, final composition."""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from .config import RenderSettings, SCHEMA_VERSION
from .jobs import atomic_json, job_fingerprint, resolve_source
from .inference import OfficialEngine
from .masks import SamTracker, reference_inputs, semantic_frame, union_alpha, read_rgb_video, write_rgb_video


@dataclass
class Budget:
    starting_cu: float | None = None
    cu_per_hour: float | None = None
    start_time: float | None = None
    reserve_cu: float = 1.
    max_seconds: float = 10 * 3600

    def __post_init__(self):
        if self.start_time is None:
            self.start_time = time.time()
        if self.starting_cu is not None and self.starting_cu < 0:
            raise ValueError('starting_cu cannot be negative')
        if self.cu_per_hour is not None and self.cu_per_hour <= 0:
            raise ValueError('cu_per_hour must be positive')

    def can_start(self, estimated_seconds=0, *, now=None):
        elapsed = max(0, (time.time() if now is None else now) - self.start_time)
        if elapsed + estimated_seconds >= self.max_seconds:
            return False
        if self.starting_cu is None or self.cu_per_hour is None:
            return True  # Colab's actual balance remains the ultimate limit.
        return (elapsed + estimated_seconds) / 3600 * self.cu_per_hour + self.reserve_cu < self.starting_cu


def validate_manifest(manifest):
    if manifest.get('schema_version') != SCHEMA_VERSION or not manifest.get('jobs'):
        raise ValueError('Expected a nonempty schema_version=1 manifest')
    ids, names = set(), set()
    for job in manifest['jobs']:
        for key in ('id', 'source', 'sha256', 'reference', 'target', 'prompt', 'original'):
            if key not in job:
                raise ValueError(f'Job missing {key}')
        if job['id'] in ids or not job['id'].isalnum():
            raise ValueError('Duplicate or unsafe job id')
        ids.add(job['id'])
        for name in [job['source'], *job.get('aliases', [])]:
            if Path(name).name != name or name in ('.', '..') or '/' in name or '\\' in name:
                raise ValueError('Unsafe source/output filename')
            if name in names:
                raise ValueError('Conflicting source/output filenames')
            names.add(name)
        if Path(job['reference']).name != job['reference']:
            raise ValueError('Unsafe reference filename')
        if len(job['sha256']) != 64 or any(x not in '0123456789abcdef' for x in job['sha256']):
            raise ValueError('Invalid source SHA256')
        if len(job['target']) != 2 or any(not isinstance(n, int) or n <= 0 or n % 32 for n in job['target']):
            raise ValueError('Target dimensions must be positive multiples of 32')


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if default is None else default


def _copy_atomic(source: Path, target: Path):
    from .media import sha256_file
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha256_file(source) == sha256_file(target):
        return
    temp = target.with_name('.' + target.name + '.partial')
    shutil.copyfile(source, temp)
    temp.replace(target)


def resumable_state(state, fingerprint, output_root):
    from .media import sha256_file, probe_video
    if state.get('fingerprint') != fingerprint or state.get('status') != 'complete' or not state.get('outputs'):
        return False
    try:
        for output in state['outputs']:
            if Path(output['name']).name != output['name']:
                return False
            file = Path(output_root) / output['name']
            if not file.is_file() or sha256_file(file) != output['sha256']:
                return False
            info = probe_video(file)
            if info['frames'] != state['frames'] or abs(info['fps'] - state['fps']) > .001:
                return False
    except (OSError, RuntimeError, KeyError, ValueError):
        return False
    return True


def _artifact_ok(path, digest):
    from .media import sha256_file
    return Path(path).is_file() and bool(digest) and sha256_file(Path(path)) == digest


def _error_text(exc):
    return f'{type(exc).__name__}: {exc}'


def _batch_report(settings, states):
    counts = {}
    for state in states:
        status = state.get('status', 'unknown')
        counts[status] = counts.get(status, 0) + 1
    return {
        'settings': settings.to_dict(),
        'jobs': states,
        'generated_outputs': sum(len(s.get('outputs', [])) for s in states
                                 if s.get('status') == 'complete'),
        'status_counts': counts,
        'quality_note': 'Technical checks only; inspect facial identity, clothes, hands, occlusions and every segment boundary.',
    }


def prepare_case(job, source, reference, case, settings, tracker, *, final_padded_frame=None):
    from .media import normalize_video, padded_frame_count, sha256_file
    case.mkdir(parents=True, exist_ok=True)
    width, height = job['target']
    info = normalize_video(source, case / 'normalized.mp4', width, height, settings.fps)
    frames = info['frames']
    padded = (padded_frame_count(frames, settings.segment_len, settings.overlap)
              if final_padded_frame is None else final_padded_frame(frames))
    normalize_video(case / 'normalized.mp4', case / 'rendered_v2.mp4', width, height,
                    settings.fps, frames=frames, pad_to=padded)
    reference_inputs(reference, case, (width, height))
    masks = tracker.segment(case / 'normalized.mp4')
    if masks.shape != (frames, height, width):
        raise ValueError(f'SAM3 source mask alignment mismatch: {masks.shape}')
    def padded_masks():
        for i in range(padded):
            yield semantic_frame(masks[min(i, frames - 1)])
    write_rgb_video(case / 'replace_mask.mp4', padded_masks(), width, height, fps=settings.fps)
    write_rgb_video(case / 'source_matte.mp4',
                    (np.repeat((m[:, :, None] * 255).astype(np.uint8), 3, axis=2) for m in masks),
                    width, height, fps=settings.fps)
    (case / 'prompt.txt').write_text(job['prompt'] + '\n', encoding='utf-8')
    artifacts = {p.name: sha256_file(p) for p in case.iterdir() if p.is_file() and p.name != 'prepared.json'}
    prepared = {'frames': frames, 'padded_frames': padded, 'fps': settings.fps,
                'target': [width, height], 'artifacts': artifacts}
    atomic_json(case / 'prepared.json', prepared)
    return prepared


def _restore_canvas(frame, original_size, *, mask=False):
    # Share the exact forward letterbox geometry with the media implementation.
    from .media import _fit_size
    height, width = frame.shape[:2]
    source_width, source_height = original_size
    content_width, content_height = _fit_size(source_width, source_height, width, height)
    x, y = (width - content_width)//2, (height - content_height)//2
    im = Image.fromarray(frame).crop((x, y, x + content_width, y + content_height))
    return np.asarray(im.resize(original_size, Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS))


def finalize_case(job, case, raw, source, output, prepared, settings, tracker):
    from .media import mux_output, probe_video
    width, height = job['target']
    if not settings.composite:
        return mux_output(raw, source, output, prepared['frames'], settings.fps)
    generated_masks = tracker.segment(raw)
    if generated_masks.shape[0] < prepared['frames'] or generated_masks.shape[1:] != (height, width):
        raise ValueError('Generated subject mask is shorter than the source or has wrong geometry')
    original = probe_video(source)
    size = (original['width'], original['height'])
    bg_reader = read_rgb_video(source, *size, fps=settings.fps)
    gen_reader = read_rgb_video(raw, width, height)
    matte_reader = read_rgb_video(case / 'source_matte.mp4', width, height)
    occlusion = case / 'occlusion.mp4'
    occlusion_reader = read_rgb_video(occlusion, width, height) if occlusion.exists() else None
    def composites():
        last_background = None
        try:
            for i in range(prepared['frames']):
                try:
                    last_background = next(bg_reader)
                except StopIteration:
                    if last_background is None:
                        raise RuntimeError('Cannot decode source background')
                    # Normalization can round up by one frame; repeat only its tail.
                try:
                    generated = next(gen_reader)
                    source_matte = next(matte_reader)[:, :, 0] > 127
                    foreground = next(occlusion_reader)[:, :, 0] > 127 if occlusion_reader else None
                except StopIteration as exc:
                    raise RuntimeError('Truncated generated/matte/occlusion stream') from exc
                alpha = union_alpha(source_matte, generated_masks[i], occlusion=foreground)
                alpha = _restore_canvas(np.uint8(np.round(alpha * 255)), size, mask=False).astype(np.float32) / 255.
                generated = _restore_canvas(generated, size)
                alpha = alpha[:, :, None]
                yield np.uint8(np.clip(np.round(generated * alpha + last_background * (1-alpha)), 0, 255))
        finally:
            for reader in (bg_reader, gen_reader, matte_reader, occlusion_reader):
                if reader is not None:
                    reader.close()
    composite = case / 'composite.mp4'
    write_rgb_video(composite, composites(), *size, fps=settings.fps)
    return mux_output(composite, source, output, prepared['frames'], settings.fps, crop_padding=False)


def run_batch(manifest, source_root: Path, refs: Path, work: Path, checkpoint: Path,
              output: Path, repo: Path, paths, settings=RenderSettings(), budget=None,
              *, tracker_factory=SamTracker, engine_factory=OfficialEngine,
              prepare_only=False, seconds_per_video_second=None):
    """Run resumable preparation, rendering and finalization.

    GPU models have separate lifetimes: the preparation SAM tracker is closed
    before the render engine is created, and the engine is closed before the
    finalization tracker is created.  A failure in one job is recorded as
    ``failed_prepare``, ``failed_render`` or ``failed_finalize`` and later jobs
    continue when the shared model remains usable.  The report is written in a
    ``finally`` block so an escaping error still leaves an auditable status.
    """
    from .media import sha256_file, probe_video
    validate_manifest(manifest)
    source_root = Path(source_root).resolve()
    output = Path(output).resolve()
    if output == source_root:
        raise ValueError('output directory must differ from source_root; refusing to overwrite source originals')
    refs, work, checkpoint, repo = map(Path, (refs, work, checkpoint, repo))
    for directory in (work, checkpoint, output):
        directory.mkdir(parents=True, exist_ok=True)
    budget = budget or Budget()
    states = []
    report_path = output / 'batch-report.json'
    try:
        entries = []
        state_root = checkpoint / 'state'; state_root.mkdir(exist_ok=True)
        for job in manifest['jobs']:
            state_path = state_root / (job['id'] + '.json')
            try:
                source = resolve_source(source_root, job)
                reference = refs / job['reference']
                if not source.is_file() or sha256_file(source) != job['sha256']:
                    raise ValueError(f'Source missing or checksum changed: {source}')
                if not reference.is_file():
                    raise FileNotFoundError(reference)
                signature = job_fingerprint(job, settings, sha256_file(reference))
                state = _read_json(state_path)
                case = work / job['id'] / signature[:16]
                saved_case = checkpoint / 'cases' / job['id'] / signature[:16]
                if resumable_state(state, signature, output):
                    print(f"SKIP verified complete: {job['source']}", flush=True)
                    states.append(state)
                    continue
                if state.get('fingerprint') != signature:
                    state = {'job_id': job['id'], 'fingerprint': signature, 'status': 'pending',
                             'source': job['source'], 'fps': settings.fps, 'quality_status': 'pending_review',
                             'settings': settings.to_dict(), 'metrics': {}}
                case.mkdir(parents=True, exist_ok=True)
                entries.append((job, source, reference, case, saved_case, state_path, state))
                states.append(state)
            except Exception as exc:
                # A missing/changed source or reference is job-local: record it
                # instead of aborting the rest of the queue.  Keep verified
                # checkpoints/metrics so a transient mount failure does not
                # throw away an otherwise reusable raw render.
                prior = _read_json(state_path)
                prior = prior if isinstance(prior, dict) else {}
                failed = {**prior, 'job_id': job['id'], 'source': job['source'],
                          'status': 'failed_prepare', 'error': _error_text(exc),
                          'fps': settings.fps, 'quality_status': 'pending_review',
                          'settings': settings.to_dict(),
                          'metrics': prior.get('metrics', {}),
                          'updated_at_unix': time.time()}
                failed.pop('outputs', None)
                failed.pop('video', None)
                atomic_json(state_path, failed)
                states.append(failed)
                print(f"FAILED prepare {job['source']}: {exc}", flush=True)

        def save(entry):
            state = entry[-1]; state['updated_at_unix'] = time.time()
            atomic_json(entry[-2], state)

        tracker = None
        try:
            for entry in entries:
                job, source, reference, case, saved_case, _, state = entry
                try:
                    prepared = _read_json(saved_case / 'prepared.json')
                    valid = bool(prepared.get('artifacts')) and all(
                        _artifact_ok(saved_case / name, digest)
                        for name, digest in prepared['artifacts'].items())
                    if valid:
                        for name in [*prepared['artifacts'], 'prepared.json']:
                            _copy_atomic(saved_case / name, case / name)
                    else:
                        if not budget.can_start(60):
                            state['status'] = 'paused_budget'; state.pop('error', None)
                            save(entry); continue
                        if tracker is None:
                            tracker = tracker_factory(repo / 'SCAIL-Pose', Path(paths['sam3_path']))
                        started = time.perf_counter()
                        prepared = prepare_case(job, source, reference, case, settings, tracker)
                        for name in [*prepared['artifacts'], 'prepared.json']:
                            _copy_atomic(case / name, saved_case / name)
                        state['metrics']['preprocess_seconds'] = time.perf_counter() - started
                    state['frames'] = prepared['frames']
                    if state.get('status') != 'rendered':
                        state['status'] = 'prepared'
                    state.pop('error', None)
                    save(entry)
                except Exception as exc:
                    state['status'] = 'failed_prepare'
                    state['error'] = _error_text(exc)
                    save(entry)
                    print(f"FAILED prepare {job['source']}: {exc}", flush=True)
        finally:
            if tracker is not None:
                tracker.close()

        if prepare_only:
            return states

        engine = None
        try:
            for entry in entries:
                job, source, _, case, saved_case, _, state = entry
                if state.get('status') not in ('prepared', 'rendered'):
                    continue
                try:
                    if _artifact_ok(saved_case / 'raw.mp4', state.get('raw_sha256')):
                        _copy_atomic(saved_case / 'raw.mp4', case / 'raw.mp4')
                        state['status'] = 'rendered'; state.pop('error', None); save(entry)
                        continue
                    estimate = (seconds_per_video_second or 0) * state['frames'] / settings.fps * 1.25
                    if not budget.can_start(estimate):
                        state['status'] = 'paused_budget'; state.pop('error', None)
                        save(entry); continue
                    if engine is None:
                        engine = engine_factory(repo, paths, settings)
                    state['status'] = 'rendering'; state.pop('error', None); save(entry)
                    print(f"RENDER {job['source']} ({state['frames']/settings.fps:.2f}s @ {settings.fps}fps)", flush=True)
                    metrics = engine.render(case, case / 'raw.mp4', tuple(job['target']))
                    generated = probe_video(case / 'raw.mp4')
                    if generated['frames'] < state['frames'] or abs(generated['fps'] - settings.fps) > .001:
                        raise ValueError('Model output truncated or wrong fps')
                    state['metrics'].update(metrics)
                    state['raw_sha256'] = sha256_file(case / 'raw.mp4')
                    _copy_atomic(case / 'raw.mp4', saved_case / 'raw.mp4')
                    state['status'] = 'rendered'; state.pop('error', None); save(entry)
                except Exception as exc:
                    state['status'] = 'failed_render'
                    state['error'] = _error_text(exc)
                    save(entry)
                    print(f"FAILED render {job['source']}: {exc}", flush=True)
        finally:
            if engine is not None:
                engine.close()

        tracker = None
        try:
            for entry in entries:
                job, source, _, case, saved_case, _, state = entry
                if state.get('status') != 'rendered':
                    continue
                try:
                    if not budget.can_start(60):
                        state['status'] = 'paused_budget'; state.pop('error', None)
                        save(entry); continue
                    if settings.composite and tracker is None:
                        tracker = tracker_factory(repo / 'SCAIL-Pose', Path(paths['sam3_path']))
                    prepared = _read_json(case / 'prepared.json')
                    temp_output = case / 'final.mp4'
                    started = time.perf_counter()
                    info = finalize_case(job, case, case / 'raw.mp4', source, temp_output,
                                         prepared, settings, tracker)
                    if info['frames'] != state['frames'] or abs(info['duration'] - job['original']['duration']) > 1/settings.fps + .025:
                        raise ValueError(f'Final duration/frame count mismatch for {job["source"]}')
                    if bool(info['has_audio']) != bool(job['original']['has_audio']):
                        raise ValueError('Final source audio presence mismatch')
                    outputs = []
                    for name in [job['source'], *job.get('aliases', [])]:
                        _copy_atomic(temp_output, output / name)
                        outputs.append({'name': name, 'sha256': sha256_file(output / name)})
                    state['outputs'] = outputs
                    state['metrics']['finalize_seconds'] = time.perf_counter() - started
                    state['video'] = info; state['status'] = 'complete'
                    state.pop('error', None); save(entry)
                    print(f"COMPLETE {job['source']} (visual review pending)", flush=True)
                except Exception as exc:
                    state['status'] = 'failed_finalize'
                    state['error'] = _error_text(exc)
                    state.pop('outputs', None)
                    save(entry)
                    print(f"FAILED finalize {job['source']}: {exc}", flush=True)
        finally:
            if tracker is not None:
                tracker.close()

        return states
    finally:
        atomic_json(report_path, _batch_report(settings, states))
