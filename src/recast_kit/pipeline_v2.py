"""Versioned render profiles, stage lineage, and restartable window checkpoints."""
import errno
import hashlib
import json
import math
import os
import shutil
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .batch import validate_manifest
from .config import RenderSettings
from .jobs import atomic_json
from .media import sha256_file

BASE_PROFILE = {
    'render_fps': 16, 'delivery_fps': 30, 'segment_len': 81, 'overlap': 9,
    'steps': 8, 'guidance': 1., 'shift': 1., 'seed': 12345, 'solver': 'unipc',
    'stack': ['t2v'], 'offload': False, 't5_cpu': True, 'seam': 'overlap',
}
PROFILES = {
    'fast': BASE_PROFILE,
    'fast-relight': {**BASE_PROFILE, 'stack': ['t2v', 'relight']},
    'fast-dpo': {**BASE_PROFILE, 'stack': ['t2v', 'dpo']},
    'fast-relight-dpo': {**BASE_PROFILE, 'stack': ['t2v', 'relight', 'dpo']},
    'control16': {**BASE_PROFILE, 'stack': ['i2v'], 'overlap': 5, 'segment_len': 89},
    'native30': {**BASE_PROFILE, 'stack': ['i2v'], 'render_fps': 30, 'overlap': 5},
    'fast-native30': {**BASE_PROFILE, 'render_fps': 30, 'overlap': 9},
    'hero': {**BASE_PROFILE, 'stack': [], 'steps': 40, 'guidance': 4., 'shift': 5.},
    'hero-relight': {**BASE_PROFILE, 'stack': ['relight'], 'steps': 40,
                     'guidance': 4., 'shift': 5.},
    'hero-dpo': {**BASE_PROFILE, 'stack': ['dpo'], 'steps': 40,
                 'guidance': 4., 'shift': 5.},
    'hero-relight-dpo': {**BASE_PROFILE, 'stack': ['relight', 'dpo'], 'steps': 40,
                         'guidance': 4., 'shift': 5.},
}

ADAPTERS = ('i2v', 't2v', 'relight', 'dpo')
HISTORY_VERSION = 1


def select_pilot_jobs(manifest, limit=4):
    """Choose explicit pilot_jobs declared in the manifest, or the first N jobs."""
    declared = manifest.get('pilot_jobs')
    if declared:
        return tuple(declared)
    return tuple(job['id'] for job in manifest['jobs'][:limit])


def read_json(path):
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def settings_for(profile):
    return RenderSettings(
        fps=profile['render_fps'], steps=profile['steps'], guidance=profile['guidance'],
        shift=profile['shift'], segment_len=profile['segment_len'], overlap=profile['overlap'],
        seed=profile['seed'], offload=profile['offload'], t5_cpu=profile['t5_cpu'],
        fast_lora=False, composite=False,
    )


def upgrade_manifest(manifest, *, job_ids=(), profile='fast'):
    validate_manifest(manifest)
    selected = set(job_ids)
    available = {job['id'] for job in manifest['jobs']}
    if selected - available:
        raise ValueError(f'Unknown job IDs: {sorted(selected - available)}')
    result = deepcopy(manifest)
    result.update(schema_version=2, profiles=deepcopy(PROFILES),
                  finishing={'raw': {'mode': 'raw', 'interpolation': 'duplicate'},
                             'flow': {'mode': 'raw', 'interpolation': 'flow'}})
    jobs = [job for job in result['jobs'] if not selected or job['id'] in selected]
    for job in jobs:
        job.update(profile=profile, finish='raw', additional_refs=[])
    result.update(jobs=jobs, unique_videos=len(jobs),
                  source_files=sum(1 + len(job.get('aliases', [])) for job in jobs),
                  unique_duration_seconds=sum(job['original']['duration'] for job in jobs))
    validate_v2(result)
    return result


def _relative_path(value):
    if not isinstance(value, str):
        raise TypeError('Asset paths must be strings')
    path = Path(value)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in value:
        raise ValueError(f'Invalid relative asset path: {value}')
    return value


def validate_v2(manifest):
    if manifest.get('schema_version') != 2:
        raise ValueError('Expected a schema_version=2 manifest')
    validate_manifest({**manifest, 'schema_version': 1})
    profiles = manifest['profiles']
    for profile in profiles.values():
        settings = settings_for(profile)
        if settings.fps not in (16, 24, 30) or profile['delivery_fps'] != 30:
            raise ValueError('Expected render cadence of 16, 24 or 30 and delivery at 30 fps')
        stack = profile['stack']
        if (not isinstance(stack, list) or any(name not in ADAPTERS for name in stack)
                or len(set(stack)) != len(stack) or {'i2v', 't2v'} <= set(stack)):
            raise ValueError(f'Invalid adapter stack: {stack}')
        if profile['solver'] not in ('unipc', 'dpm++') or profile['seam'] != 'overlap':
            raise ValueError('Unsupported solver or seam mode')
        if type(settings.seed) is not int or not 0 <= settings.seed < 2**63:
            raise ValueError('Seed must be a nonnegative signed 64-bit integer')
    for job in manifest['jobs']:
        if job['profile'] not in profiles or job['finish'] not in manifest['finishing']:
            raise ValueError(f"Unknown render or finishing profile for {job['id']}")
        if job.get('alternate') is not None and (
            job['alternate'] not in profiles or job['alternate'] == job['profile']
        ):
            raise ValueError(f"Invalid alternate render profile for {job['id']}")
        for asset in ('subject_seed', 'subject_mask', 'face_blur_model', 'clean_plate', 'occlusion',
                      'alpha', 'matte_seed', 'contact_matte', 'shadow_matte', 'subject_mask_delivery'):
            if asset in job:
                _relative_path(job[asset])
        if job.get('subject_seed') and job.get('subject_mask'):
            raise ValueError('Choose one tracked subject seed or explicit subject mask')
        for pair in job.get('additional_refs', []):
            if set(pair) != {'image', 'mask'}:
                raise ValueError('Each additional reference requires exactly an image and a mask')
            for asset in pair.values():
                _relative_path(asset)
    for finish in manifest['finishing'].values():
        validate_grade(finish)
    for job in manifest['jobs']:
        validate_grade(job)
    return manifest


def validate_grade(config):
    grain = config.get('foreground_grain', 0)
    if type(grain) not in (float, int) or not 0 <= grain <= .1:
        raise ValueError('Foreground grain strength must be between 0 and .1')
    keyframes = config.get('foreground_grade', [])
    previous = -1
    if not isinstance(keyframes, list):
        raise TypeError('Foreground grade must be a list of delivery-frame keyframes')
    for item in keyframes:
        frame, gain = item['frame'], item['gain']
        if (type(frame) is not int or frame <= previous or not isinstance(gain, list) or len(gain) != 3
                or not all(type(value) in (int, float) and math.isfinite(value) and .25 <= value <= 4
                           for value in gain)):
            raise ValueError('Foreground grade requires increasing frames and three finite RGB gains in [.25, 4]')
        previous = frame


@dataclass(frozen=True)
class Window:
    index: int
    start: int
    end: int
    discard: int


def windows(frames, length, overlap):
    """The final window repeats the last source frame as needed."""
    if frames < 1 or length < 5 or length % 4 != 1 or overlap % 4 != 1 or not 0 < overlap < length:
        raise ValueError('Invalid window geometry')
    stride = length - overlap
    count = 1 + (max(0, frames - length) + stride - 1) // stride
    return [Window(index, index * stride, index * stride + length, overlap if index else 0)
            for index in range(count)]


def select_window_length(frames, profile):
    length = profile['segment_len']
    if not profile.get('adaptive_windows'):
        return length
    overlap = profile['overlap']
    if frames <= length:
        shortest = 1 + ((frames + 2) // 4) * 4
        return max(shortest, overlap + 4, min(length, 49))
    candidates = range(length, max(length, 89) + 1, 4)
    return min(candidates, key=lambda candidate: (len(windows(frames, candidate, overlap)), candidate))


def planned_windows(frames, profile):
    length, overlap = profile['segment_len'], profile['overlap']
    plan = windows(frames, length, overlap)
    if profile.get('adaptive_windows') and len(plan) > 1:
        last = plan[-1]
        tail = select_window_length(frames - last.start, profile)
        plan[-1] = Window(last.index, last.start, last.start + tail, last.discard)
    return plan


def window_seed(base, index):
    if not index:
        return base
    return int(digest([base, index])[:16], 16) & (2**63 - 1)


def stage_keys(job, profile, input_hashes, generation, finishing):
    timeline = {key: profile[key] for key in ('render_fps', 'segment_len', 'overlap')}
    prepare = digest({'schema': 2, 'source': job['sha256'], 'target': job['target'],
                      'prompt': job['prompt'], 'inputs': input_hashes, 'timeline': timeline})
    render = digest({'prepare': prepare, 'generation': generation,
                     'profile': {key: value for key, value in profile.items() if key != 'delivery_fps'}})
    finish = digest({'render': render, 'finishing': finishing, 'fps': profile['delivery_fps']})
    delivery = digest({'finish': finish, 'source': job['source'], 'aliases': sorted(job.get('aliases', []))})
    return {'prepare': prepare, 'render': render, 'finish': finish, 'delivery': delivery}


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
                raise
    finally:
        os.close(fd)


def copy_verified(source, target, expected=None):
    source, target = Path(source), Path(target)
    expected = expected or sha256_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256_file(target) == expected:
        return expected
    fd, name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.partial', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as destination, source.open('rb') as original:
            shutil.copyfileobj(original, destination, 4 * 1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        if sha256_file(Path(name)) != expected:
            raise ValueError(f'Checksum mismatch while copying {source}')
        os.replace(name, target)
        _sync_directory(target.parent)
    finally:
        Path(name).unlink(missing_ok=True)
    return expected


class WindowJournal:
    """A window is reusable only when both artifacts and its predecessor verify."""

    def __init__(self, root, lineage):
        self.root = Path(root)
        self.lineage = lineage
        self._prefix = None

    def paths(self, index):
        return tuple(self.root / f'{index:05d}.{suffix}' for suffix in ('mkv', 'npy', 'json'))

    def prefix(self, count):
        rows = []
        for index in range(count):
            pixels, anchor, marker = self.paths(index)
            try:
                row = read_json(marker)
                if (row['index'] != index or row['lineage'] != self.lineage
                        or row['version'] != HISTORY_VERSION
                        or row['previous'] != (digest(rows[-1]) if rows else None)
                        or sha256_file(pixels) != row['video_sha256']
                        or sha256_file(anchor) != row['anchor_sha256']):
                    break
            except (OSError, KeyError, TypeError, ValueError):
                break
            rows.append(row)
        self._prefix = rows
        return rows.copy()

    def commit(self, index, video, anchor, metrics=None):
        rows = self._prefix
        if rows is None or len(rows) != index:
            rows = self.prefix(index)
        if len(rows) != index:
            raise ValueError('Cannot commit a window after a missing predecessor')
        pixels, tail, marker = self.paths(index)
        row = {'version': HISTORY_VERSION, 'lineage': self.lineage, 'index': index,
               'previous': digest(rows[-1]) if rows else None,
               'video_sha256': copy_verified(video, pixels),
               'anchor_sha256': copy_verified(anchor, tail), 'metrics': metrics or {}}
        atomic_json(marker, row)
        _sync_directory(marker.parent)
        rows.append(row)
        return row


def next_attempt(past, primary, alternate, base=12345):
    if not past:
        return primary, base
    if len(past) >= 3 or any(row.get('review') != 'reject_generation' for row in past):
        return None
    return (primary, window_seed(base, 1)) if len(past) == 1 else (
        (alternate, base) if alternate and alternate != primary else None)
