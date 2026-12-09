"""Deterministic jobs, character profiles, and atomic restart records."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .config import SCHEMA_VERSION, WAN_COMMIT, POSE_COMMIT

DEFAULT_CHARACTER = {
    'name': 'Subject',
    'identity': (
        'The target character matches the reference face, natural skin texture, '
        'consistent hair structure, and authentic proportions.'
    ),
    'outfit': (
        'The target character wears the outfit shown in the reference image. '
        'Only garment portions within the source framing are visible.'
    ),
    'default_reference': 'character-upper.png',
    'full_body_reference': 'character-full.png',
    'default_scene': 'The target character follows the source movement in the original scene.',
    'style_suffix': (
        'The original camera movement, perspective, lighting, props and background are preserved. '
        'Photorealistic ordinary phone video, natural expressions, consistent facial identity '
        'and clothing throughout.'
    ),
    'scenes': {},
}


def load_character_profile(path: Path | str | None) -> dict:
    """Load and validate an optional JSON character profile."""
    profile = {**DEFAULT_CHARACTER, 'scenes': {}}
    if path is None:
        return profile
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Character profile must be a JSON object')
    for key in ('name', 'identity', 'outfit', 'default_reference', 'full_body_reference',
                'default_scene', 'style_suffix'):
        if key in data:
            if not isinstance(data[key], str) or not data[key].strip():
                raise ValueError(f'Character profile field {key!r} must be a non-empty string')
            profile[key] = data[key].strip()
    if 'scenes' in data:
        if not isinstance(data['scenes'], dict):
            raise ValueError('Character profile field "scenes" must be an object')
        profile['scenes'] = data['scenes']
    return profile


def atomic_json(path: Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def source_key(name):
    return Path(name).stem.removesuffix(' (1)')


def make_job(source, character=None):
    from .media import target_size

    profile = {**DEFAULT_CHARACTER, **(character or {})}
    scenes = profile.get('scenes') or {}
    key = source_key(source['name'])
    p = source['probe']
    target = list(target_size(p['width'], p['height']))

    scene_entry = scenes.get(key)
    full_body = False
    reference = profile['default_reference']
    scene_prompt = profile['default_scene']

    if isinstance(scene_entry, str):
        scene_prompt = scene_entry
    elif isinstance(scene_entry, dict):
        full_body = bool(scene_entry.get('full_body', False))
        scene_prompt = scene_entry.get('prompt', scene_prompt)
        if scene_entry.get('extra_prompt'):
            scene_prompt = f"{scene_prompt} {scene_entry['extra_prompt']}"
        if scene_entry.get('reference'):
            reference = scene_entry['reference']
        elif full_body:
            reference = profile['full_body_reference']
    elif full_body:
        reference = profile['full_body_reference']

    parts = [
        scene_prompt.strip(),
        profile['identity'].strip(),
        profile['outfit'].strip(),
        profile['style_suffix'].strip(),
    ]
    return {
        'id': source['sha256'][:16],
        'source': source['name'],
        'sha256': source['sha256'],
        'aliases': list(source.get('aliases', [])),
        'original': p,
        'target': target,
        'reference': reference,
        'prompt': ' '.join(part for part in parts if part),
    }


def job_fingerprint(job, settings, reference_hash):
    # Output aliases are ordered deterministically so a reordered manifest does
    # not cause pointless re-rendering, while any added/removed/renamed alias
    # still changes the fingerprint. The source filename is part of delivery
    # identity even when its content hash is unchanged.
    aliases = sorted(job.get('aliases', []))
    payload = {'schema': SCHEMA_VERSION, 'wan': WAN_COMMIT, 'pose': POSE_COMMIT,
               'job': {'id': job['id'], 'source': job.get('source'),
                       'aliases': aliases,
                       **{k: job[k] for k in ('sha256', 'prompt', 'reference', 'target')}},
               'settings': asdict(settings), 'reference_sha256': reference_hash}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def resolve_source(source_root: Path, job):
    root = Path(source_root).resolve()
    path = (root / job['source']).resolve()
    if path.parent != root:
        raise ValueError('source must be a root-level file inside source_root')
    return path
