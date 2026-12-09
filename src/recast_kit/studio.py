"""Bounded studio pilot inputs and acceptance from frozen comparison evidence."""
import math
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

from .jobs import atomic_json, resolve_source
from .media import probe_video, sha256_file
from .pipeline_v2 import select_pilot_jobs, upgrade_manifest, validate_v2

PILOT_PROFILES = {'fast': 'fast', 'hero': 'hero-relight', 'hero-dpo': 'hero-relight-dpo'}


def pilot_manifest(job, route):
    profile = PILOT_PROFILES[route]
    manifest = upgrade_manifest({'schema_version': 1, 'jobs': [job]}, profile=profile)
    name = f'studio-{route}'
    manifest['profiles'][name] = {**manifest['profiles'][profile], 'segment_len': 49}
    manifest['jobs'][0].update(profile=name, finish='flow')
    for field in ('subject_mask', 'subject_seed'):
        if field in job:
            manifest['jobs'][0][field] = job[field]
    return validate_v2(manifest)


def prepare_studio_pilot(manifest, source_root, reference, mask, output, approved=None, job_id=None):
    """Extract an exact 49-frame interval on the original 16 fps analysis grid."""
    target_id = job_id or select_pilot_jobs(manifest, limit=1)[0]
    source_job = next(job for job in manifest['jobs'] if job['id'] == target_id)
    source = resolve_source(Path(source_root).resolve(), source_job)
    if sha256_file(source) != source_job['sha256']:
        raise ValueError('Pilot source has changed since inventory')
    start, count, fps = 28, 49, 16
    mask_info = probe_video(mask)
    if (mask_info['frames'] < start + count or mask_info['fps'] != fps
            or [mask_info['width'], mask_info['height']] != source_job['target']):
        raise ValueError('Pilot mask must cover the interval on the 16 fps render canvas')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'inputs').mkdir()
    (output / 'refs').mkdir()
    clip = output / 'inputs' / 'hair-contact.mp4'
    matte = output / 'refs' / 'hair-contact-mask.mkv'
    anchor = output / 'refs' / 'hair-anchor.png'

    def ffmpeg(*args):
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-filter_threads', '2',
                        *map(str, args)], check=True)

    source_filter = f'fps={fps}:round=near:start_time=0,trim=start_frame={start}:end_frame={start+count},setpts=PTS-STARTPTS'
    ffmpeg('-i', source, '-vf', source_filter, '-af',
           f'atrim=start={start/fps}:end={(start+count)/fps},asetpts=PTS-STARTPTS',
           '-c:v', 'libx264', '-threads', '2', '-crf', '12', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', clip)
    ffmpeg('-i', mask, '-vf', f'trim=start_frame={start}:end_frame={start+count},setpts=PTS-STARTPTS',
           '-an', '-c:v', 'ffv1', '-threads', '2', matte)
    if any(probe_video(asset)['frames'] != count for asset in (clip, matte)):
        raise ValueError('Pilot source and mask must each contain 49 frames')
    shutil.copyfile(reference, anchor)
    ffmpeg('-i', clip, '-frames:v', '1', output / 'frame-0.png')
    job = {**source_job, 'source': clip.name, 'sha256': sha256_file(clip),
           'original': probe_video(clip), 'aliases': [], 'reference': anchor.name,
           'subject_mask': matte.name}
    for route in PILOT_PROFILES:
        atomic_json(output / f'{route}.json', pilot_manifest(job, route))
    if approved:
        frame_start = math.ceil(start * 30 / fps)
        frame_count = round(count * 30 / fps)
        ffmpeg('-i', approved, '-vf',
               f'fps=30:round=near:start_time=0,trim=start_frame={frame_start}:end_frame={frame_start+frame_count},setpts=PTS-STARTPTS',
               '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '14', output / 'approved-aligned.mp4')
    result = {'source_sha256': source_job['sha256'], 'excerpt_sha256': job['sha256'],
              'mask_sha256': sha256_file(matte), 'anchor_sha256': sha256_file(anchor),
              'start_frame': start, 'frames': count, 'fps': fps,
              'reference': str(reference), 'colour_and_motion_comparison': 'pilot excerpt'}
    atomic_json(output / 'provenance.json', result)
    return result


prepare_hair_pilot = prepare_studio_pilot


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _preference(reviews, key, job_id):
    picks = Counter(review[key] for review in reviews)
    if set(picks) - {'candidate', 'control', 'tie'}:
        raise ValueError(f'{job_id} has an invalid {key} vote')
    if picks['candidate'] >= 2:
        return 'win'
    return 'loss' if picks['control'] >= 2 else 'tie'


def studio_score(manifest, evidence):
    jobs = {row['id']: row for row in manifest['jobs']}
    rows = evidence['jobs']
    hard_list = evidence.get('hard_jobs') or list(select_pilot_jobs(manifest, limit=4))
    hard = set(hard_list)
    if not jobs or not hard or not hard <= jobs.keys() or set(rows) != set(jobs):
        raise ValueError('Evidence must match all manifest jobs, including all designated hard clips')

    baseline, challenger = {}, {}
    hard_deltas, severe = {}, {}
    aliases = []
    for job_id, row in rows.items():
        is_hard = job_id in hard
        fields = ('candidate_sha256', 'baseline_sha256', 'challenger_sha256') if is_hard else (
            'candidate_sha256', 'baseline_sha256')
        hashes = [row.get(key) for key in fields]
        if not all(map(_hash, hashes)) or len(set(hashes)) != len(hashes):
            raise ValueError(f'{job_id} needs distinct SHA-256 pins for its comparison assets')
        pins = row.get('alias_sha256', [])
        if len(pins) != len(jobs[job_id].get('aliases', [])) or any(pin != hashes[0] for pin in pins):
            raise ValueError(f'{job_id} has missing or mismatched alias evidence')
        aliases.extend(pins)
        reviews = row['reviews']
        reviewers = [review.get('reviewer') for review in reviews]
        if (len(reviews) != 3 or any(not isinstance(name, str) or not name.strip() for name in reviewers)
                or len({name.strip().casefold() for name in reviewers}) != 3):
            raise ValueError(f'{job_id} requires three distinct reviewers')

        baseline[job_id] = _preference(reviews, 'baseline_preference', job_id)
        if is_hard:
            challenger[job_id] = _preference(reviews, 'challenger_preference', job_id)
            scores = [(r['candidate_score'], r['baseline_score']) for r in reviews]
            if any(type(value) is not int or not 1 <= value <= 5 for pair in scores for value in pair):
                raise ValueError(f'{job_id} scores must be integers from 1 to 5')
            hard_deltas[job_id] = median([new - old for new, old in scores])
        issues = []
        for review in reviews:
            defects = review['severe_defects']
            if not isinstance(defects, list) or any(not isinstance(item, str) or not item.strip() for item in defects):
                raise ValueError(f'{job_id} has invalid severe-defect evidence')
            issues.extend(defects)
        if issues:
            severe[job_id] = issues

    throughput = evidence['throughput']
    reference, optimized, seconds = (throughput[key] for key in
                                     ('uncached_billed_seconds', 'candidate_billed_seconds', 'accepted_seconds'))
    if (not all(map(_positive, (reference, optimized, seconds))) or not throughput.get('gpu')
            or not throughput.get('job_ids') or not set(throughput['job_ids']) <= jobs.keys()):
        raise ValueError('Throughput requires positive matched work and billed GPU timing')
    resume = evidence['resume']
    reused = resume.get('verified_reused_windows')
    resumed = (bool(resume.get('previous_runtime')) and bool(resume.get('new_runtime'))
               and resume['previous_runtime'] != resume['new_runtime']
               and type(reused) is int and reused >= 1 and resume.get('first_rendered_window') == reused)
    baseline_wins = sum(value == 'win' for value in baseline.values())
    challenger_wins = sum(value == 'win' for value in challenger.values())
    ratio = reference / optimized
    expected_aliases = sum(len(job.get('aliases', [])) for job in jobs.values())
    baseline_required = math.ceil(len(jobs) * 0.85)
    challenger_required = max(1, math.ceil(len(hard) * 0.75))
    gates = {
        'baseline': baseline_wins >= baseline_required and all(baseline[job] == 'win' for job in hard),
        'challenger': challenger_wins >= challenger_required,
        'hard_clip_improvement': all(value >= 1 for value in hard_deltas.values()),
        'no_severe_defects': not severe,
        'alias': len(aliases) == expected_aliases,
        'throughput': ratio >= 1.5,
        'fresh_runtime_resume': resumed,
    }
    return {'passes': all(gates.values()), 'gates': gates, 'baseline_wins': baseline_wins,
            'challenger_wins': challenger_wins, 'baseline': baseline, 'challenger': challenger,
            'hard_clip_improvement': hard_deltas, 'severe_defects': severe, 'speedup': ratio,
            'accepted_seconds_per_billed_gpu_hour': seconds * 3600 / optimized}


def size_production(routes, rate, available):
    """Size measured route groups, including cold loads and expected retry work."""
    if not _positive(rate) or not _positive(available) or not routes:
        raise ValueError('Supply an active GPU debit rate, balance and measured routes')
    total = 0.
    for row in routes:
        for key in ('cold_seconds', 'warm_window_seconds', 'finish_seconds', 'retry_seconds', 'resume_seconds'):
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid timing for {key}')
        if not _positive(row['warm_window_seconds']):
            raise ValueError('Each route needs a measured warm window')
        layout = row['windows']
        if not layout or any(type(count) is not int or count < 1 for count in layout):
            raise ValueError('Supply one positive window count per clip in each route')
        total += (row['cold_seconds'] + sum(layout) * row['warm_window_seconds']
                  + len(layout) * row['finish_seconds'] + row['retry_seconds'] + row['resume_seconds'])
    units = total * rate / 3600
    with_reserve = units * 1.20
    return {'gpu_hours': total / 3600, 'cu': units, 'cu_with_reserve': with_reserve,
            'available_cu': available, 'fits': with_reserve <= available}

