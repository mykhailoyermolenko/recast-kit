"""CLI entry points for the opt-in modernization workflow."""
import json
import os
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

from .batch import Budget
from .jobs import atomic_json
from .media import sha256_file
from .pipeline_v2 import (
    ADAPTERS,
    PROFILES,
    copy_verified,
    planned_windows,
    read_json,
    select_pilot_jobs,
    select_window_length,
    upgrade_manifest,
    validate_v2,
)
from .qa_v2 import DECISIONS, publish_candidate, verify_candidate


def add_parser(commands):
    command = commands.add_parser('modernize', help='Run the v2 Colab pipeline')
    steps = command.add_subparsers(dest='modernize_command', required=True)
    manifest = steps.add_parser('manifest')
    manifest.add_argument('--from', dest='original', default='manifest.json')
    manifest.add_argument('--output', required=True)
    manifest.add_argument('--profile', choices=PROFILES, default='fast')
    manifest.add_argument('--alternate', choices=PROFILES)
    manifest.add_argument('--finish', choices=('raw', 'flow'), default='flow')
    manifest.add_argument('--job', action='append', default=[])
    manifest.add_argument('--pilot', action='store_true')
    manifest.add_argument('--pilot-count', type=int, default=4)
    manifest.add_argument('--adaptive-windows', action='store_true')
    manifest.add_argument('--cache-conditioning', action='store_true')
    pilot = steps.add_parser('score-pilot')
    pilot.add_argument('--scorecard', required=True)
    pilot.add_argument('--primary-job', help='Optional job ID that must win playback')
    studio = steps.add_parser('studio-pilot', help='Prepare a matched 49-frame pilot excerpt')
    studio.add_argument('--manifest', default='manifest.json')
    studio.add_argument('--source', default='inputs')
    studio.add_argument('--job', help='Job ID to extract (defaults to first pilot job)')
    studio.add_argument('--reference', required=True)
    studio.add_argument('--mask', required=True)
    studio.add_argument('--approved')
    studio.add_argument('--output', required=True)
    score = steps.add_parser('studio-score', help='Evaluate the full studio release gates')
    score.add_argument('--manifest', default='manifest.json')
    score.add_argument('--evidence', required=True)
    size = steps.add_parser('studio-budget', help='Compute a conservative production CU estimate')
    size.add_argument('--routes', required=True)
    size.add_argument('--rate', required=True, type=float)
    size.add_argument('--available', required=True, type=float)
    adapters = steps.add_parser('adapters')
    adapters.add_argument('--repo', default='/content/SCAIL-2')
    adapters.add_argument('--cache', required=True)
    adapters.add_argument('--paths', required=True)
    adapters.add_argument('--name', choices=ADAPTERS, action='append', required=True)
    run = steps.add_parser('run')
    run.add_argument('--manifest', required=True)
    run.add_argument('--paths', required=True)
    run.add_argument('--checkpoint', required=True)
    run.add_argument('--output', required=True)
    run.add_argument('--source', default='inputs')
    run.add_argument('--refs', default='refs')
    run.add_argument('--repo', default='/content/SCAIL-2')
    run.add_argument('--work', default='/content/recast-v2-scratch')
    run.add_argument('--label', default='batch')
    run.add_argument('--phase', choices=('prepare', 'render', 'finish', 'all'), default='all')
    run.add_argument('--cu-balance', type=float)
    run.add_argument('--cu-rate', type=float)
    run.add_argument('--session-started', type=float)
    run.add_argument('--seconds-per-window', type=float)
    run.add_argument('--max-windows', type=int)
    review = steps.add_parser('review')
    review.add_argument('--candidate', required=True)
    review.add_argument('--decision', choices=DECISIONS, required=True)
    review.add_argument('--notes', required=True)
    review.add_argument('--output', required=True)
    fetch = steps.add_parser('fetch')
    fetch.add_argument('--session', required=True)
    fetch.add_argument('--auth', choices=('adc', 'oauth2'), default='adc')
    fetch.add_argument('--report', required=True)
    fetch.add_argument('--job', required=True)
    fetch.add_argument('--source', default='inputs')
    fetch.add_argument('--output', required=True)
    release = steps.add_parser('release')
    release.add_argument('--manifest', required=True)
    release.add_argument('--job', required=True)
    release.add_argument('--source', default='inputs')
    release.add_argument('--candidate', required=True)
    release.add_argument('--review', required=True)
    release.add_argument('--report', help='Run report with matching candidate hash and GPU timings')
    release.add_argument('--output', required=True)


def _receive(args):
    report = read_json(args.report)
    if report.get('schema_version') != 2:
        raise ValueError('Expected a v2 remote report')
    item = next((row for row in report['jobs'] if row['job_id'] == args.job), None)
    if item is None or item['status'] not in ('pending_review', 'delivered', 'review_blocked'):
        raise ValueError('The remote record has no verified candidate for this job')
    source_root = Path(args.source).resolve()
    source = (source_root / item['source']).resolve()
    remote = PurePosixPath(item['candidate'])
    if not source.is_relative_to(source_root) or not remote.is_absolute() or '..' in remote.parts:
        raise ValueError('Invalid candidate or source path')
    output = Path(args.output).resolve()
    if output.is_relative_to(source_root):
        raise ValueError('Candidate directory must be outside of source media')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / 'candidate.mp4'
        subprocess.run(['colab', '--auth', args.auth, 'download', '-s', args.session,
                        str(remote), str(staged)], check=True)
        record = verify_candidate(staged, source)
        if record['sha256'] != item['candidate_sha256']:
            raise ValueError('Downloaded file differs from the remote report')
        if output.is_file() and sha256_file(output) != record['sha256']:
            raise ValueError(f'Existing candidate has different content: {output}')
        copy_verified(staged, output, record['sha256'])
    print(json.dumps(record, indent=2))


def _score(scorecard, primary_job=None):
    if not isinstance(scorecard, dict) or not scorecard:
        raise ValueError('Scorecard must contain at least one pilot job')
    for row in scorecard.values():
        if row['playback'] not in ('win', 'tie', 'loss') or type(row['new_severe_defect']) is not bool:
            raise ValueError('Every pilot needs a playback grade and a severe-defect decision')
    wins = sum(row['playback'] == 'win' for row in scorecard.values())
    severe = sum(row['new_severe_defect'] for row in scorecard.values())
    required_wins = max(1, (len(scorecard) * 3 + 3) // 4)
    anchor = primary_job or next(iter(scorecard))
    if anchor not in scorecard:
        raise ValueError(f'Primary pilot job {anchor!r} missing from scorecard')
    return {'wins': wins, 'total': len(scorecard), 'new_severe_defects': severe,
            'passes': wins >= required_wins and scorecard[anchor]['playback'] == 'win' and severe == 0}


def execute(args):
    action = args.modernize_command
    if action == 'manifest':
        if args.pilot and args.job:
            raise ValueError('Choose --pilot or select explicit jobs')
        original = read_json(args.original)
        job_ids = select_pilot_jobs(original, limit=args.pilot_count) if args.pilot else args.job
        manifest = upgrade_manifest(original, job_ids=job_ids, profile=args.profile)
        for name in {args.profile, args.alternate} - {None}:
            selected = manifest['profiles'][name]
            if args.adaptive_windows:
                selected['adaptive_windows'] = True
            if args.cache_conditioning:
                selected['cache_conditioning'] = True
        profile = manifest['profiles'][args.profile]
        planned = 0
        for job in manifest['jobs']:
            job.update(finish=args.finish)
            if args.alternate:
                job['alternate'] = args.alternate
            count = max(1, int(job['original']['duration'] * profile['render_fps'] + .5))
            selected = {**profile, 'segment_len': select_window_length(count, profile)}
            planned += len(planned_windows(count, selected))
        validate_v2(manifest)
        atomic_json(Path(args.output), manifest)
        print(f"{len(manifest['jobs'])} unique sources, {planned} projected windows, {args.profile}, 30 fps delivery.")
    elif action == 'score-pilot':
        report = _score(read_json(args.scorecard), primary_job=getattr(args, 'primary_job', None))
        print(json.dumps(report, indent=2))
        return 0 if report['passes'] else 2
    elif action == 'studio-pilot':
        from .studio import prepare_studio_pilot
        result = prepare_studio_pilot(read_json(args.manifest), args.source, args.reference,
                                      args.mask, args.output, args.approved,
                                      job_id=getattr(args, 'job', None))
        print(json.dumps(result, indent=2))
    elif action == 'studio-score':
        from .studio import studio_score
        result = studio_score(read_json(args.manifest), read_json(args.evidence))
        print(json.dumps(result, indent=2))
        return 0 if result['passes'] else 2
    elif action == 'studio-budget':
        from .studio import size_production
        result = size_production(read_json(args.routes), args.rate, args.available)
        print(json.dumps(result, indent=2))
        return 0 if result['fits'] else 2
    elif action == 'adapters':
        from .engine_v2 import install_adapters
        paths = install_adapters(args.repo, args.cache, read_json(args.paths), args.name, os.environ.get('HF_TOKEN'))
        atomic_json(Path(args.paths), paths)
    elif action == 'run':
        from .queue_v2 import RestartWorker, run_queue
        if args.seconds_per_window is not None and args.seconds_per_window <= 0:
            raise ValueError('Estimated seconds per window must be positive')
        try:
            report = run_queue(read_json(args.manifest), args.source, args.refs, args.work,
                               args.checkpoint, args.output, args.repo, read_json(args.paths),
                               phase=args.phase, label=args.label, max_windows=args.max_windows,
                               seconds_per_window=args.seconds_per_window,
                               budget=Budget(starting_cu=args.cu_balance, cu_per_hour=args.cu_rate,
                                             start_time=args.session_started))
        except RestartWorker as error:
            print(str(error), flush=True)
            return 75
        print(json.dumps(report, indent=2))
        if any(job['status'].startswith('failed') for job in report['jobs']):
            return 1
        if any(job['status'] in ('paused_budget', 'review_blocked') for job in report['jobs']):
            return 2
    elif action == 'fetch':
        _receive(args)
    elif action == 'review':
        candidate = Path(args.candidate)
        if not args.notes.strip():
            raise ValueError('Add a review note')
        atomic_json(Path(args.output), {'candidate_sha256': sha256_file(candidate),
                                         'decision': args.decision, 'notes': args.notes.strip()})
    elif action == 'release':
        from .jobs import resolve_source
        manifest = validate_v2(read_json(args.manifest))
        job = next((item for item in manifest['jobs'] if item['id'] == args.job), None)
        if job is None:
            raise ValueError(f'Unknown job {args.job}')
        source_root, output = Path(args.source).resolve(), Path(args.output).resolve()
        if output.is_relative_to(source_root):
            raise ValueError('Delivery directory must be outside the source root')
        source = resolve_source(source_root, job)
        if sha256_file(source) != job['sha256']:
            raise ValueError('Source no longer matches the manifest hash')
        record = verify_candidate(args.candidate, source)
        timing = {}
        profile = job['profile']
        if args.report:
            rows = read_json(args.report)['jobs']
            row = next((item for item in rows if item['job_id'] == job['id']
                        and item.get('candidate_sha256') == record['sha256']), None)
            if row is None:
                raise ValueError('Run report does not contain this exact candidate')
            timing = {key: row[key] for key in ('render_seconds', 'postprocess_seconds',
                                               'peak_allocated_gib') if key in row}
            profile = row['profile']
        files = publish_candidate(job, args.candidate, record['sha256'], args.review, output)
        if not files:
            raise ValueError('Release requires an acceptance record for the exact candidate')
        receipt = {'job_id': job['id'], 'profile': profile, 'source_sha256': job['sha256'],
                   'candidate_sha256': record['sha256'], 'outputs': files,
                   'review': read_json(args.review), **timing}
        atomic_json(output / '.recast-receipts' / f"{job['id']}.json", receipt)
        print(json.dumps(receipt, indent=2))
    return 0
