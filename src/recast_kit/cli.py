"""RecastKit CLI: SCAIL-2 character replacement (v1/v2/Studio) and the CPU-only realism checker."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import zipfile

from .config import RenderSettings, SCHEMA_VERSION
from .jobs import atomic_json, load_character_profile, make_job


def safe_extract(archive: Path, destination: Path):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f'Unsafe archive member: {item.filename}')
        z.extractall(destination)


def inventory(source, manifest, character=None):
    from .media import discover_sources
    profile = load_character_profile(character) if character is not None else None
    sources = discover_sources(Path(source))
    data = {'schema_version': SCHEMA_VERSION, 'source_root_at_preparation': str(Path(source).resolve()),
            'jobs': [make_job(s, character=profile) for s in sources],
            'unique_videos': len(sources), 'source_files': sum(1 + len(s.get('aliases', [])) for s in sources),
            'unique_duration_seconds': sum(s['probe']['duration'] for s in sources)}
    if not sources:
        raise ValueError('No root-level source videos found')
    atomic_json(Path(manifest), data)
    print(f"Inventory: {data['source_files']} files, {data['unique_videos']} unique, {data['unique_duration_seconds']:.3f}s")
    return data


def _settings(path):
    return RenderSettings(**json.loads(Path(path).read_text())) if path else RenderSettings()


def _runner(args):
    from .batch import run_batch, Budget
    manifest = json.loads(Path(args.manifest).read_text())
    settings = _settings(args.settings)
    paths = json.loads(Path(args.paths).read_text())
    budget = Budget(starting_cu=args.cu_balance, cu_per_hour=args.cu_rate,
                    start_time=args.session_started)
    states = run_batch(manifest, Path(args.source), Path(args.refs), Path(args.work),
        Path(args.checkpoint), Path(args.output), Path(args.repo), paths, settings,
        budget, prepare_only=args.prepare_only,
        seconds_per_video_second=args.seconds_per_video_second)
    if any(s['status'].startswith('failed') for s in states):
        return 1
    return 2 if any(s['status'] == 'paused_budget' for s in states) else 0


def benchmark_inputs(args):
    """Create short real benchmark source excerpts with verified checksums and audio."""
    source_manifest = json.loads(Path(args.manifest).read_text())
    source_root = Path(args.source)
    target_root = Path(args.destination)
    inputs = target_root / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    requested = set(getattr(args, 'job', []) or [])
    if requested:
        selected = [j for j in source_manifest['jobs'] if j['id'] in requested or j['source'] in requested]
    else:
        count = getattr(args, 'count', 3)
        selected = source_manifest['jobs'][:count]
    if not selected:
        raise ValueError('No matching benchmark jobs found in manifest')
    frames = getattr(args, 'frames', 81)
    fps = getattr(args, 'fps', 16)
    for job in selected:
        original = source_root / job['source']
        destination = inputs / job['source']
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', '2', '-i', str(original),
            '-t', str(frames / fps), '-map', '0:v:0', '-map', '0:a:0?', '-vf', f'setpts=PTS-STARTPTS,fps={fps}',
            '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-threads', '2',
            '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(destination)], check=True)
    return inventory(inputs, target_root / 'manifest.json', character=getattr(args, 'character', None))


FFMPEG_HINT = (
    'Install FFmpeg so that both ffmpeg and ffprobe are on your PATH '
    '(for example: apt install ffmpeg, brew install ffmpeg, or winget install ffmpeg).'
)


def _run_checker(args) -> int:
    """Run tells/eval/compare with an FFmpeg preflight and one-line errors instead of tracebacks."""
    import shutil
    import sys

    missing = [tool for tool in ('ffmpeg', 'ffprobe') if shutil.which(tool) is None]
    if missing:
        print(f"recast {args.command}: {' and '.join(missing)} not found. {FFMPEG_HINT}", file=sys.stderr)
        return 2
    if args.command == 'tells':
        from .realism.tells import run_cli
    elif args.command == 'eval':
        from .realism.evaluate import run_cli
    else:
        from .realism.make_compare import run_cli
    try:
        return run_cli(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f'recast {args.command}: {exc}', file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog='recast', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    # CPU-only realism checker commands
    tells_cmd = commands.add_parser('tells', help='Score AI tells & real-phone band on any video (CPU, no GPU)')
    tells_cmd.add_argument('files', nargs='+')
    tells_cmd.add_argument('--json', dest='json_out')
    tells_cmd.add_argument('--face', default='', help='x0,x1,y0,y1 normalized face box')
    tells_cmd.add_argument('--hair', default='', help='x0,x1,y0,y1 normalized hair box')
    tells_cmd.add_argument('--wall', default='', help='x0,x1,y0,y1 normalized smooth-wall box')
    tells_cmd.add_argument('--reference-band', help='Optional custom real-phone band JSON')

    eval_cmd = commands.add_parser('eval', help='Compare candidate video vs source on the realism ruler (CPU)')
    eval_cmd.add_argument('--src', required=True)
    eval_cmd.add_argument('--cand', required=True)
    eval_cmd.add_argument('--label', default='candidate')
    eval_cmd.add_argument('--json', dest='json_out', required=True)
    eval_cmd.add_argument('--face', default='', help='x0,x1,y0,y1 normalized face box')
    eval_cmd.add_argument('--hair', default='', help='x0,x1,y0,y1 normalized hair box')

    cmp_cmd = commands.add_parser('compare', help='Build synced side-by-side / 2x2 / 1:1 crop comparison videos')
    cmp_cmd.add_argument('--files', nargs='+', required=True)
    cmp_cmd.add_argument('--labels', nargs='+', required=True)
    cmp_cmd.add_argument('--out', required=True)
    cmp_cmd.add_argument('--layout', default='grid', choices=['grid', 'face', 'hair'])
    cmp_cmd.add_argument('--audio', help='Clip to mux audio from (defaults to first file)')

    # Character-replacement pipeline commands
    inv = commands.add_parser('inventory', help='Build deterministic job manifest from a folder of source clips')
    inv.add_argument('--source', required=True)
    inv.add_argument('--manifest', default='manifest.json')
    inv.add_argument('--character', help='Optional JSON character profile (see examples/demo-character.json)')

    probe = commands.add_parser('probe', help='Inspect local/Colab GPU, RAM, disk, and FFmpeg readiness')
    probe.add_argument('--require-gpu', action='store_true')

    setup = commands.add_parser('setup', help='Clone pinned SCAIL-2 repo and download/verify weights')
    setup.add_argument('--repo', default='/content/SCAIL-2')
    setup.add_argument('--cache', default='/content/recast-cache')
    setup.add_argument('--reports', default='reports')
    setup.add_argument('--sam3-mirror-url', help='Optional authorized mirror/local URL for sam3.pt')
    setup.add_argument('--sam3-mirror-license', default='Original Meta SAM License applies to SAM3 weights')
    setup.add_argument('--skip-dependency-install', action='store_true')
    setup.add_argument('--skip-sam3', action='store_true', help='Only for cases with explicit subject masks')

    run = commands.add_parser('run', help='Run v1 batch preparation and inference')
    for name, default in [('manifest', 'manifest.json'), ('source', 'inputs'), ('refs', 'refs'),
            ('work', '/content/recast-work'), ('checkpoint', '/content/recast-checkpoints'),
            ('output', '/content/recast-output'), ('repo', '/content/SCAIL-2'), ('paths', 'reports/model-paths.json')]:
        run.add_argument('--' + name, default=default)
    run.add_argument('--settings')
    run.add_argument('--prepare-only', action='store_true')
    run.add_argument('--cu-balance', type=float)
    run.add_argument('--cu-rate', type=float)
    run.add_argument('--session-started', type=float)
    run.add_argument('--seconds-per-video-second', type=float)

    bench = commands.add_parser('benchmark-inputs', help='Extract short benchmark excerpts from a manifest')
    bench.add_argument('--manifest', default='manifest.json')
    bench.add_argument('--source', default='inputs')
    bench.add_argument('--destination', default='/content/recast-benchmark')
    bench.add_argument('--character', help='Optional JSON character profile')
    bench.add_argument('--job', action='append', default=[])
    bench.add_argument('--count', type=int, default=3)
    bench.add_argument('--frames', type=int, default=81)
    bench.add_argument('--fps', type=int, default=16)

    extract = commands.add_parser('extract', help='Safely extract a zip archive with path-traversal protection')
    extract.add_argument('archive')
    extract.add_argument('destination')

    export = commands.add_parser('export', help='Zip an output directory for download')
    export.add_argument('--output', default='/content/recast-output')
    export.add_argument('--zip', required=True)

    from . import cli_v2
    cli_v2.add_parser(commands)

    args = parser.parse_args(argv)
    if args.command in ('tells', 'eval', 'compare'):
        return _run_checker(args)
    if args.command == 'modernize':
        return cli_v2.execute(args)
    if args.command == 'inventory':
        inventory(args.source, args.manifest, character=args.character)
    elif args.command == 'probe':
        from .runtime import runtime_probe, preflight
        report = runtime_probe()
        print(json.dumps(report, indent=2))
        issues = preflight(report, require_gpu=args.require_gpu)
        for issue in issues:
            print('CHECK:', issue)
        return int(bool(issues)) if args.require_gpu else 0
    elif args.command == 'setup':
        from .runtime import setup_all
        paths = setup_all(Path(args.repo), Path(args.cache), Path(args.reports),
                          token=os.environ.get('HF_TOKEN'), install=not args.skip_dependency_install,
                          include_sam3=not args.skip_sam3,
                          sam3_mirror_url=args.sam3_mirror_url,
                          sam3_mirror_license=args.sam3_mirror_license)
        atomic_json(Path(args.reports) / 'model-paths.json',
                    json.loads(json.dumps(paths, default=str)))
        print('Setup completed. Model paths recorded without credentials.')
    elif args.command == 'run':
        return _runner(args)
    elif args.command == 'benchmark-inputs':
        benchmark_inputs(args)
    elif args.command == 'extract':
        safe_extract(Path(args.archive), Path(args.destination))
    elif args.command == 'export':
        root = Path(args.output)
        with zipfile.ZipFile(args.zip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(root.rglob('*')):
                if file.is_file():
                    z.write(file, str(file.relative_to(root)))
        print('Exported', args.zip)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
