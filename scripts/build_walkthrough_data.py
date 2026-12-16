#!/usr/bin/env python3
"""Generate docs/walkthrough/data.js directly from checked-in benchmarks and source constants.

Ensures every benchmark metric, default inspection box, window length, and adapter tensor count
shown on the GitHub Pages site matches the repository source of truth.

It also rewrites the no-JavaScript fallbacks in docs/walkthrough/index.html (the hero grain list
and the 12-preset table) between their `<!-- generated:NAME start/end -->` markers, so readers
without JavaScript see the same numbers app.js draws.
"""
from __future__ import annotations

import ast
import json
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmarks' / 'realism'
SRC = ROOT / 'src' / 'recast_kit'
OUT = ROOT / 'docs' / 'walkthrough' / 'data.js'
INDEX = ROOT / 'docs' / 'walkthrough' / 'index.html'


def parse_constants(path: Path, *names: str) -> dict:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in names:
                found[key] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    if missing:
        raise SystemExit(f'{path} missing expected constants: {sorted(missing)}')
    return found


def build_data() -> dict:
    presets = json.loads((BENCH / 'presets-scorecard.json').read_text(encoding='utf-8'))['rows']
    full = json.loads((BENCH / 'full-scorecard.json').read_text(encoding='utf-8'))['rows']
    phone_band = json.loads((BENCH / 'real-phone-band.json').read_text(encoding='utf-8'))

    probe_consts = parse_constants(SRC / 'realism' / 'probe.py', 'DEFAULT_REAL_PHONE_BAND')
    tells_consts = parse_constants(
        SRC / 'realism' / 'tells.py',
        'DEFAULT_FACE_BOX',
        'DEFAULT_HAIR_BOX',
        'DEFAULT_WALL_BOX',
    )
    engine_consts = parse_constants(SRC / 'engine_v2.py', 'ADAPTER_COUNTS', 'T2V_SKIP')
    pipe_consts = parse_constants(SRC / 'pipeline_v2.py', 'BASE_PROFILE')

    return {
        'band': probe_consts['DEFAULT_REAL_PHONE_BAND'],
        'phoneBand': phone_band,
        'presets': presets,
        'fullScorecard': full,
        'boxes': {
            'face': list(tells_consts['DEFAULT_FACE_BOX']),
            'hair': list(tells_consts['DEFAULT_HAIR_BOX']),
            'wall': list(tells_consts['DEFAULT_WALL_BOX']),
        },
        'adapterCounts': {k: {'pairs': v[0], 'direct': v[1]} for k, v in engine_consts['ADAPTER_COUNTS'].items()},
        't2vSkip': engine_consts['T2V_SKIP'],
        'baseProfile': pipe_consts['BASE_PROFILE'],
        'samples': [
            {
                'clip': 'sample_overgrained_ai.mp4',
                'fps': 30,
                'hfPct': 75.2,
                'skin': 0.0300,
                'hair': 0.98,
                'band': 0.049,
                'floor': 7.57,
                'kbps': 3056,
                'verdict': 'OVER-NOISY (GRAIN TELL)',
            },
            {
                'clip': 'sample_clean_phone.mp4',
                'fps': 30,
                'hfPct': 8.8,
                'skin': 0.0177,
                'hair': 0.33,
                'band': 0.460,
                'floor': 0.00,
                'kbps': 57,
                'verdict': 'IN REAL-PHONE BAND',
            },
        ],
    }


def to_fixed(value: float, digits: int = 2) -> str:
    """Match JavaScript's Number(value).toFixed(digits) for the non-negative values used here."""
    return str(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def js_round(value: float) -> int:
    """Match JavaScript's Math.round for non-negative values."""
    return int(Decimal(value).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def tool_name(label: str) -> str:
    for prefix, name in (('pn-', 'Phone Native'), ('cfr-', 'Camera Forensic'), ('camsim-', 'CamSim v2')):
        if label.startswith(prefix):
            return name
    return 'Combined arm'


# Same samples, order and scale as the phone list app.js draws in the hero (0 to 1.4).
HERO_LIST = (
    ('iphone', 'iPhone clip'),
    ('pn-a-encode', 'Re-encode 4 Mbps'),
    ('ai_baseline', 'Untouched AI clip'),
    ('android', 'Android clip'),
    ('cfr-b-standard', 'Camera Forensic standard'),
    ('camsim-c-balanced', 'CamSim balanced'),
)
HERO_SCALE = 1.4


def render_hero_list(payload: dict) -> str:
    limit = payload['band']['noise_floor_max']
    floors = {r['label']: r['floor'] for r in payload['presets']}
    for row in payload['phoneBand']:
        key = 'iphone' if 'iphone' in row['file'] else 'android' if 'android' in row['file'] else 'ai_baseline'
        floors[key] = row['noise_floor']
    limit_pct = to_fixed(limit / HERO_SCALE * 100, 1)
    lines = [
        '<div class="hero-static-chart">',
        '  <div class="mob-plot-head" aria-hidden="true"><span>Sample</span><span>Phone max</span><span>Grain</span></div>',
        '  <ul aria-label="Grain measured on each sample">',
    ]
    for key, name in HERO_LIST:
        floor = floors[key]
        state = 'is-pass' if floor <= limit else 'is-flag'
        width = to_fixed(min(100, floor / HERO_SCALE * 100), 1)
        lines.append(
            f'    <li class="mob-plot-row"><span class="mob-plot-name">{escape(name)}</span>'
            f'<span class="mob-bar-track" aria-hidden="true"><span class="mob-bar-limit" style="left:{limit_pct}%"></span>'
            f'<span class="mob-bar-fill {state}" style="width:{width}%"></span></span>'
            f'<span class="mob-plot-val {state}">{to_fixed(floor)}</span></li>'
        )
    lines += ['  </ul>', '</div>']
    return '\n'.join(lines)


def render_bench_table(payload: dict) -> str:
    """The "12 presets" view sorted by grain, as app.js renders it, with every row shown."""
    limit = payload['band']['noise_floor_max']
    scale = 1.4
    limit_pct = to_fixed(limit / scale * 100, 1)
    rows = []
    for r in sorted(payload['presets'], key=lambda row: row['floor']):
        in_band = r['floor'] <= limit
        damaged_face = r['face'] < 0.8
        if damaged_face:
            badge = f'<span class="status-tag status-flag">DETAIL LOSS ({js_round((1 - r["face"]) * 100)}%)</span>'
        elif in_band:
            badge = '<span class="status-tag status-pass">IN RANGE</span>'
        else:
            over = max(1, js_round((r['floor'] - limit) / limit * 100))
            badge = f'<span class="status-tag status-flag">+{over}% OVER</span>'
        row_class = 'is-winner' if r['label'] in ('pn-a-encode', 'camsim-control') else 'is-damage' if damaged_face else ''
        width = to_fixed(min(100, r['floor'] / scale * 100), 1)
        over_scale = '<span class="floor-overflow" title="Exceeds 1.4 chart scale">+</span>' if r['floor'] > scale else ''
        rows += [
            f'    <tr class="{row_class}">' if row_class else '    <tr>',
            f'      <td class="c-name"><span class="cand-name">{escape(r["label"])}</span>'
            f'<span class="cand-tool">{escape(tool_name(r["label"]))}</span></td>',
            '      <td class="c-wide"><div class="floor-meter"><div class="floor-track" aria-hidden="true">'
            f'<div class="floor-limit" style="left:{limit_pct}%"></div>'
            f'<div class="floor-fill {"is-pass" if in_band else "is-flag"}" style="width:{width}%"></div></div>'
            f'<span class="mono floor-num">{to_fixed(r["floor"])}{over_scale}</span></div></td>',
            f'      <td class="c-verdict">{badge}</td>',
            f'      <td class="num-col" data-label="Face">{to_fixed(r["face"])}×</td>',
            f'      <td class="num-col" data-label="SSIM">{to_fixed(r["ssim"], 3)}</td>',
            f'      <td class="num-col" data-label="Color ΔE">{to_fixed(r["de"])}</td>',
            f'      <td class="c-tool">{escape(tool_name(r["label"]))}</td>',
            f'      <td class="num-col" data-label="kbps">{js_round(r["kbps"]):,}</td>',
            '    </tr>',
        ]
    return '\n'.join([
        '<table class="data-table bench-cards">',
        '  <thead>',
        '    <tr>',
        '      <th>Preset</th>',
        f'      <th>Grain (phone max {to_fixed(limit)})</th>',
        '      <th>Verdict</th>',
        '      <th class="num-col">Face sharpness</th>',
        '      <th class="num-col"><abbr title="Structural Similarity Index (higher is closer to source)">SSIM</abbr></th>',
        '      <th class="num-col"><abbr title="Oklab perceptual color shift (lower is closer to source)">Color ΔE</abbr></th>',
        '      <th>Tool</th>',
        '      <th class="num-col">kbps</th>',
        '    </tr>',
        '  </thead>',
        '  <tbody>',
        *rows,
        '  </tbody>',
        '</table>',
    ])


def replace_region(html: str, name: str, body: str) -> str:
    """Swap the text between `<!-- generated:NAME start -->` and its end marker, keeping indentation."""
    start, end = f'<!-- generated:{name} start -->', f'<!-- generated:{name} end -->'
    if html.count(start) != 1 or html.count(end) != 1:
        raise SystemExit(f'{INDEX.relative_to(ROOT)} needs exactly one {start} and one {end}')
    head, rest = html.split(start)
    _, tail = rest.split(end)
    indent = head[head.rfind('\n') + 1:]
    block = '\n'.join(indent + line if line else line for line in body.split('\n'))
    return f'{head}{start}\n{block}\n{indent}{end}{tail}'


def main() -> None:
    payload = build_data()
    js = (
        '// Auto-generated by scripts/build_walkthrough_data.py from benchmarks/realism/*.json and src/recast_kit/.\n'
        'window.RECAST_DATA = ' + json.dumps(payload, indent=2) + ';\n'
    )
    OUT.write_text(js, encoding='utf-8')
    print(f'wrote {OUT.relative_to(ROOT)} ({len(js)} bytes)')

    html = INDEX.read_text(encoding='utf-8')
    html = replace_region(html, 'hero-list', render_hero_list(payload))
    html = replace_region(html, 'bench-table', render_bench_table(payload))
    INDEX.write_text(html, encoding='utf-8')
    print(f'updated the no-JavaScript fallbacks in {INDEX.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
