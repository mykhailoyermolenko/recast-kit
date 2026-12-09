#!/usr/bin/env python3
"""Draw the README figures from the benchmark scorecards and the code's own defaults.

Writes a light and a dark SVG of each figure to assets/readme/:

- noise-floor: every preset's noise floor next to the two phone clips, read from
  benchmarks/realism/presets-scorecard.json and real-phone-band.json
- checks: where each `recast tells` check looks, using the default boxes in tells.py
- resume: how a resumed engine run skips saved windows, using the window length in pipeline_v2.py

The figures need only the standard library. Run: python scripts/readme_figures.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets' / 'readme'
BENCH = ROOT / 'benchmarks' / 'realism'
SRC = ROOT / 'src' / 'recast_kit'

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# Ink and muted follow GitHub's own text colours, so the figures sit in the page in either theme.
THEMES = {
    'light': {'ink': '#1f2328', 'muted': '#59636e', 'alarm': '#cf222e', 'canvas': '#ffffff',
              'tint': 0.055, 'leaf': 0.10, 'figure': 0.11, 'cell': 0.30, 'hatch': 0.38},
    'dark': {'ink': '#e6edf3', 'muted': '#9198a1', 'alarm': '#ff7b72', 'canvas': '#0d1117',
             'tint': 0.075, 'leaf': 0.13, 'figure': 0.15, 'cell': 0.34, 'hatch': 0.34},
}

TOOLS = [('pn-', 'Phone Native'), ('cfr-', 'Camera Forensic Realism'), ('camsim-', 'CamSim v2')]
NAMED_PRESETS = {'pn-d-phonefile': 'light denoise', 'pn-a-encode': 'plain 4 Mbps encode'}


def constants(path: Path, *names: str) -> dict:
    """Read literal module-level constants without importing the module."""
    found = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    if missing:
        raise SystemExit(f'{path} no longer defines {sorted(missing)}')
    return found


def num(value: float) -> str:
    return f'{value:.2f}'


class Svg:
    def __init__(self, width: int, height: int, theme: str, title: str, desc: str):
        self.width, self.height, self.t = width, height, THEMES[theme]
        self.title, self.desc = title, desc
        self.defs: list[str] = []
        self.body: list[str] = []

    def add(self, markup: str) -> None:
        self.body.append(markup)

    def text(self, x, y, content, size=13, cls='', anchor='start') -> None:
        """content is plain text, or a list of (text, class) runs."""
        runs = [(content, '')] if isinstance(content, str) else content
        spans = ''.join(f'<tspan class="{c}">{escape(s)}</tspan>' if c else escape(s) for s, c in runs)
        attrs = f' class="{cls}"' if cls else ''
        if anchor != 'start':
            attrs += f' text-anchor="{anchor}"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{attrs}>{spans}</text>')

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=None, opacity=None) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        extra += f' stroke-opacity="{opacity}"' if opacity is not None else ''
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{color}" stroke-width="{width}"{extra}/>')

    def dimension(self, x1, x2, y, color, tick=5, up=False) -> None:
        """A dimension line with end ticks; up=True draws a bracket opening upward."""
        self.line(x1, y, x2, y, color)
        ya, yb = (y - tick, y) if up else (y - tick, y + tick)
        for x in (x1, x2):
            self.line(x, ya, x, yb, color)

    def hatch(self, pid: str, color: str, opacity: float, pitch=7) -> None:
        self.defs.append(
            f'<pattern id="{pid}" width="{pitch}" height="{pitch}" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><line x1="0.5" y1="0" x2="0.5" y2="{pitch}" '
            f'stroke="{color}" stroke-opacity="{opacity}" stroke-width="1"/></pattern>')

    def render(self) -> str:
        t = self.t
        style = (f'text{{font-family:{SANS};font-variant-numeric:tabular-nums;fill:{t["ink"]}}}'
                 f'.m{{fill:{t["muted"]}}}.a{{fill:{t["alarm"]}}}.c{{fill:{t["canvas"]}}}'
                 f'.b{{font-weight:600}}.code{{font-family:{MONO}}}')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
                f'viewBox="0 0 {self.width} {self.height}" role="img" aria-labelledby="title desc">\n'
                f'<title id="title">{escape(self.title)}</title>\n<desc id="desc">{escape(self.desc)}</desc>\n'
                f'<style>{style}</style>\n<defs>{"".join(self.defs)}</defs>\n'
                + '\n'.join(self.body) + '\n</svg>\n')


def square(svg: Svg, x, y, color, filled=True) -> None:
    if filled:
        svg.add(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{color}"/>')
    else:
        svg.add(f'<rect x="{x - 4.25:.1f}" y="{y - 4.25:.1f}" width="8.5" height="8.5" '
                f'fill="none" stroke="{color}" stroke-width="1.5"/>')


def swarm(xs: list[float], gap=12.0) -> list[float]:
    """Vertical offsets that stack squares closer than one square apart."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    offsets = [0.0] * len(xs)
    group: list[int] = []
    for i in order + [None]:
        if i is not None and group and xs[i] - xs[group[-1]] < gap:
            group.append(i)
            continue
        for rank, j in enumerate(group):
            offsets[j] = (rank - (len(group) - 1) / 2) * gap
        group = [i] if i is not None else []
    return offsets


# Figure 1: noise floor ------------------------------------------------------------------------

def noise_floor(theme: str) -> str:
    t = THEMES[theme]
    presets = json.loads((BENCH / 'presets-scorecard.json').read_text(encoding='utf-8'))['rows']
    phones = json.loads((BENCH / 'real-phone-band.json').read_text(encoding='utf-8'))
    pick = {key: next(r['noise_floor'] for r in phones if key in r['file'])
            for key in ('iphone', 'android', 'ai_baseline')}
    limit = constants(SRC / 'realism' / 'probe.py', 'DEFAULT_REAL_PHONE_BAND')[
        'DEFAULT_REAL_PHONE_BAND']['noise_floor_max']
    lanes = {name: [r for r in presets if r['label'].startswith(prefix)] for prefix, name in TOOLS}
    if sum(map(len, lanes.values())) != len(presets) or len(presets) != 12:
        raise SystemExit('Expected 12 presets, each from one of the three tools')
    flagged = [r['floor'] for r in presets if r['floor'] > limit]

    W, H = 840, 380
    x0, x1, vmax = 214.0, 824.0, 1.4
    top, bottom = 64.0, 326.0

    def sx(v: float) -> float:
        return x0 + (x1 - x0) * v / vmax

    desc = (f'Noise floor on one axis. Real phone clips: iPhone {num(pick["iphone"])}, Android '
            f'{num(pick["android"])}. Untouched AI clip: {num(pick["ai_baseline"])}. '
            + ' '.join(f'{name}: ' + ', '.join(num(r["floor"]) for r in sorted(rows, key=lambda r: r["floor"])) + '.'
                       for name, rows in lanes.items())
            + f' {len(flagged)} of {len(presets)} presets are above {num(limit)}.')
    svg = Svg(W, H, theme, 'Noise floor of one AI clip after 12 finishing presets', desc)
    svg.hatch('over', t['muted'], t['hatch'], pitch=8)

    # Reference range and the flagged zone, down every lane.
    svg.add(f'<rect x="{x0:.1f}" y="{top:.1f}" width="{sx(limit) - x0:.1f}" height="{bottom - top:.1f}" '
            f'fill="{t["ink"]}" fill-opacity="{t["tint"]}"/>')
    svg.add(f'<rect x="{sx(limit):.1f}" y="{top:.1f}" width="{x1 - sx(limit):.1f}" height="{bottom - top:.1f}" '
            f'fill="url(#over)"/>')
    svg.line(x0, top, x0, bottom, t['ink'])
    svg.line(sx(limit), top - 4, sx(limit), bottom, t['ink'], 1.25)

    # Dimension lines over the band and over the flagged presets.
    svg.dimension(x0, sx(limit), 46, t['ink'])
    svg.text((x0 + sx(limit)) / 2, 32, 'Range of our two phone clips', 13, anchor='middle')
    lo, hi = sx(min(flagged)), sx(max(flagged))
    svg.dimension(lo, hi, 46, t['alarm'])
    svg.text((lo + hi) / 2, 32, f'{len(flagged)} of {len(presets)} presets flagged as over-noisy',
             13, cls='a b', anchor='middle')

    def lane(y: float, label: str, guide: bool = True) -> None:
        # Reference lanes label their values on the line, so only the preset lanes get a guide.
        svg.text(0, y + 5, label, 14, cls='b')
        if guide:
            svg.line(x0, y, x1, y, t['muted'], 1, dash='2 4', opacity=0.45)

    y_phone, y_ai, y_pn, y_cfr, y_cam = 86.0, 128.0, 170.0, 258.0, 304.0
    lane(y_phone, 'Real phone clips', guide=False)
    square(svg, sx(pick['iphone']), y_phone, t['ink'], filled=False)
    svg.text(sx(pick['iphone']) + 12, y_phone + 4.5, [('iPhone ', ''), (num(pick['iphone']), 'm')])
    square(svg, sx(pick['android']), y_phone, t['ink'], filled=False)
    svg.text(sx(pick['android']) - 12, y_phone + 4.5, [('Android ', ''), (num(pick['android']), 'm')],
             anchor='end')

    lane(y_ai, 'AI clip, untouched', guide=False)
    xa = sx(pick['ai_baseline'])
    svg.line(xa, y_ai + 9, xa, bottom, t['muted'], 1, dash='1 3', opacity=0.9)
    square(svg, xa, y_ai, t['ink'])
    svg.text(xa - 12, y_ai + 4.5, num(pick['ai_baseline']), cls='m', anchor='end')

    rows_y = [197.0, 215.0]
    for y, (name, rows) in zip((y_pn, y_cfr, y_cam), lanes.items()):
        lane(y, name)
        xs = [sx(r['floor']) for r in rows]
        for r, x, dy in zip(rows, xs, swarm(xs)):
            square(svg, x, y + dy, t['alarm'] if r['floor'] > limit else t['ink'])
        named = sorted((r for r in rows if r['label'] in NAMED_PRESETS), key=lambda r: r['floor'])
        for r, ty in zip(named, rows_y):
            x = sx(r['floor'])
            svg.line(x, y + 7, x, ty - 11, t['muted'])
            svg.text(x + 5, ty, [(NAMED_PRESETS[r['label']], ''), (f', face detail {num(r["face"])}×', 'm')],
                     anchor='end')

    # Axis.
    svg.line(x0, bottom, x1, bottom, t['ink'])
    for v in (0, 0.25, 0.5, 0.75, 1.0, 1.25):
        svg.line(sx(v), bottom, sx(v), bottom + 5, t['ink'])
        svg.text(sx(v), bottom + 20, '0' if v == 0 else num(v), 12.5, cls='m', anchor='middle')
    svg.text(x0, bottom + 46, 'Noise floor: the noise left in the flattest 8×8 blocks of the frame. Higher is noisier.',
             13, cls='m')
    return svg.render()


# Figure 2: where each check looks -------------------------------------------------------------

def checks(theme: str) -> str:
    t = THEMES[theme]
    boxes = constants(SRC / 'realism' / 'tells.py', 'DEFAULT_FACE_BOX', 'DEFAULT_HAIR_BOX')
    face, hair = boxes['DEFAULT_FACE_BOX'], boxes['DEFAULT_HAIR_BOX']
    W, H = 840, 392
    fw, fh, gap, top = 124.0, 220.0, 26.0, 30.0
    left = (W - (5 * fw + 4 * gap)) / 2
    svg = Svg(W, H, theme, 'Where each recast tells check looks',
              'Illustration. Five copies of a vertical frame with a person near the top. fps is read from '
              'the stream header. hf% uses the whole frame. skin uses skin-coloured pixels in the face box '
              f'({",".join(map(str, face))}). hair measures flicker between frames in the hair box '
              f'({",".join(map(str, hair))}). floor uses the flattest 8x8 blocks of a full-resolution '
              'square from the centre.')
    svg.text(W, 14, 'Illustration', 12, cls='m', anchor='end')

    def box(fx, fy, b):
        x0, x1, y0, y1 = b
        return fx + x0 * fw, fy + y0 * fh, (x1 - x0) * fw, (y1 - y0) * fh

    def leaf(x, y, w, h):
        svg.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{t["ink"]}" '
                f'fill-opacity="{t["leaf"]}" stroke="{t["ink"]}" stroke-width="1.5"/>')

    def person(fx, fy, cid):
        cx = fx + fw / 2
        shoulders = (f'M{fx + 0.06 * fw:.1f},{fy + fh:.1f} C{fx + 0.08 * fw:.1f},{fy + 0.6 * fh:.1f} '
                     f'{fx + 0.3 * fw:.1f},{fy + 0.47 * fh:.1f} {cx:.1f},{fy + 0.47 * fh:.1f} '
                     f'C{fx + 0.7 * fw:.1f},{fy + 0.47 * fh:.1f} {fx + 0.92 * fw:.1f},{fy + 0.6 * fh:.1f} '
                     f'{fx + 0.94 * fw:.1f},{fy + fh:.1f} Z')
        # Group opacity, so the head, neck and shoulders blend as one shape without seams.
        svg.add(f'<g clip-path="url(#{cid})" fill="{t["ink"]}" opacity="{t["figure"]}">'
                f'<ellipse cx="{cx:.1f}" cy="{fy + 0.235 * fh:.1f}" rx="{0.2 * fw:.1f}" ry="{0.13 * fh:.1f}"/>'
                f'<rect x="{cx - 0.07 * fw:.1f}" y="{fy + 0.34 * fh:.1f}" width="{0.14 * fw:.1f}" '
                f'height="{0.14 * fh:.1f}"/><path d="{shoulders}"/></g>')

    panels = [
        ('fps', 'low frame rate', ['stream header'], None, None),
        ('hf%', 'softness', ['whole frame'], None, None),
        ('skin', 'plastic skin', ['skin-colored pixels', 'in the face box'], '--face', face),
        ('hair', 'hair shimmer', ['flicker between', 'frames, hair box'], '--hair', hair),
        ('floor', 'added grain', ['flattest 8×8 blocks,', 'full-res center crop'], None, None),
    ]
    for i, (key, tell, where, flag, default) in enumerate(panels):
        fx, fy = left + i * (fw + gap), top
        cid = f'frame{i}'
        svg.defs.append(f'<clipPath id="{cid}"><rect x="{fx:.1f}" y="{fy:.1f}" width="{fw:.1f}" height="{fh:.1f}"/></clipPath>')
        if key == 'fps':
            for k in (2, 1):
                d = 7 * k
                svg.add(f'<polyline points="{fx + d:.1f},{fy:.1f} {fx + d:.1f},{fy - d:.1f} {fx + fw + d:.1f},{fy - d:.1f} '
                        f'{fx + fw + d:.1f},{fy + fh - d:.1f} {fx + fw:.1f},{fy + fh - d:.1f}" fill="none" '
                        f'stroke="{t["muted"]}" stroke-width="1"/>')
        person(fx, fy, cid)
        if key == 'hf%':
            leaf(fx, fy, fw, fh)
        elif key in ('skin', 'hair'):
            leaf(*box(fx, fy, default))
        elif key == 'floor':
            side = fw * 640 / 1080  # a 640 px centre square on a 1080x1920 clip
            sx0, sy0, cell = fx + (fw - side) / 2, fy + (fh - side) / 2, side / 8
            flat = [(0, r) for r in range(4)] + [(7, r) for r in range(4)] + [(1, 0), (1, 1), (6, 0), (6, 1), (2, 0)]
            for c, r in flat:
                svg.add(f'<rect x="{sx0 + c * cell:.1f}" y="{sy0 + r * cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                        f'fill="{t["ink"]}" fill-opacity="{t["cell"]}"/>')
            for k in range(1, 8):
                svg.line(sx0 + k * cell, sy0, sx0 + k * cell, sy0 + side, t['muted'], 0.6, opacity=0.7)
                svg.line(sx0, sy0 + k * cell, sx0 + side, sy0 + k * cell, t['muted'], 0.6, opacity=0.7)
            leaf(sx0, sy0, side, side)
        svg.add(f'<rect x="{fx:.1f}" y="{fy:.1f}" width="{fw:.1f}" height="{fh:.1f}" fill="none" '
                f'stroke="{t["muted"]}" stroke-width="1"/>')

        cx, y = fx + fw / 2, fy + fh + 30
        svg.text(cx, y, key, 14, cls='code b', anchor='middle')
        svg.text(cx, y + 20, tell, 13, anchor='middle')
        for k, line in enumerate(where):
            svg.text(cx, y + 40 + 17 * k, line, 12.5, cls='m', anchor='middle')
        if flag:
            svg.text(cx, y + 86, flag, 12.5, cls='code', anchor='middle')
            svg.text(cx, y + 104, ','.join(f'{v:.2f}' for v in default), 12, cls='code m', anchor='middle')
    return svg.render()


# Figure 3: a resumed engine run ---------------------------------------------------------------

def resume(theme: str) -> str:
    t = THEMES[theme]
    profile = constants(SRC / 'pipeline_v2.py', 'BASE_PROFILE')['BASE_PROFILE']
    frames, fps = profile['segment_len'], profile['render_fps']
    if 'max(length, 89)' not in (SRC / 'pipeline_v2.py').read_text(encoding='utf-8'):
        raise SystemExit('pipeline_v2.py changed its adaptive window limit; update the resume figure')
    W, H = 840, 226
    tx, bw, gap, bh = 232.0, 92.0, 6.0, 30.0
    y1, y2 = 58.0, 150.0
    xs = [tx + i * (bw + gap) for i in range(6)]
    svg = Svg(W, H, theme, 'A resumed engine run',
              'Illustration. First run: windows 1 to 3 are saved, the session drops during window 4, '
              'windows 5 and 6 never start. Same command again: windows 1 to 3 are checked against their '
              'SHA-256 and skipped, windows 4 to 6 are rendered.')
    svg.hatch('lost', t['alarm'], 0.9, pitch=5)
    svg.text(W, 14, 'Illustration', 12, cls='m', anchor='end')

    def bar(x, y, style, label=None):
        if style == 'saved':
            svg.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{t["ink"]}"/>')
        elif style == 'skipped':
            svg.add(f'<rect x="{x + 0.75:.1f}" y="{y + 0.75:.1f}" width="{bw - 1.5:.1f}" height="{bh - 1.5:.1f}" '
                    f'fill="{t["ink"]}" fill-opacity="{t["leaf"]}" stroke="{t["ink"]}" stroke-width="1.5"/>')
            cx, cy = x + bw / 2, y + bh / 2
            svg.add(f'<polyline points="{cx - 7:.1f},{cy:.1f} {cx - 2:.1f},{cy + 5:.1f} {cx + 7:.1f},{cy - 5:.1f}" '
                    f'fill="none" stroke="{t["ink"]}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            svg.add(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{bw - 1:.1f}" height="{bh - 1:.1f}" '
                    f'fill="none" stroke="{t["muted"]}" stroke-width="1" stroke-dasharray="4 3"/>')
        if label:
            cls = 'c b' if style == 'saved' else 'm'
            svg.text(x + bw / 2, y + bh / 2 + 4.5, label, 12.5, cls=cls, anchor='middle')

    # Window length.
    svg.dimension(xs[0], xs[0] + bw, 40, t['muted'])
    svg.text(xs[0] + bw / 2, 28, f'{frames}–89 frames, about {round(frames / fps)} s', 12.5, cls='m', anchor='middle')

    # First run.
    svg.text(0, y1 + 12, 'First run', 14, cls='b')
    svg.text(0, y1 + 30, 'Colab disconnects in window 4', 12.5, cls='m')
    for i in range(3):
        bar(xs[i], y1, 'saved', str(i + 1))
    x4, cut = xs[3], xs[3] + 0.55 * bw
    bar(x4, y1, 'pending')
    zig = ' '.join(f'{cut + (3 if k % 2 else -3):.1f},{y1 + k * bh / 6:.1f}' for k in range(7))
    svg.add(f'<polygon points="{x4:.1f},{y1:.1f} {zig} {x4:.1f},{y1 + bh:.1f}" fill="url(#lost)" '
            f'stroke="{t["alarm"]}" stroke-width="1"/>')
    svg.text(x4 + 0.78 * bw, y1 + bh / 2 + 4.5, '4', 12.5, cls='m', anchor='middle')
    svg.line(cut - 3, y1, cut - 3, y1 - 26, t['alarm'], 1.25)
    svg.add(f'<polygon points="{cut - 3:.1f},{y1 - 26:.1f} {cut + 11:.1f},{y1 - 21:.1f} {cut - 3:.1f},{y1 - 16:.1f}" '
            f'fill="{t["alarm"]}"/>')
    svg.text(cut + 16, y1 - 17, 'session drops', 12.5, cls='a')
    for i in (4, 5):
        bar(xs[i], y1, 'pending', str(i + 1))
    svg.dimension(xs[0], xs[2] + bw, y1 + bh + 12, t['ink'], up=True)
    svg.text(xs[0], y1 + bh + 30, 'Saved as each one finishes', 13)
    svg.text(xs[0], y1 + bh + 46, 'lossless, in a SHA-256 chain', 12.5, cls='m')
    svg.dimension(x4, x4 + bw, y1 + bh + 12, t['alarm'], up=True)
    svg.text(x4 + bw / 2, y1 + bh + 30, 'lost', 13, cls='a b', anchor='middle')

    # Same command again.
    svg.text(0, y2 + 12, 'Same command again', 14, cls='b')
    svg.text(0, y2 + 30, 'after you reconnect', 12.5, cls='m')
    for i in range(3):
        bar(xs[i], y2, 'skipped')
    for i in range(3, 6):
        bar(xs[i], y2, 'saved', str(i + 1))
    svg.dimension(xs[0], xs[2] + bw, y2 + bh + 12, t['ink'], up=True)
    svg.text(xs[0], y2 + bh + 30, 'checked, then skipped', 13)
    svg.dimension(xs[3], xs[5] + bw, y2 + bh + 12, t['ink'], up=True)
    svg.text(xs[3], y2 + bh + 30, 'rendered, continuing from window 3', 13)
    return svg.render()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (('noise-floor', noise_floor), ('checks', checks), ('resume', resume)):
        for theme in THEMES:
            path = OUT / f'{name}-{theme}.svg'
            path.write_text(draw(theme), encoding='utf-8')
            print(f'wrote {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
