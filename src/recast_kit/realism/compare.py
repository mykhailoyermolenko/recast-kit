"""Aggregate pairwise evaluation JSONs into a clean Markdown + JSON scorecard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

COLS = [
    ('label', 'candidate'), ('ssim', 'SSIM'), ('de', 'dE'), ('de_skin', 'dE skin'),
    ('face', 'face sharp'), ('shimmer', 'shimmer'), ('blocky', 'blocky'),
    ('dead', 'dead %'), ('floor', 'floor'), ('sd', 'med sd'), ('kbps', 'kbps'), ('fps', 'fps'),
]


def _fmt(v, nd: int = 2) -> str:
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def build_scorecard(files: list[str | Path], out_dir: str | Path) -> dict:
    rows = []
    for f in files:
        try:
            m = json.loads(Path(f).read_text(encoding='utf-8'))
        except Exception:
            continue
        if 'psnr_luma' not in m:
            continue
        p = m.get('probe') if isinstance(m.get('probe'), dict) else {}
        c = m.get('cand') if isinstance(m.get('cand'), dict) else {}
        rows.append({
            'label': m.get('label') or Path(f).stem,
            'file': m.get('cand_file') or '—',
            'ssim': m.get('ssim_luma'),
            'psnr': m.get('psnr_luma'),
            'de': m.get('delta_e_oklab_mean'),
            'de_skin': m.get('delta_e_skin_mean'),
            'face': m.get('sharpness_face_ratio'),
            'shimmer': m.get('static_shimmer_ratio'),
            'flicker': m.get('flicker_index'),
            'flicker_src': m.get('flicker_src'),
            'blocky': m.get('blockiness_cand'),
            'blocky_src': m.get('blockiness_src'),
            'dead': p.get('dead_flat_pct'),
            'floor': p.get('noise_floor'),
            'sd': p.get('median_block_sd'),
            'kbps': c.get('bitrate_kbps'),
            'fps': c.get('fps'),
            'dur': c.get('duration_s'),
        })
    rows.sort(key=lambda r: r['label'])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {'rows': rows}
    (out / 'scorecard.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    hdr = '| ' + ' | '.join(t for _, t in COLS) + ' |\n' + '|' + '---|' * len(COLS) + '\n'
    body = ''.join(
        '| ' + ' | '.join(_fmt(r[k], 0 if k in ('kbps', 'fps') else 2) for k, _ in COLS) + ' |\n'
        for r in rows
    )
    md = (
        '# Realism Scorecard\n\n' + hdr + body
        + '\n`SSIM`/`dE`/`dE skin` vs source · `face sharp` = face-box Laplacian variance × source · '
        + '`shimmer` = temporal std in static blocks × source · `blocky` = 8×8 boundary ratio · '
        + '`dead %`/`floor`/`med sd` = native 8×8 texture band.\n'
    )
    (out / 'scorecard.md').write_text(md, encoding='utf-8')
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', default='scorecard_out')
    args = ap.parse_args(argv)
    build_scorecard(args.files, args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
