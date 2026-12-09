#!/usr/bin/env python3
"""Create and deploy RecastKit's free CPU Hugging Face Space in one command.

Usage:
    HF_TOKEN=hf_... python3 scripts/deploy_hf_space.py [--space-name recast-tells]

Uses only Python stdlib + git (no extra packages required) and automatically
updates README.md, docs/walkthrough/index.html, and docs/LAUNCH_KIT.md with
the live Space URL if --update-links is passed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HF_SPACE_DIR = ROOT / 'hf_space'
HF_API = 'https://huggingface.co/api'


def _read_token() -> str:
    token_file = os.environ.get('HF_TOKEN_FILE')
    if token_file:
        token = Path(token_file).read_text(encoding='utf-8').strip()
    else:
        token = (os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN') or '').strip()
    if not token:
        raise SystemExit('Set HF_TOKEN (write access token from https://huggingface.co/settings/tokens) and retry.')
    return token


def _api_json(url: str, token: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Authorization': f'Bearer {token}', 'User-Agent': 'recast-kit'}
    if data is not None:
        headers['Content-Type'] = 'application/json'
    req = Request(url, data=data, headers=headers, method='POST' if data is not None else 'GET')
    with urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode('utf-8'))


def update_live_space_links(root: Path, live_url: str) -> list[str]:
    """Update README, walkthrough, and launch kit to point at the live HF Space URL."""
    targets = [
        (root / 'README.md', [
            ('href="hf_space/"', f'href="{live_url}"'),
            ('(hf_space/)', f'({live_url})'),
        ]),
        (root / 'docs/walkthrough/index.html', [
            ('href="https://github.com/mykhailoyermolenko/recast-kit/tree/main/hf_space"', f'href="{live_url}"'),
        ]),
        (root / 'docs/LAUNCH_KIT.md', [
            ('<HF_SPACE_URL>', live_url),
        ]),
    ]
    changed: list[str] = []
    for path, pairs in targets:
        if not path.is_file():
            continue
        before = path.read_text(encoding='utf-8')
        after = before
        for old, new in pairs:
            after = after.replace(old, new)
        if after != before:
            path.write_text(after, encoding='utf-8')
            changed.append(str(path.relative_to(root)))
    return changed


def deploy(space_name: str, *, update_links: bool = True) -> str:
    token = _read_token()
    who = _api_json(f'{HF_API}/whoami-v2', token)
    username = who['name']
    repo_id = f'{username}/{space_name}'
    live_url = f'https://huggingface.co/spaces/{repo_id}'

    try:
        _api_json(f'{HF_API}/repos/create', token, {
            'type': 'space',
            'name': space_name,
            'sdk': 'gradio',
            'hardware': 'cpu-basic',
            'private': False,
        })
        print(f'Created Hugging Face Space: {live_url}')
    except HTTPError as exc:
        if exc.code == 409:
            print(f'Using existing Hugging Face Space: {live_url}')
        else:
            raise

    with tempfile.TemporaryDirectory(prefix='recast-hf-space-') as tmp:
        stage = Path(tmp) / 'space'
        shutil.copytree(HF_SPACE_DIR, stage)
        subprocess.run(['git', 'init', '-b', 'main'], cwd=stage, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['git', 'add', '.'], cwd=stage, check=True)
        subprocess.run(['git', 'commit', '-m', 'Deploy RecastKit AI Video Tells Checker'], cwd=stage, check=True, stdout=subprocess.DEVNULL)
        # Pass credentials strictly via an ephemeral askpass helper (never in remote URL or logs)
        askpass = Path(tmp) / 'askpass.sh'
        askpass.write_text('#!/bin/sh\necho "$HF_PUSH_TOKEN"\n', encoding='utf-8')
        askpass.chmod(0o700)
        env = {
            **os.environ,
            'HF_PUSH_TOKEN': token,
            'GIT_ASKPASS': str(askpass),
            'GIT_TERMINAL_PROMPT': '0',
        }
        remote = f'https://{username}@huggingface.co/spaces/{repo_id}'
        subprocess.run(['git', 'push', '--force', remote, 'main:main'], cwd=stage, env=env, check=True)

    print(f'Deployed live Space: {live_url}')
    if update_links:
        updated = update_live_space_links(ROOT, live_url)
        if updated:
            print('Updated live Space links in:', ', '.join(updated))
    return live_url


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--space-name', default='recast-tells')
    ap.add_argument('--no-update-links', action='store_true')
    args = ap.parse_args(argv)
    deploy(args.space_name, update_links=not args.no_update_links)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
