#!/usr/bin/env python3
"""Open-weight studio reference editing and a lightweight diagnostic matte."""
import argparse
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recast_kit.jobs import atomic_json
from recast_kit.masks import read_rgb_video, write_rgb_video
from recast_kit.media import probe_video, sha256_file

QWEN_MODEL = 'Qwen/Qwen-Image-Edit-2511'
WAN_ANIMATE_REPO = '1ea34ff48f87168174e12956e200b1d908b1c5ff'
WAN_ANIMATE_WEIGHTS = 'cb93a225fbaf1ca100f54e79da8f994995b689b3'
QWEN_REVISION = '6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9'


def anchor(args):
    import torch
    from diffusers import QwenImageEditPlusPipeline

    if not torch.cuda.is_available():
        raise RuntimeError('Qwen reference editing requires a compatible CUDA runtime')
    with Image.open(args.frame) as source, Image.open(args.identity) as identity:
        scene = source.convert('RGB')
        rgba = identity.convert('RGBA')
        gallery = Image.new('RGB', rgba.size)
        gallery.paste(rgba, mask=rgba.getchannel('A'))
    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        QWEN_MODEL, revision=QWEN_REVISION, torch_dtype=torch.bfloat16,
        cache_dir=args.cache, local_files_only=args.offline,
    )
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to('cuda')
    pipeline.set_progress_bar_config(disable=False)
    with torch.inference_mode():
        generated = pipeline(image=[scene, gallery], prompt=args.prompt, negative_prompt=' ',
                             generator=torch.Generator('cpu').manual_seed(args.seed),
                             num_inference_steps=40, true_cfg_scale=4.0,
                             width=round(scene.width / 16) * 16,
                             height=round(scene.height / 16) * 16).images[0]
    generated.save(args.output)
    atomic_json(args.output.with_suffix('.json'), {
        'model': QWEN_MODEL, 'revision': QWEN_REVISION, 'seed': args.seed,
        'frame_sha256': sha256_file(args.frame), 'reference_identity_sha256': sha256_file(args.identity),
        'output_sha256': sha256_file(args.output), 'prompt': args.prompt, 'status': 'pending_review',
    })


def cutout(args):
    with Image.open(args.image) as image, Image.open(args.mask) as mask:
        result = image.convert('RGBA')
        alpha = mask.convert('L')
        if result.size != alpha.size or alpha.getextrema()[1] < 96:
            raise ValueError('Reviewed matte must match the reference and cover its subject')
        result.putalpha(alpha)
        result.save(args.output)


def rvm(args):
    import onnxruntime as ort

    if sha256_file(args.weights) != args.sha256:
        raise ValueError('Diagnostic RVM checkpoint does not match its pin')
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(args.threads, 8)
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.weights), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    info = probe_video(args.input)
    width, height = info['width'], info['height']
    ratio = np.asarray([min(.5, 256 / max(width, height))], dtype=np.float32)

    def alphas():
        recurrent = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
        with closing(read_rgb_video(args.input, width, height)) as frames:
            for pixels in frames:
                source = pixels.transpose(2, 0, 1)[None].astype(np.float32) / 255
                inputs = {'src': source, 'downsample_ratio': ratio}
                inputs.update((f'r{i + 1}i', value) for i, value in enumerate(recurrent))
                _, alpha, *recurrent = session.run(None, inputs)
                alpha = np.rint(alpha[0, 0].clip(0, 1) * 255).astype(np.uint8)
                yield np.repeat(alpha[:, :, None], 3, axis=2)
    write_rgb_video(args.output, alphas(), width, height, fps=info['fps'])


def challenger(args):
    from recast_kit.finish_v2 import delivery_frames
    from recast_kit.media import mux_output
    from recast_kit.qa_v2 import verify_candidate

    repo, weights = args.repo.resolve(), args.weights.absolute()
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != WAN_ANIMATE_REPO:
        raise ValueError('Wan 2.2 checkout is outside the frozen benchmark revision')
    if weights.name != WAN_ANIMATE_WEIGHTS or weights.parent.name != 'snapshots':
        raise ValueError('Use the Hugging Face snapshot directory for the pinned Wan 2.2 weights')
    args.work.mkdir(parents=True, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.work.resolve() / 'raw.mp4'
    processed = args.work.resolve() / 'processed'
    source, reference = args.input.resolve(), args.reference.resolve()
    subprocess.run([
        sys.executable, 'wan/modules/animate/preprocess/preprocess_data.py',
        '--ckpt_path', str(weights / 'process_checkpoint'), '--video_path', str(source),
        '--refer_path', str(reference), '--save_path', str(processed),
        '--resolution_area', '1280', '720', '--iterations', '3', '--k', '7',
        '--w_len', '1', '--h_len', '1', '--replace_flag',
    ], cwd=repo, check=True)
    subprocess.run([
        sys.executable, 'generate.py', '--task', 'animate-14B', '--ckpt_dir', str(weights),
        '--src_root_path', str(processed), '--refert_num', '1', '--replace_flag',
        '--use_relighting_lora', '--base_seed', str(args.seed), '--save_file', str(raw),
    ], cwd=repo, check=True)
    info = probe_video(raw)
    total = delivery_frames(source)
    if info['fps'] != 30 or info['frames'] < total - 1:
        raise ValueError('Wan 2.2 output does not cover the comparison timeline')
    mux_output(raw, source, args.output, total, 30, crop_padding=True)
    certificate = verify_candidate(args.output, source)
    atomic_json(args.output.with_suffix('.json'), {
        **certificate, 'engine': 'Wan2.2-Animate-14B', 'revision': revision,
        'weights_revision': WAN_ANIMATE_WEIGHTS, 'source_sha256': sha256_file(source),
        'reference_sha256': sha256_file(reference), 'seed': args.seed,
    })


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser('anchor')
    create.set_defaults(action=anchor)
    for name in ('frame', 'identity', 'output', 'cache'):
        create.add_argument(f'--{name}', type=Path, required=True)
    create.add_argument('--prompt', required=True)
    create.add_argument('--seed', type=int, default=12345)
    create.add_argument('--cpu-offload', action='store_true')
    create.add_argument('--offline', action='store_true')
    remove = commands.add_parser('cutout')
    remove.set_defaults(action=cutout)
    for name in ('image', 'mask', 'output'):
        remove.add_argument(f'--{name}', type=Path, required=True)
    matte = commands.add_parser('rvm')
    matte.set_defaults(action=rvm)
    for name in ('input', 'weights', 'output'):
        matte.add_argument(f'--{name}', type=Path, required=True)
    matte.add_argument('--sha256', required=True)
    matte.add_argument('--threads', type=int, default=4)
    wan = commands.add_parser('challenger')
    wan.set_defaults(action=challenger)
    for name in ('repo', 'weights', 'input', 'reference', 'work', 'output'):
        wan.add_argument(f'--{name}', type=Path, required=True)
    wan.add_argument('--seed', type=int, default=12345)
    args = parser.parse_args()
    args.action(args)


if __name__ == '__main__':
    main()
