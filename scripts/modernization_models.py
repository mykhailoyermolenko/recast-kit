#!/usr/bin/env python3
"""Thin CLI adapters over explicitly installed finishing model repositories."""
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recast_kit.masks import read_rgb_video, write_rgb_video
from recast_kit.media import probe_video


def retime_frames(source, width, height, input_fps, output_fps, count, interpolate):
    """Ask for the exact fractional output timestamp within each source interval."""
    with closing(read_rgb_video(source, width, height)) as frames:
        left = next(frames)
        right = next(frames, None)
        index = 0
        for point in range(count):
            position, remainder = divmod(point * input_fps, output_fps)
            while index < position and right is not None:
                left, right = right, next(frames, None)
                index += 1
            if right is None or not remainder:
                yield left
            else:
                small_left = np.asarray(Image.fromarray(left).resize((32, 32)), dtype=np.float32)
                small_right = np.asarray(Image.fromarray(right).resize((32, 32)), dtype=np.float32)
                cut = np.abs(small_left - small_right).mean() > .28 * 255
                yield left if cut else interpolate(left, right, remainder / output_fps)


def gimm(args):
    sys.path.insert(0, str(Path(args.repo) / 'src'))
    import torch
    from models import create_model
    from omegaconf import OmegaConf
    from utils.utils import InputPadder

    device = torch.device('cuda')
    model, _ = create_model(OmegaConf.load(args.config).arch)
    saved = torch.load(args.weights, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.to(device).eval()
    video = probe_video(args.input)

    def interpolate(left, right, fraction):
        a, b = [torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].float() / 255.
                for frame in (left, right)]
        padder = InputPadder(a.shape, 32)
        a, b = padder.pad(a, b)
        inputs = torch.stack((a, b), dim=2).to(device)
        with torch.inference_mode():
            coords = model.sample_coord_input(1, inputs.shape[-2:], [fraction], device=device,
                                               upsample_ratio=args.ds_factor)
            time = torch.tensor([fraction], dtype=torch.float32, device=device)
            result = model(inputs, [(coords, None)], t=[time], ds_factor=args.ds_factor)
            pixel = padder.unpad(result['imgt_pred'][0])[0].permute(1, 2, 0).float().cpu().numpy()
        return np.rint(pixel.clip(0, 1) * 255).astype(np.uint8)

    size = video['width'], video['height']
    write_rgb_video(args.output, retime_frames(args.input, *size, args.input_fps,
                    args.output_fps, args.frames, interpolate), *size, fps=args.output_fps)


def matanyone(args):
    sys.path.insert(0, args.repo)
    from matanyone2.inference.inference_core import InferenceCore
    from matanyone2.utils.get_default_model import get_matanyone2_model

    model = get_matanyone2_model(args.weights, 'cuda:0')
    processor = InferenceCore(model, device='cuda:0')
    video = probe_video(args.input)
    with tempfile.TemporaryDirectory(dir=Path(args.output).parent) as temporary:
        seed_file = Path(temporary) / 'seed.png'
        with Image.open(args.seed) as mask:
            mask.convert('L').resize((video['width'], video['height']), Image.Resampling.NEAREST).save(seed_file)
        foreground, alpha = processor.process_video(input_path=args.input, mask_path=str(seed_file),
                                          output_path=temporary)
        for artifact, destination in ((alpha, args.output), (foreground, args.foreground)):
            if destination:
                subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-i', artifact, '-map', '0:v:0',
                                '-an', '-c:v', 'ffv1', destination], check=True)


def relay(args):
    repo = Path(args.repo).resolve()
    model_path = Path(args.weights).resolve()
    env = {**os.environ, 'PYTHONPATH': str(repo) + os.pathsep + os.environ.get('PYTHONPATH', ''),
           'lightx2v_path': str(repo), 'model_path': str(model_path)}
    subprocess.run([
        'bash', '-c', 'source "$1/scripts/base/base.sh" && shift && exec "$@"', 'recast-relay',
        str(repo), sys.executable, '-m', 'lightx2v.infer', '--model_cls', 'relayvsr_x2',
        '--task', 'sr', '--model_path', str(model_path), '--config_json', args.config,
        '--video_path', args.input, '--sr_ratio', '2', '--save_result_path', args.output, '--seed', '42',
    ], cwd=repo, env=env, check=True)


def sam31(args):
    import cv2
    import torch
    sys.path.insert(0, args.repo)
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    from recast_kit.track_v2 import select_track

    info = probe_video(args.input)
    width, height = info['width'], info['height']
    with Image.open(args.seed) as image:
        if image.size != (width, height):
            raise ValueError('SAM 3.1 sidecar needs a seed on the normalized canvas')
        seed = np.asarray(image.convert('L')) > 127
    if not seed.any():
        raise ValueError('Empty SAM 3.1 source seed')
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=args.weights, use_fa3=False, async_loading_frames=False)
    session = predictor.handle_request(
        request={'type': 'start_session', 'resource_path': args.input})['session_id']
    try:
        predictor.handle_request(request={'type': 'add_prompt', 'session_id': session,
                                           'frame_index': 0, 'text': 'person'})

        def candidates():
            result = predictor.handle_stream_request(request={
                'type': 'propagate_in_video', 'session_id': session,
                'propagation_direction': 'forward', 'start_frame_index': 0,
            })
            with closing(result):
                for index, row in enumerate(result):
                    if row['frame_index'] != index:
                        raise ValueError(f'Missing SAM 3.1 frame {index}')
                    values = row['outputs']
                    yield [
                        (int(tid), cv2.resize(np.asarray(mask, dtype=np.float32),
                                              (width, height)) > .5)
                        for tid, mask in zip(values['out_obj_ids'], values['out_binary_masks'])
                    ]

        with torch.inference_mode(), closing(candidates()) as detections:
            frames = (np.repeat((mask * 255).astype(np.uint8)[..., None], 3, axis=2)
                      for mask in select_track(detections, seed))
            write_rgb_video(args.output, frames, width, height,
                            fps=round(info['fps']))
        if probe_video(args.output)['frames'] != info['frames']:
            raise ValueError('SAM 3.1 mask does not cover the input timeline')
    finally:
        predictor.handle_request(request={'type': 'close_session', 'session_id': session})


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('gimm', 'matanyone', 'relay', 'sam31'))
    for key in ('repo', 'weights', 'input', 'output'):
        parser.add_argument(f'--{key}', required=True)
    parser.add_argument('--seed')
    parser.add_argument("--foreground")
    parser.add_argument('--config')
    parser.add_argument('--frames', type=int)
    parser.add_argument('--input-fps', type=int)
    parser.add_argument('--output-fps', type=int)
    parser.add_argument('--ds-factor', type=float, default=.5)
    args = parser.parse_args()
    {'gimm': gimm, 'matanyone': matanyone, 'relay': relay, 'sam31': sam31}[args.model](args)


if __name__ == '__main__':
    main()
