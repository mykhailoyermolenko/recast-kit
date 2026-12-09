"""Delivery timeline and source-background finishing."""
import subprocess
import tempfile
from contextlib import ExitStack, closing
from itertools import repeat
from pathlib import Path

import numpy as np
from PIL import Image

from .batch import _restore_canvas
from .masks import read_rgb_video, write_rgb_video
from .media import _round_half_up, mux_output, probe_video

DELIVERY_FPS = 30


def delivery_frames(source, fps=DELIVERY_FPS):
    return max(1, _round_half_up(probe_video(source)['duration'] * fps))


def _ffmpeg(*arguments):
    subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-threads', '2',
                    '-filter_threads', '2', *map(str, arguments)], check=True)


def _run_adapter(command, **arguments):
    """Use explicit, pinned local model adapters with no shell expansion."""
    if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
        raise ValueError('Model adapter must be a nonempty argv list')
    subprocess.run([argument.format_map({key: str(value) for key, value in arguments.items()})
                    for argument in command], check=True)


def _retime(source, output, method, input_fps, count, command=None, *, fps=DELIVERY_FPS):
    if input_fps != fps and method == 'gimm':
        _run_adapter(command, input=source, output=output, input_fps=input_fps,
                     output_fps=fps, frames=count)
    else:
        prefix = ''
        if input_fps != fps and method == 'flow':
            prefix = (f'tpad=stop_mode=clone:stop=3,minterpolate=fps={fps}:mi_mode=mci:'
                      'mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=fdiff,')
        filters = (f'setpts=PTS-STARTPTS,{prefix}fps={fps}:round=near:start_time=0,'
                   f'tpad=stop_mode=clone:stop=-1,trim=end_frame={count}')
        _ffmpeg('-i', source, '-an', '-vf', filters, '-frames:v', count,
                '-c:v', 'libx264rgb', '-crf', 0, '-pix_fmt', 'rgb24', '-threads', 2, output)
    info = probe_video(output)
    if info['frames'] != count or abs(info['fps'] - fps) > .001:
        raise ValueError(f'{method} output does not match the requested delivery timeline')
    return info


def _linear(rgb):
    values = rgb.astype(np.float32) / 255
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def _srgb(values):
    values = values.clip(0, 1)
    values = np.where(values <= .0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - .055)
    return np.rint(values * 255).astype(np.uint8)


def _grade_at(keyframes, frame):
    times = [item['frame'] for item in keyframes]
    gains = np.asarray([item['gain'] for item in keyframes], dtype=np.float32)
    return tuple(np.interp(frame, times, channel) for channel in gains.T)


def composite_frame(source, generated, alpha, old, *, plate=None, occlusion=None, contact=None,
                    shadow=None, foreground_gain=None, grain=None):
    """Composite in linear light and retain exact source pixels where coverage is zero."""
    if source.shape != generated.shape or alpha.shape != source.shape[:2] or old.shape != alpha.shape:
        raise ValueError('Mismatched compositing layers')
    if not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError('Matting alpha is out of range')
    if contact is not None:
        alpha = np.maximum(alpha, contact)
    protected = np.zeros_like(old) if occlusion is None else np.asarray(occlusion, dtype=bool)
    alpha = np.where(protected, 0., alpha)
    # Only solid original-actor pixels require a clean plate. Semi-transparent
    # edges in an approved source matte stay out of the exposed-actor test.
    exposed = np.asarray(old, dtype=bool) & (alpha < .98) & ~protected
    if exposed.any() and plate is None:
        raise ValueError('Original subject is exposed. Supply a verified clean plate or review a patch.')
    background = source.copy()
    if plate is not None:
        background[exposed] = plate[exposed]
    if shadow is not None:
        if shadow.shape != alpha.shape or not np.isfinite(shadow).all() or np.any((shadow < 0) | (shadow > 1)):
            raise ValueError('Shadow opacity must be spatially aligned and in range')
        region = (shadow > 0) & ~protected & (alpha < 1)
        background[region] = _srgb(_linear(background[region]) * (1 - shadow[region, None]))
    blend = (alpha > 0) & (alpha < 1)
    opaque = alpha >= 1
    result = background
    if foreground_gain is not None or grain is not None:
        region = alpha > 0
        foreground = _linear(generated[region])
        if foreground_gain is not None:
            foreground *= foreground_gain
        if grain is not None:
            foreground += grain[region, None]
        generated = generated.copy()
        generated[region] = _srgb(foreground)
    result[opaque] = generated[opaque]
    if blend.any():
        weight = alpha[blend][:, None]
        result[blend] = _srgb(_linear(generated[blend]) * weight
                              + _linear(background[blend]) * (1 - weight))
    return result


def _compose(timed, alpha_timed, source, count, profile, prepared, output):
    source_probe = probe_video(source)
    size = (source_probe['width'], source_probe['height'])
    generated_probe = probe_video(timed)
    canvas = (generated_probe['width'], generated_probe['height'])
    if prepared['target'][0] * canvas[1] != prepared['target'][1] * canvas[0]:
        raise ValueError('Super-resolution changed the render canvas aspect ratio')
    with ExitStack() as streams:
        def reader(path, geometry, fps=None):
            return streams.enter_context(closing(read_rgb_video(path, *geometry, fps=fps)))

        source_frames = reader(source, size, DELIVERY_FPS)
        generated_frames = reader(timed, canvas)
        alpha_frames = reader(alpha_timed, canvas)
        old_at_delivery = profile.get('subject_mask_delivery')
        old = (reader(old_at_delivery, size) if old_at_delivery else
               reader(prepared['source_matte'], tuple(prepared['target']), DELIVERY_FPS))
        occlusion = (reader(profile['occlusion'], size) if profile.get('occlusion') else repeat(None))
        shadow = reader(profile['shadow_matte'], size, DELIVERY_FPS) if profile.get('shadow_matte') else repeat(None)
        grade = profile.get('foreground_grade', [])
        grain_strength = profile.get('foreground_grain', 0)
        contact = (reader(profile['contact_matte'], size) if profile.get('contact_matte') else repeat(None))
        plate_path = profile.get('clean_plate')
        if plate_path and Path(plate_path).suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'):
            with Image.open(plate_path) as image:
                if image.size != size:
                    raise ValueError('Clean plate dimensions differ from source')
                plate = repeat(np.asarray(image.convert('RGB')))
        else:
            plate = reader(plate_path, size, DELIVERY_FPS) if plate_path else repeat(None)

        def frames():
            last_bg = last_actor = None
            for index in range(count):
                background = next(source_frames, None)
                actor = next(old, None)
                if background is None and index == count - 1:
                    background = last_bg
                if actor is None and index == count - 1 and not old_at_delivery:
                    actor = last_actor
                generated_frame, alpha = next(generated_frames, None), next(alpha_frames, None)
                cover, contact_frame, clean = next(occlusion, None), next(contact, None), next(plate, None)
                shadow_frame = next(shadow, None)
                if (any(layer is None for layer in (background, actor, generated_frame, alpha))
                        or (profile.get('occlusion') and cover is None)
                        or (profile.get('contact_matte') and contact_frame is None)
                        or (profile.get('shadow_matte') and shadow_frame is None)
                        or (plate_path and clean is None)):
                    raise ValueError(f'Incomplete compositing layers at delivery frame {index}')
                last_bg, last_actor = background, actor
                if not old_at_delivery:
                    actor = _restore_canvas(actor, size, mask=True)
                alpha = _restore_canvas(alpha[:, :, 0], size).astype(np.float32) / 255.
                grain = (np.random.default_rng(index).normal(0, grain_strength, alpha.shape).astype(np.float32)
                         if grain_strength else None)
                try:
                    yield composite_frame(background, _restore_canvas(generated_frame, size), alpha,
                                          actor[:, :, 0] > 127, plate=clean,
                                          occlusion=cover[:, :, 0] > 127 if cover is not None else None,
                                          contact=contact_frame[:, :, 0] / 255. if contact_frame is not None else None,
                                          shadow=shadow_frame[:, :, 0] / 255. if shadow_frame is not None else None,
                                          foreground_gain=_grade_at(grade, index) if grade else None,
                                          grain=grain)
                except ValueError as error:
                    raise ValueError(f'Delivery frame {index}: {error}') from error

        write_rgb_video(output, frames(), *size, fps=DELIVERY_FPS)


def finishing_inputs(profile):
    return {key: Path(profile[key]) for key in ('alpha', 'matte_seed', 'clean_plate',
            'occlusion', 'contact_matte', 'shadow_matte', 'subject_mask_delivery') if profile.get(key)}


def finish_candidate(raw, source, prepared, profile, output):
    raw, source, output = map(Path, (raw, source, output))
    if profile['mode'] not in ('raw', 'matte'):
        raise ValueError('Finishing mode must be raw or matte')
    method = profile['interpolation']
    if method not in ('duplicate', 'flow', 'gimm'):
        raise ValueError('Unknown interpolation mode')
    fps = prepared['fps']
    count = delivery_frames(source)
    with tempfile.TemporaryDirectory(prefix='recast-finish-', dir=output.parent) as work:
        work = Path(work)
        if profile.get('vsr_command'):
            enhanced = work / 'enhanced.mkv'
            _run_adapter(profile['vsr_command'], input=raw, output=enhanced,
                         input_fps=fps, output_fps=fps, frames=prepared['frames'])
            info = probe_video(enhanced)
            if info['frames'] != prepared['frames'] or abs(info['fps'] - fps) > .001:
                raise ValueError('Super-resolution changed the render timeline')
            raw = enhanced
        timed = work / 'timed.mkv'
        _retime(raw, timed, method, fps, count, profile.get('gimm_command'))
        crop_padding = True
        if profile['mode'] == 'matte':
            alpha = profile.get('alpha')
            matte_at_delivery = profile.get('matte_at_delivery', False)
            matte_input = timed if matte_at_delivery else raw
            matte_fps = DELIVERY_FPS if matte_at_delivery else fps
            matte_frames = count if matte_at_delivery else prepared['frames']
            foreground = None
            if alpha is None and profile.get('matte_command') and profile.get('matte_seed'):
                alpha = work / 'alpha.mkv'
                if profile.get('matte_emits_foreground'):
                    foreground = work / 'foreground.mkv'
                _run_adapter(profile['matte_command'], input=matte_input, output=alpha,
                             seed=profile['matte_seed'], input_fps=matte_fps, frames=matte_frames,
                             foreground=foreground)
            if alpha is None:
                raise ValueError('Matte finish requires a precomputed alpha or matting model adapter and seed')
            render_info = probe_video(matte_input)
            for layer in (alpha, foreground):
                if layer is None:
                    continue
                info = probe_video(layer)
                if info['frames'] != matte_frames or abs(info['fps'] - matte_fps) > .001:
                    raise ValueError('Matting layers must match the requested timeline')
                if info['width'] * render_info['height'] != info['height'] * render_info['width']:
                    raise ValueError('Matting layers must match the generated canvas aspect ratio')
            if matte_at_delivery:
                alpha_timed = alpha
                if foreground is not None:
                    timed = foreground
            else:
                if foreground is not None:
                    timed = work / 'foreground30.mkv'
                    _retime(foreground, timed, method, fps, count, profile.get('gimm_command'))
                alpha_timed = work / 'alpha30.mkv'
                _retime(alpha, alpha_timed, method, fps, count, profile.get('gimm_command'))
            composited = work / 'composite.mkv'
            _compose(timed, alpha_timed, source, count, profile, prepared, composited)
            timed, crop_padding = composited, False
        return mux_output(timed, source, output, count, DELIVERY_FPS, crop_padding=crop_padding)
