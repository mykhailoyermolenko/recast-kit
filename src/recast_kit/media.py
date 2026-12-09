"""Bounded FFmpeg media helpers for the RecastKit SCAIL-2 pipeline.

This module deliberately has no image/model dependencies and never invokes a
shell: every ffmpeg/ffprobe call receives an argv list.  It implements the
media interface from ``docs/PLAN.md``:

``probe_video``
    Uses ffprobe's decoded-frame count (``-count_frames``) where possible and
    reports *display* width/height, i.e. the dimensions after a 90/270 degree
    display-matrix rotation.  Source start timestamps are reported separately
    so callers never have to assume a zero-based input.

``discover_sources``
    Inventories video files directly in ``root`` only.  There is deliberately
    no recursive walk: normalized/generated derivatives stored below the input
    root must never be re-ingested.  Duplicate content is grouped by SHA-256,
    the lexicographically first name becomes the representative, and aliases
    plus the final list are deterministically sorted.

``normalize_video``
    Produces an exact 16 fps (by default) CFR video of ``width`` x ``height``
    with aspect-preserving letterboxing.  The source is scaled to the largest
    integer content rectangle that fits and is centered; it is never cropped.
    The normalized frame count is either explicit ``frames`` or
    ``round_half_up(video_duration * fps)``.  If the source is shorter than the
    requested count, the final frame is cloned; if it is longer, it is trimmed.
    ``pad_to`` is applied after that (typically ``padded_frame_count(N)``),
    again by cloning the last frame.  Masks use nearest-neighbour scaling and
    a lossless, non-chroma-subsampled encoding (FFV1/yuv444p in Matroska/AVI,
    lossless x264/yuv444p elsewhere).

``mux_output``
    Keeps exactly the first ``frames`` generated frames (dropping the padded
    tail), removes the inverse letterbox crop using the same integer geometry
    helper as normalization, scales back to the source's display dimensions,
    and restores source audio.  Audio is stream-copied when the codec is legal
    in the destination container, otherwise transcoded to AAC 192k.  A source
    with no audio stays silent.  Input timestamps are rebased so the output
    starts at zero while preserving the source's video/audio relative timing.

Rounding notes (intentional, because one pixel or one frame is visible):
* Frame counts from duration use floor(x + 0.5) ("round half up"), not
  Python's ties-to-even ``round``.
* Letterbox content dimensions are rounded half-up from the limiting axis.
  ``mux_output`` calls the exact same ``_fit_size`` helper, so its inverse crop
  cannot be off by a pixel from the forward pad.
* A rotated stream swaps coded dimensions *before* geometry is computed.
* Muxing uses the source video stream's start time to place generated video on
  the source timeline, and ``-output_ts_offset`` removes the source container
  start time.  This keeps both streams aligned at output time zero even when
  the source timestamps begin at a large offset.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Sequence

__all__ = [
    "MediaError",
    "probe_video",
    "sha256_file",
    "discover_sources",
    "padded_frame_count",
    "target_size",
    "normalize_video",
    "mux_output",
]

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

# Root-level files only.  Case-insensitive suffix matching.
VIDEO_SUFFIXES = frozenset(
    {
        ".mp4",
        ".m4v",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".mts",
        ".m2ts",
        ".mpg",
        ".mpeg",
        ".ts",
    }
)

_CANVAS_9_16 = (512, 896)
_CANVAS_3_4 = (512, 704)
_MASK_FFV1_SUFFIXES = frozenset({".mkv", ".avi", ".nut"})
_MP4_SUFFIXES = frozenset({".mp4", ".m4v", ".mov"})
_HASH_CHUNK = 1024 * 1024


class MediaError(RuntimeError):
    """Raised when a media subprocess fails or an output violates the contract."""


def _run(args: Sequence[object], *, what: str) -> subprocess.CompletedProcess[str]:
    """Run an argv list without a shell and return the completed process."""
    argv = [str(arg) for arg in args]
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment specific
        raise MediaError(
            f"{what}: required executable {argv[0]!r} was not found on PATH"
        ) from exc
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        if len(stderr) > 4000:
            stderr = stderr[-4000:]
        raise MediaError(
            f"{what} failed with exit status {completed.returncode}: "
            f"{' '.join(argv)!r}\nffmpeg/ffprobe stderr:\n{stderr}"
        )
    return completed


def _ffprobe_json(path: Path) -> dict:
    result = _run(
        [
            FFPROBE,
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        what=f"probe {path}",
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:  # pragma: no cover - ffprobe bug
        raise MediaError(f"ffprobe returned invalid JSON for {path}") from exc


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _positive_float(value: object) -> float | None:
    number = _float_or_none(value)
    if number is None or number <= 0:
        return None
    return number


def _int_or_none(value: object) -> int | None:
    if value is None:
        return None
    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def _parse_rate(value: object) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text in {"N/A", "0/0"}:
        return 0.0
    try:
        rate = float(Fraction(text))
    except (ValueError, ZeroDivisionError, OverflowError):
        try:
            rate = float(text)
        except (ValueError, OverflowError):
            return 0.0
    if not math.isfinite(rate) or rate <= 0:
        return 0.0
    return rate


def _stream_rotation(stream: dict) -> float:
    """Return the display rotation in (-180, 180], from side data or tags."""
    raw: object | None = None
    for item in stream.get("side_data_list") or []:
        if isinstance(item, dict) and item.get("rotation") is not None:
            raw = item["rotation"]
            break
    if raw is None:
        tags = stream.get("tags") or {}
        raw = tags.get("rotate")
        if raw is None:
            raw = tags.get("rotation")
    number = _float_or_none(raw)
    if number is None:
        return 0.0
    angle = math.fmod(number, 360.0)
    if angle > 180.0:
        angle -= 360.0
    elif angle <= -180.0:
        angle += 360.0
    if abs(angle) < 1e-9:
        return 0.0
    return float(angle)


def _swaps_dimensions(rotation: float) -> bool:
    # 90 and -90 (270) swap width/height; 0 and 180 do not.  Round first so a
    # display matrix such as 89.9999999 is still treated as a quarter turn.
    return int(round(abs(rotation))) % 180 == 90


def probe_video(path: Path) -> dict:
    """Return width, height, duration, fps, frames, has_audio (+ diagnostics).

    ``width``/``height`` are display dimensions: a 90/270 degree display
    rotation swaps the coded dimensions.  ``frames`` prefers ffprobe's decoded
    frame count (``nb_read_frames`` from ``-count_frames``), then the container
    header count, then duration*fps rounded half-up.  ``duration`` is the video
    stream duration (falling back to the container duration), i.e. it is not
    inflated by a non-zero container start timestamp.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"video does not exist or is not a file: {source}")

    data = _ffprobe_json(source)
    streams = data.get("streams") or []
    video_streams = [
        stream
        for stream in streams
        if stream.get("codec_type") == "video"
        and not (stream.get("disposition") or {}).get("attached_pic")
    ]
    if not video_streams:
        raise ValueError(f"no usable video stream in {source}")

    video = video_streams[0]
    format_info = data.get("format") or {}

    coded_width = int(video.get("width") or 0)
    coded_height = int(video.get("height") or 0)
    if coded_width <= 0 or coded_height <= 0:
        raise ValueError(f"ffprobe did not report dimensions for {source}")
    rotation = _stream_rotation(video)
    if _swaps_dimensions(rotation):
        width, height = coded_height, coded_width
    else:
        width, height = coded_width, coded_height

    fps = _parse_rate(video.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_rate(video.get("r_frame_rate"))

    format_duration = _positive_float(format_info.get("duration"))
    duration = _positive_float(video.get("duration"))
    if duration is None:
        duration = format_duration

    frames = _int_or_none(video.get("nb_read_frames"))
    if frames is None:
        frames = _int_or_none(video.get("nb_frames"))
    if frames is None and duration is not None and fps > 0:
        frames = _round_half_up(duration * fps)
    if frames is None:
        frames = 0
    if duration is None and frames > 0 and fps > 0:
        duration = frames / fps

    stream_start = _float_or_none(video.get("start_time"))
    format_start = _float_or_none(format_info.get("start_time"))
    if stream_start is not None:
        start_time = stream_start
    elif format_start is not None:
        start_time = format_start
    else:
        start_time = 0.0

    audio_streams = [
        stream for stream in streams if stream.get("codec_type") == "audio"
    ]
    audio = audio_streams[0] if audio_streams else None
    audio_duration = _positive_float(audio.get("duration")) if audio else None
    audio_start = _float_or_none(audio.get("start_time")) if audio else None
    if audio is not None and audio_duration is None:
        audio_duration = _positive_float(format_info.get("duration"))

    result = {
        "width": int(width),
        "height": int(height),
        "duration": float(duration or 0.0),
        "fps": float(fps),
        "frames": int(frames),
        "has_audio": bool(audio_streams),
        # Useful, deterministic diagnostics for integration/reporting.
        "coded_width": int(coded_width),
        "coded_height": int(coded_height),
        "rotation": float(rotation),
        "start_time": float(start_time),
        "format_start_time": float(format_start if format_start is not None else 0.0),
        "format_duration": float(format_duration or 0.0),
        "codec_name": str(video.get("codec_name") or ""),
        "pix_fmt": str(video.get("pix_fmt") or ""),
        "audio_codec": str(audio.get("codec_name")) if audio and audio.get("codec_name") else None,
        "audio_start_time": float(audio_start) if audio_start is not None else None,
        "audio_duration": float(audio_duration) if audio_duration is not None else None,
    }
    return result


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file, read in chunks."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"file does not exist: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _name_sort_key(value: str) -> tuple[str, str]:
    return (value.casefold(), value)


def discover_sources(root: Path) -> list[dict]:
    """Inventory root-level videos, de-duplicated by SHA-256.

    Only regular files directly inside ``root`` with a known video suffix are
    considered.  Directories are never walked, so ``root/derived/...`` and
    similar generated outputs cannot enter the source inventory.  Duplicate
    byte-identical files become one entry: the lexicographically first file is
    the representative and the others are recorded as sorted aliases (file
    names).  The returned list and every alias list are sorted deterministically.
    """
    source_root = Path(root)
    if not source_root.is_dir():
        raise NotADirectoryError(f"source root is not a directory: {source_root}")

    candidates: list[Path] = []
    for child in source_root.iterdir():
        if (
            child.is_file()
            and not child.name.startswith(".")
            and child.suffix.casefold() in VIDEO_SUFFIXES
        ):
            candidates.append(child)
    candidates.sort(key=lambda item: _name_sort_key(item.name))

    groups: dict[str, list[Path]] = {}
    for candidate in candidates:
        digest = sha256_file(candidate)
        groups.setdefault(digest, []).append(candidate)

    sources: list[dict] = []
    for digest, paths in groups.items():
        ordered = sorted(paths, key=lambda item: _name_sort_key(item.name))
        representative = ordered[0]
        aliases = sorted(
            (item.name for item in ordered[1:]), key=_name_sort_key
        )
        try:
            probe = probe_video(representative)
        except Exception as exc:
            raise MediaError(f"could not probe source video {representative}") from exc
        sources.append(
            {
                "path": str(representative.resolve()),
                "name": representative.name,
                "sha256": digest,
                "probe": probe,
                "aliases": aliases,
            }
        )

    sources.sort(
        key=lambda item: (
            item["name"].casefold(),
            item["name"],
            item["path"],
        )
    )
    return sources


def padded_frame_count(n: int, segment_len: int = 81, overlap: int = 5) -> int:
    """Return the WAN segment padding count ``segment_len + step*ceil(...)``.

    For the SCAIL defaults this is exactly ``81 + 76*ceil(max(0, n-81)/76)``.
    ``n <= segment_len`` (including zero) therefore maps to 81.  The integer
    form below avoids floating-point ceil surprises at exact multiples of 76.
    """
    if segment_len <= 0:
        raise ValueError("segment_len must be positive")
    if overlap < 0 or overlap >= segment_len:
        raise ValueError("overlap must satisfy 0 <= overlap < segment_len")
    step = segment_len - overlap
    if n <= segment_len:
        return segment_len
    extra = n - segment_len
    blocks = (extra + step - 1) // step
    return segment_len + step * blocks


def target_size(width: int, height: int) -> tuple[int, int]:
    """Choose the closest supported portrait canvas, preserving the aspect.

    The two model buckets are 512x896 and 512x704.  Selection uses the exact
    midpoint between their aspect ratios (9/16 and 3/4 is 21/32); the nearest
    bucket minimises padding.  For example 9:16 and 3:4 sources map to the
    expected 512x896 and 512x704 canvases, while landscape/square inputs also
    choose 512x704 and rely on letterboxing rather than cropping.  Ties choose
    512x704.  All comparisons are integer cross-products, never floats.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    # width/height <= 21/32  <=>  width*32 <= height*21
    if width * 32 <= height * 21:
        return _CANVAS_9_16
    return _CANVAS_3_4


def _round_half_up(value: float) -> int:
    """Round a non-negative value to nearest, ties upward (not ties-to-even)."""
    if value <= 0:
        return 0
    return int(math.floor(value + 0.5))


def _round_ratio(numerator: int, denominator: int) -> int:
    """Round a positive integer ratio to nearest, ties upward."""
    return (numerator + denominator // 2) // denominator


def _fit_size(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    """Largest integer content rectangle fitting the target, preserving aspect.

    The non-limiting axis is rounded half-up.  This helper is shared by
    normalization and muxing so forward padding and inverse cropping agree
    exactly.  The limiting axis is always the full target axis.
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target dimensions must be positive")

    if source_width * target_height >= source_height * target_width:
        # Source is wider than (or equal to) the target: width-limited.
        content_width = target_width
        content_height = _round_ratio(source_height * target_width, source_width)
    else:
        # Source is narrower: height-limited.
        content_height = target_height
        content_width = _round_ratio(source_width * target_height, source_height)
    content_width = max(1, min(target_width, content_width))
    content_height = max(1, min(target_height, content_height))
    return content_width, content_height


def _letterbox_filter(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    *,
    mask: bool,
) -> str:
    content_width, content_height = _fit_size(
        source_width, source_height, target_width, target_height
    )
    x = (target_width - content_width) // 2
    y = (target_height - content_height) // 2
    flags = "neighbor" if mask else "lanczos"
    return (
        f"scale={content_width}:{content_height}:flags={flags},"
        f"pad={target_width}:{target_height}:{x}:{y}:color=black,setsar=1"
    )


def _ensure_parent(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)


def _ensure_distinct(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError(
            f"refusing to overwrite an original input: source={source} "
            f"destination={destination}"
        )


def _validate_positive_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def normalize_video(
    source: Path,
    destination: Path,
    width: int,
    height: int,
    fps: int = 16,
    frames: int | None = None,
    pad_to: int | None = None,
    mask: bool = False,
) -> dict:
    """Normalize a source or mask to exact CFR geometry and frame count.

    ``frames`` is the number of timeline frames at ``fps``.  If omitted it is
    derived from ffprobe's video duration as ``round_half_up(duration*fps)``
    (falling back to decoded frames scaled by fps for odd containers).  The
    normalization first trims/clones to ``frames`` and then pads to ``pad_to``
    (typically ``padded_frame_count(frames)``) by cloning the final frame.
    Padding therefore never invents content and the last padded frame equals
    the final normalized source frame.

    The destination is validated after encoding: dimensions, frame count, fps,
    and duration must all match the requested contract.  Audio is intentionally
    dropped here; ``mux_output`` restores it from the original source.
    """
    src = Path(source)
    dst = Path(destination)
    if not src.is_file():
        raise FileNotFoundError(f"source video does not exist: {src}")
    _ensure_distinct(src, dst)
    _validate_positive_int("width", width)
    _validate_positive_int("height", height)
    _validate_positive_int("fps", fps)
    if frames is not None:
        _validate_positive_int("frames", frames)
    if pad_to is not None:
        _validate_positive_int("pad_to", pad_to)

    probe = probe_video(src)
    if frames is None:
        base_frames = 0
        if probe["duration"] > 0:
            base_frames = _round_half_up(probe["duration"] * fps)
        elif probe["frames"] > 0 and probe["fps"] > 0:
            base_frames = _round_half_up(probe["frames"] * fps / probe["fps"])
        base_frames = max(1, base_frames)
    else:
        base_frames = frames

    target_frames = pad_to if pad_to is not None else base_frames
    if target_frames < base_frames:
        raise ValueError(
            f"pad_to ({target_frames}) cannot be smaller than the normalized "
            f"frame count ({base_frames})"
        )

    geometry = _letterbox_filter(
        probe["width"], probe["height"], width, height, mask=mask
    )
    # tpad's stop_duration is deliberately a little longer than the requested
    # output; trim=end_frame enforces the exact count.  This makes the clone
    # path work for very short sources as well as VFR sources.
    pad_seconds = target_frames / fps + 1.0
    video_filter = (
        f"{geometry},"
        f"fps={fps}:round=near:start_time=0,"
        f"tpad=stop_mode=clone:stop_duration={pad_seconds:.6f},"
        f"trim=start_frame=0:end_frame={target_frames},"
        "setpts=PTS-STARTPTS"
    )
    # Keep the letterbox at 4:4:4 through the filter graph.  Converting a
    # canvas with an odd content height directly to yuv420p causes ffmpeg's
    # swscale path to drop the final luma row of the content rectangle (one
    # pixel of visible source, and a mismatch with the 4:4:4 mask).  The final
    # ``-pix_fmt`` on the encoder below still writes source video as yuv420p.
    # Masks additionally require 4:4:4 semantics at rest: FFV1 is truly
    # lossless; x264 with crf 0 also enables lossless coding.
    video_filter += ",format=yuv444p"

    args: list[object] = [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        video_filter,
        "-an",
    ]
    if mask:
        if dst.suffix.casefold() in _MASK_FFV1_SUFFIXES:
            args += [
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-g",
                "1",
                "-pix_fmt",
                "yuv444p",
            ]
        else:
            args += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv444p",
            ]
    else:
        args += [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    args += ["-frames:v", str(target_frames), "-fps_mode", "cfr"]
    if dst.suffix.casefold() in _MP4_SUFFIXES:
        args += ["-movflags", "+faststart"]
    args.append(str(dst))

    _ensure_parent(dst)
    _run(args, what=f"normalize {src} -> {dst}")

    result = probe_video(dst)
    if result["width"] != width or result["height"] != height:
        raise MediaError(
            f"normalize produced {result['width']}x{result['height']}, "
            f"expected {width}x{height}: {dst}"
        )
    if result["frames"] != target_frames:
        raise MediaError(
            f"normalize produced {result['frames']} frames, expected "
            f"{target_frames}: {dst}"
        )
    if abs(result["fps"] - fps) > 0.01:
        raise MediaError(
            f"normalize produced {result['fps']:.6f} fps, expected {fps}: {dst}"
        )
    expected_duration = target_frames / fps
    if result["duration"] and abs(result["duration"] - expected_duration) > (
        1.0 / fps + 1e-3
    ):
        raise MediaError(
            f"normalize duration {result['duration']:.6f}s differs from "
            f"{expected_duration:.6f}s by more than one frame: {dst}"
        )
    if result["has_audio"]:
        raise MediaError(f"normalize must not retain audio: {dst}")
    return result


def _audio_copy_compatible(suffix: str, codec: str | None) -> bool:
    """Whether source audio can be stream-copied into the destination."""
    if not codec:
        return False
    container = suffix.casefold()
    if container in {".mkv", ".mka", ".nut"}:
        # Matroska/NUT accept essentially all audio codecs ffmpeg understands.
        return True
    if container in {".mp4", ".m4v"}:
        return codec in {"aac", "mp3", "ac3", "eac3", "alac"}
    if container == ".mov":
        return codec in {
            "aac",
            "mp3",
            "ac3",
            "eac3",
            "alac",
            "pcm_s16le",
            "pcm_s24le",
            "pcm_s32le",
            "pcm_f32le",
        }
    if container == ".webm":
        return codec in {"opus", "vorbis"}
    if container == ".avi":
        return codec in {"mp3", "mp2", "ac3", "pcm_s16le", "pcm_s24le"}
    if container == ".ts":
        return codec in {"aac", "mp3", "ac3", "eac3"}
    return False


def mux_output(
    generated: Path,
    source: Path,
    destination: Path,
    frames: int,
    fps: int = 16,
    crop_padding: bool = True,
) -> dict:
    """Trim generated padding, invert letterboxing, and restore source audio.

    ``frames`` is the source-timeline frame count (not the padded count).  The
    first ``frames`` generated frames are kept.  When ``crop_padding`` is true
    the generated canvas is cropped to the same content rectangle used by
    ``normalize_video`` and then scaled back to the source's display dimensions;
    when false the whole canvas is scaled.  The result is H.264 CRF 18/yuv420p
    (yuv444p only for genuinely odd source dimensions, where H.264/yuv420p
    cannot preserve the exact size).

    Audio policy: copy AAC (and other container-compatible codecs) when
    possible, otherwise AAC 192k.  A source with no audio produces a silent
    file.  Video is rebased onto the source video's start time and the output
    container offset is removed, so the result starts at zero while retaining
    the source's relative audio/video timing.  The padded tail is dropped by
    ``trim=end_frame`` plus the final ``-frames:v`` guard.
    """
    gen = Path(generated)
    src = Path(source)
    dst = Path(destination)
    if not gen.is_file():
        raise FileNotFoundError(f"generated video does not exist: {gen}")
    if not src.is_file():
        raise FileNotFoundError(f"source video does not exist: {src}")
    _ensure_distinct(gen, dst)
    _ensure_distinct(src, dst)
    _validate_positive_int("frames", frames)
    _validate_positive_int("fps", fps)

    generated_probe = probe_video(gen)
    source_probe = probe_video(src)
    if generated_probe["frames"] < frames:
        raise MediaError(
            f"generated video has only {generated_probe['frames']} frames; "
            f"cannot keep {frames} source frames: {gen}"
        )

    source_width = source_probe["width"]
    source_height = source_probe["height"]
    generated_width = generated_probe["width"]
    generated_height = generated_probe["height"]

    pieces = [
        f"trim=start_frame=0:end_frame={frames}",
        "setpts=PTS-STARTPTS",
        f"fps={fps}:round=near:start_time=0",
    ]
    if crop_padding:
        content_width, content_height = _fit_size(
            source_width,
            source_height,
            generated_width,
            generated_height,
        )
        crop_x = (generated_width - content_width) // 2
        crop_y = (generated_height - content_height) // 2
        pieces.append(
            f"crop={content_width}:{content_height}:{crop_x}:{crop_y}"
        )
    pieces.extend(
        [
            f"scale={source_width}:{source_height}:flags=lanczos",
            "setsar=1",
            # Place generated frame 0 at the source video's first PTS.  Combined
            # with -output_ts_offset below, the output starts at t=0 without
            # losing the source's audio lead/lag relative to video.
            f"setpts=PTS{source_probe['start_time']:+.9f}/TB",
        ]
    )
    video_filter = ",".join(pieces)

    args: list[object] = [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(gen),
        "-i",
        str(src),
        "-filter_complex",
        f"[0:v]{video_filter}[v]",
        "-map",
        "[v]",
    ]

    has_audio = source_probe["has_audio"]
    if has_audio:
        source_audio_codec = source_probe["audio_codec"]
        audio_copy = _audio_copy_compatible(dst.suffix, source_audio_codec)
        args += ["-map", "1:a:0"]
        if audio_copy:
            args += ["-c:a", "copy"]
        else:
            args += ["-c:a", "aac", "-b:a", "192k"]
    else:
        args += ["-an"]

    # H.264/yuv420p cannot represent odd dimensions.  Preserve the exact source
    # size instead of silently cropping one row/column.
    pixel_format = (
        "yuv420p"
        if source_width % 2 == 0 and source_height % 2 == 0
        else "yuv444p"
    )
    args += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        pixel_format,
    ]
    args += ["-frames:v", str(frames), "-fps_mode", "cfr"]

    format_start = source_probe["format_start_time"]
    if abs(format_start) > 1e-9:
        args += ["-output_ts_offset", f"{-format_start:.9f}"]
    if dst.suffix.casefold() in _MP4_SUFFIXES:
        args += ["-movflags", "+faststart"]
    args.append(str(dst))

    _ensure_parent(dst)
    _run(args, what=f"mux {gen} + audio from {src} -> {dst}")

    result = probe_video(dst)
    if result["width"] != source_width or result["height"] != source_height:
        raise MediaError(
            f"mux restored {result['width']}x{result['height']}, expected "
            f"{source_width}x{source_height}: {dst}"
        )
    if result["frames"] != frames:
        raise MediaError(
            f"mux produced {result['frames']} frames, expected {frames}: {dst}"
        )
    if abs(result["fps"] - fps) > 0.01:
        raise MediaError(
            f"mux produced {result['fps']:.6f} fps, expected {fps}: {dst}"
        )
    if result["has_audio"] != has_audio:
        raise MediaError(
            f"mux audio presence changed (source={has_audio}, "
            f"output={result['has_audio']}): {dst}"
        )
    if has_audio:
        expected_codec = (
            source_probe["audio_codec"]
            if _audio_copy_compatible(dst.suffix, source_probe["audio_codec"])
            else "aac"
        )
        if result["audio_codec"] != expected_codec:
            raise MediaError(
                f"mux audio codec {result['audio_codec']!r}, expected "
                f"{expected_codec!r}: {dst}"
            )
    expected_duration = frames / fps
    if result["duration"] and abs(result["duration"] - expected_duration) > (
        1.0 / fps + 1e-3
    ):
        raise MediaError(
            f"mux duration {result['duration']:.6f}s differs from "
            f"{expected_duration:.6f}s by more than one frame: {dst}"
        )
    if abs(result["format_start_time"]) > 1.0 / fps + 1e-3:
        raise MediaError(
            f"mux output start PTS {result['format_start_time']:.6f}s is not "
            f"aligned to zero: {dst}"
        )
    return result
