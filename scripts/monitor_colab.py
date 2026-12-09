#!/usr/bin/env python3
"""Read-only monitor and atomic backup for a RecastKit SCAIL-2 Colab batch.

The monitor never starts, stops, restarts, or deletes anything on the Colab
runtime.  It uses exactly two official Colab CLI operations:

``colab --auth adc ssh -s SESSION -- python3 -c SCRIPT``
    Read state JSON files and the batch report into one JSON snapshot.

``colab --auth adc download -s SESSION REMOTE LOCAL_TEMP``
    Download only a declared ``raw.mp4`` checkpoint or a complete manifest
    output.  Every download is hashed before an atomic replace.

Only standard-library Python plus the external ``ffprobe`` executable is used.
No model weights, references, or preparation artifacts are downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path, PurePosixPath

DEFAULT_SESSION = "recast-scail2"
DEFAULT_REMOTE_CHECKPOINT = "/content/recast-checkpoints"
DEFAULT_REMOTE_OUTPUT = "/content/recast-output"
DEFAULT_LOCAL_OUTPUT = Path("output/scail2")
DEFAULT_LOCAL_CHECKPOINT = DEFAULT_LOCAL_OUTPUT / "checkpoints"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "manifest.json"
DEFAULT_POLL_SECONDS = 120.0
DEFAULT_COMMAND_TIMEOUT = 1800.0
FFPROBE_TIMEOUT = 120.0
DEFAULT_FPS = 16.0
EXPECTED_FPS = DEFAULT_FPS  # kept for callers that import the older name
FPS_TOLERANCE = 0.001
DURATION_TOLERANCE = 1.0 / 16.0 + 0.025
MAX_STATE_BYTES = 4 * 1024 * 1024
MAX_REPORT_BYTES = 16 * 1024 * 1024
_HASH_CHUNK = 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9]{1,128}$")
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class MonitorError(RuntimeError):
    """Base class for safe, user-actionable monitor failures."""


class SnapshotError(MonitorError):
    """The read-only remote JSON snapshot could not be obtained or parsed."""


class HashMismatch(MonitorError):
    """A downloaded or pre-existing file does not match its declared SHA256."""


class MediaMismatch(MonitorError):
    """An output violates the 16 fps/frame/duration/geometry/audio contract."""


@dataclass(frozen=True)
class JobExpectation:
    id: str
    source: str
    names: tuple[str, ...]
    original: dict


@dataclass(frozen=True)
class ManifestExpectations:
    jobs: tuple[JobExpectation, ...]
    expected_names: tuple[str, ...]
    source_root_at_preparation: Path


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA256 of a regular file, bounded memory."""
    path = Path(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(_HASH_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise MonitorError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _short(value: object, limit: int = 1600) -> str:
    text = str(value).strip()
    return text if len(text) <= limit else text[-limit:]


def _is_safe_output_name(name: object) -> bool:
    """Reject traversal, option injection, control bytes, and non-MP4 names."""
    if not isinstance(name, str) or not name or len(name) > 255:
        return False
    try:
        encoded = name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if len(encoded) > 255:
        return False
    if name in {".", ".."} or name.startswith("-"):
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        return False
    if Path(name).name != name:
        return False
    return name.lower().endswith(".mp4")


def _remote_root(value: str, label: str) -> str:
    path = PurePosixPath(str(value))
    if not path.is_absolute() or ".." in path.parts:
        raise MonitorError(f"{label} must be an absolute remote POSIX path")
    if any(ord(char) < 32 or ord(char) == 127 for char in str(path)):
        raise MonitorError(f"{label} contains control characters")
    return str(path)


def _remote_join(root: str, *parts: str) -> str:
    for part in parts:
        if not isinstance(part, str) or not part or "/" in part or "\\" in part:
            raise MonitorError(f"unsafe remote path component: {part!r}")
        if part in {".", ".."} or part.startswith("-"):
            raise MonitorError(f"unsafe remote path component: {part!r}")
    path = PurePosixPath(root).joinpath(*parts)
    root_path = PurePosixPath(root)
    if path != root_path and root_path not in path.parents:
        raise MonitorError(f"remote path escapes root: {path}")
    return str(path)


def _safe_join(root: Path, *parts: str) -> Path:
    root = Path(root).resolve()
    candidate = root.joinpath(*parts).resolve(strict=False)
    if candidate != root and root not in candidate.parents:
        raise MonitorError(f"local path escapes root: {candidate}")
    return root.joinpath(*parts)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes through a same-directory temporary file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".monitor-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _save_if_changed(path: Path, data: bytes) -> bool:
    """Atomically save data only when the existing bytes differ."""
    path = Path(path)
    if path.is_file() and sha256_file(path) == _sha256_bytes(data):
        return False
    _atomic_write_bytes(path, data)
    return True


def _atomic_write_json(path: Path, data: object) -> None:
    payload = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(Path(path), payload)


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _positive_float(value: object) -> float | None:
    number = _finite_float(value)
    if number is None or number <= 0:
        return None
    return number


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _resolve_local_path(path: Path, label: str) -> Path:
    try:
        return Path(path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise MonitorError(f"cannot resolve {label} {path}: {exc}") from exc


def _overlaps(path: Path, other: Path) -> bool:
    """True when either resolved path is equal to or contains the other."""
    return path == other or path.is_relative_to(other) or other.is_relative_to(path)


def _rate(value: object) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text in {"N/A", "0/0"}:
        return 0.0
    try:
        number = float(Fraction(text))
    except (ValueError, ZeroDivisionError, OverflowError):
        try:
            number = float(text)
        except (ValueError, OverflowError):
            return 0.0
    if not math.isfinite(number) or number <= 0:
        return 0.0
    return number


def _rotation(stream: dict) -> float:
    raw: object | None = None
    for item in stream.get("side_data_list") or []:
        if isinstance(item, dict) and item.get("rotation") is not None:
            raw = item["rotation"]
            break
    if raw is None:
        tags = stream.get("tags") or {}
        raw = tags.get("rotate", tags.get("rotation"))
    try:
        angle = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(angle):
        return 0.0
    angle = math.fmod(angle, 360.0)
    if angle > 180.0:
        angle -= 360.0
    elif angle <= -180.0:
        angle += 360.0
    return angle


def probe_video(path: Path) -> dict:
    """Probe a delivered video with ffprobe; no model or cloud access."""
    path = Path(path)
    argv = [
        "ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ]
    try:
        completed = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", check=False, timeout=FFPROBE_TIMEOUT,
        )
    except FileNotFoundError as exc:
        raise MediaMismatch("ffprobe is not installed or not on PATH") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaMismatch(f"ffprobe failed for {path.name}: {_short(exc)}") from exc
    if completed.returncode != 0:
        raise MediaMismatch(
            f"ffprobe failed for {path.name} (exit {completed.returncode}): "
            f"{_short(completed.stderr, 800)}"
        )
    try:
        data = json.loads(completed.stdout or "")
    except json.JSONDecodeError as exc:
        raise MediaMismatch(f"ffprobe returned invalid JSON for {path.name}") from exc
    streams = data.get("streams") or []
    if not isinstance(streams, list):
        raise MediaMismatch(f"ffprobe returned no stream list for {path.name}")
    videos = [
        stream for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
        and not (stream.get("disposition") or {}).get("attached_pic")
    ]
    if not videos:
        raise MediaMismatch(f"no video stream in {path.name}")
    video = videos[0]
    audio_streams = [
        stream for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "audio"
    ]
    audio_present = bool(audio_streams)
    audio = audio_streams[0] if audio_streams else None
    format_info = data.get("format") or {}
    audio_start_time = None
    audio_duration = None
    if audio is not None:
        audio_start_time = _finite_float(audio.get("start_time"))
        if audio_start_time is None:
            audio_start_time = _finite_float(format_info.get("start_time"))
        audio_duration = _positive_float(audio.get("duration"))
        if audio_duration is None:
            audio_duration = _positive_float(format_info.get("duration"))
    coded_width = _positive_int(video.get("width"))
    coded_height = _positive_int(video.get("height"))
    if coded_width is None or coded_height is None:
        raise MediaMismatch(f"ffprobe reported invalid dimensions for {path.name}")
    if abs(_rotation(video)) in {90.0, 270.0}:
        width, height = coded_height, coded_width
    else:
        width, height = coded_width, coded_height
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
    frames = None
    for key in ("nb_read_frames", "nb_frames"):
        try:
            frames = int(video.get(key))
            break
        except (TypeError, ValueError):
            continue
    duration = _positive_float(video.get("duration"))
    if duration is None:
        duration = _positive_float(format_info.get("duration"))
    if duration is None and frames and fps > 0:
        duration = frames / fps
    return {
        "width": width,
        "height": height,
        "duration": float(duration or 0.0),
        "fps": float(fps),
        "frames": int(frames or 0),
        "has_audio": audio_present,
        "audio_start_time": audio_start_time,
        "audio_duration": audio_duration,
    }


def load_manifest(path: Path) -> ManifestExpectations:
    """Load and strictly validate the local job manifest/output namespace."""
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MonitorError(f"cannot read manifest {path}: {exc}") from exc
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MonitorError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise MonitorError("manifest must be a JSON object")
    source_root_raw = manifest.get("source_root_at_preparation")
    if not isinstance(source_root_raw, str) or not source_root_raw.strip():
        raise MonitorError(
            "manifest.source_root_at_preparation must be a nonempty path string")
    source_root_candidate = Path(source_root_raw).expanduser()
    if not source_root_candidate.is_absolute():
        raise MonitorError(
            "manifest.source_root_at_preparation must be an absolute path")
    source_root = _resolve_local_path(source_root_candidate, "manifest source root")
    jobs_data = manifest.get("jobs")
    if not isinstance(jobs_data, list) or not jobs_data:
        raise MonitorError("manifest.jobs must be a nonempty list")
    jobs: list[JobExpectation] = []
    names: list[str] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for index, item in enumerate(jobs_data):
        if not isinstance(item, dict):
            raise MonitorError(f"manifest job {index} must be an object")
        job_id = item.get("id")
        if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
            raise MonitorError(f"manifest job {index} has an unsafe id")
        if job_id in seen_ids:
            raise MonitorError(f"duplicate manifest job id: {job_id}")
        seen_ids.add(job_id)
        source = item.get("source")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise MonitorError(f"manifest job {job_id} aliases must be strings")
        job_names = [source, *aliases]
        for name in job_names:
            if not _is_safe_output_name(name):
                raise MonitorError(f"manifest job {job_id} has unsafe output name: {name!r}")
            if name in seen_names:
                raise MonitorError(f"duplicate or conflicting manifest output name: {name}")
            seen_names.add(name)
            names.append(name)
        original = item.get("original")
        if not isinstance(original, dict):
            raise MonitorError(f"manifest job {job_id} lacks original metadata")
        width = _positive_int(original.get("width"))
        height = _positive_int(original.get("height"))
        duration = _positive_float(original.get("duration"))
        has_audio = original.get("has_audio")
        if width is None or height is None or duration is None:
            raise MonitorError(f"manifest job {job_id} has invalid original geometry/duration")
        if not isinstance(has_audio, bool):
            raise MonitorError(f"manifest job {job_id} has invalid original has_audio")
        audio_start_time = None
        if original.get("audio_start_time") is not None:
            audio_start_time = _finite_float(original["audio_start_time"])
            if audio_start_time is None:
                raise MonitorError(
                    f"manifest job {job_id} has invalid original audio_start_time")
        audio_duration = None
        if original.get("audio_duration") is not None:
            audio_duration = _positive_float(original["audio_duration"])
            if audio_duration is None:
                raise MonitorError(
                    f"manifest job {job_id} has invalid original audio_duration")
        jobs.append(JobExpectation(
            id=job_id, source=source, names=tuple(job_names),
            original={"width": width, "height": height,
                      "duration": duration, "has_audio": has_audio,
                      "audio_start_time": audio_start_time,
                      "audio_duration": audio_duration},
        ))
    expected_names = tuple(names)
    if "source_files" in manifest and manifest["source_files"] != len(expected_names):
        raise MonitorError(
            f"manifest source_files={manifest['source_files']} but outputs={len(expected_names)}")
    if "unique_videos" in manifest and manifest["unique_videos"] != len(jobs):
        raise MonitorError(
            f"manifest unique_videos={manifest['unique_videos']} but jobs={len(jobs)}")
    return ManifestExpectations(
        jobs=tuple(jobs), expected_names=expected_names,
        source_root_at_preparation=source_root,
    )


def _snapshot_script(job_ids: tuple[str, ...], checkpoint: str, output: str) -> str:
    """Build the read-only remote Python snapshot program as one argv value."""
    return (
        "import json, os\n"
        f"ids = {json.dumps(list(job_ids))}\n"
        f"checkpoint = {json.dumps(checkpoint)}\n"
        f"output = {json.dumps(output)}\n"
        f"max_state = {MAX_STATE_BYTES}\n"
        f"max_report = {MAX_REPORT_BYTES}\n"
        "def read(path, cap):\n"
        "    try:\n"
        "        with open(path, 'rb') as handle:\n"
        "            data = handle.read(cap + 1)\n"
        "        if len(data) > cap:\n"
        "            return {'error': 'JSON file exceeds monitor size limit'}\n"
        "        return {'text': data.decode('utf-8')}\n"
        "    except FileNotFoundError:\n"
        "        return {'missing': True}\n"
        "    except Exception as exc:\n"
        "        return {'error': type(exc).__name__ + ': ' + str(exc)}\n"
        "result = {'schema': 1, 'states': {},\n"
        "          'report': read(os.path.join(output, 'batch-report.json'), max_report)}\n"
        "for job_id in ids:\n"
        "    result['states'][job_id] = read(os.path.join(checkpoint, 'state', job_id + '.json'), max_state)\n"
        "print(json.dumps(result, ensure_ascii=False))\n"
    )


def _run_cli(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", check=False, timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise MonitorError(f"Colab CLI executable not found: {argv[0]!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MonitorError(f"Colab CLI timed out after {timeout:g}s: {argv[0]!r}") from exc
    except OSError as exc:
        raise MonitorError(f"cannot execute Colab CLI: {exc}") from exc


def _json_stdout(text: str) -> object:
    stripped = text.strip()
    if not stripped:
        raise SnapshotError("remote snapshot returned empty stdout")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        for line in reversed(stripped.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    raise SnapshotError(f"remote snapshot is not JSON: {_short(stripped, 600)}")


def _entry_text(entry: object, cap: int, label: str) -> str | None:
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise MonitorError(f"{label} entry must be an object")
    if entry.get("error") is not None:
        raise MonitorError(f"{label}: {_short(entry['error'], 800)}")
    if entry.get("missing") is True:
        return None
    text = entry.get("text")
    if not isinstance(text, str):
        raise MonitorError(f"{label}: missing text payload")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise MonitorError(f"{label}: invalid UTF-8 text") from exc
    if len(encoded) > cap:
        raise MonitorError(f"{label}: payload exceeds {cap} bytes")
    return text


def _parse_json_object(text: str, label: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MonitorError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise MonitorError(f"{label} must be a JSON object")
    return value


def _error(kind: str, job_id: str | None, message: object) -> dict:
    return {"kind": kind, "job_id": job_id, "message": _short(message)}


class Monitor:
    """One polling unit: snapshot, atomic state backup, raw/output delivery."""

    def __init__(
        self,
        *,
        session: str = DEFAULT_SESSION,
        remote_checkpoint: str = DEFAULT_REMOTE_CHECKPOINT,
        remote_output: str = DEFAULT_REMOTE_OUTPUT,
        local_output: Path = DEFAULT_LOCAL_OUTPUT,
        local_checkpoint: Path | None = None,
        manifest_path: Path = DEFAULT_MANIFEST,
        report_path: Path | None = None,
        runner=None,
        prober=None,
        command_timeout: float = DEFAULT_COMMAND_TIMEOUT,
        colab_command: str = "colab",
        fps: float = DEFAULT_FPS,
    ) -> None:
        if not isinstance(session, str) or not _SESSION_RE.fullmatch(session):
            raise MonitorError(f"unsafe Colab session name: {session!r}")
        self.session = session
        self.remote_checkpoint = _remote_root(remote_checkpoint, "remote checkpoint")
        self.remote_output = _remote_root(remote_output, "remote output")
        self.local_output = _resolve_local_path(local_output, "local output")
        if local_checkpoint is None:
            self.local_checkpoint = self.local_output / "checkpoints"
        else:
            self.local_checkpoint = _resolve_local_path(
                local_checkpoint, "local checkpoint")
        self.manifest_path = Path(manifest_path)
        if report_path is None:
            self.report_path = self.local_output / "monitor-report.json"
        else:
            self.report_path = _resolve_local_path(report_path, "monitor report")
        self.runner = runner or _run_cli
        self.prober = prober or probe_video
        self.command_timeout = float(command_timeout)
        if self.command_timeout <= 0:
            raise MonitorError("command timeout must be positive")
        if not isinstance(colab_command, str) or not colab_command:
            raise MonitorError("Colab CLI command must be nonempty")
        self.colab_command = colab_command
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise MonitorError("expected fps must be a positive finite number")
        self.expectations = load_manifest(self.manifest_path)
        self._job_by_id = {job.id: job for job in self.expectations.jobs}
        source_root = self.expectations.source_root_at_preparation
        local_paths = (
            ("local output", self.local_output),
            ("local checkpoint", self.local_checkpoint),
            ("monitor report", self.report_path),
        )
        for label, local_path in local_paths:
            if _overlaps(local_path, source_root):
                raise MonitorError(
                    f"{label} {local_path} overlaps source tree {source_root}")

    def _ssh_snapshot(self) -> dict:
        script = _snapshot_script(
            tuple(job.id for job in self.expectations.jobs),
            self.remote_checkpoint, self.remote_output,
        )
        argv = [
            self.colab_command, "--auth", "adc", "ssh", "-s", self.session,
            "--", "python3", "-c", script,
        ]
        try:
            completed = self.runner(argv, timeout=self.command_timeout)
        except MonitorError as exc:
            raise SnapshotError(str(exc)) from exc
        if completed.returncode != 0:
            raise SnapshotError(
                f"Colab SSH snapshot failed (exit {completed.returncode}): "
                f"{_short(completed.stderr, 1200)}"
            )
        payload = _json_stdout(completed.stdout or "")
        if not isinstance(payload, dict) or payload.get("schema") != 1:
            raise SnapshotError("remote snapshot has an unsupported schema")
        if not isinstance(payload.get("states"), dict):
            raise SnapshotError("remote snapshot lacks a states object")
        if not isinstance(payload.get("report", {"missing": True}), dict):
            raise SnapshotError("remote snapshot report must be an object")
        return payload

    def _download(self, remote: str, local: Path, expected_sha: str,
                  *, label: str, validator=None) -> str:
        """Verify locally or download to a temp, verify, then atomically replace."""
        if not _valid_sha(expected_sha):
            raise HashMismatch(f"{label}: invalid expected SHA256")
        local = Path(local)
        if local.is_file():
            current = sha256_file(local)
            if current == expected_sha:
                if validator is not None:
                    validator(local)
                return "verified"
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(
                prefix=".monitor-", suffix=".part", dir=local.parent)
            os.close(fd)
            os.unlink(temporary)
            argv = [
                self.colab_command, "--auth", "adc", "download", "-s",
                self.session, remote, temporary,
            ]
            completed = self.runner(argv, timeout=self.command_timeout)
            if completed.returncode != 0:
                raise MonitorError(
                    f"{label}: download failed (exit {completed.returncode}): "
                    f"{_short(completed.stderr, 1000)}"
                )
            temp_path = Path(temporary)
            if not temp_path.is_file():
                raise MonitorError(f"{label}: download produced no file")
            actual = sha256_file(temp_path)
            if actual != expected_sha:
                raise HashMismatch(
                    f"{label}: SHA256 mismatch (got {actual}, expected {expected_sha})")
            if validator is not None:
                validator(temp_path)
            os.replace(temp_path, local)
            return "downloaded"
        finally:
            if temporary is not None:
                temp_path = Path(temporary)
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass

    def _validate_media(self, path: Path, frames: int, original: dict,
                        *, label: str) -> dict:
        info = self.prober(path)
        if not isinstance(info, dict):
            raise MediaMismatch(f"{label}: prober returned no metadata")
        try:
            fps = float(info["fps"])
            duration = float(info["duration"])
            actual_frames = int(info["frames"])
            width = int(info["width"])
            height = int(info["height"])
            has_audio = bool(info["has_audio"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise MediaMismatch(f"{label}: incomplete probe metadata") from exc
        if not math.isfinite(fps) or abs(fps - self.fps) > FPS_TOLERANCE:
            raise MediaMismatch(f"{label}: fps {fps:g} is not {self.fps:g}")
        if actual_frames != frames:
            raise MediaMismatch(f"{label}: {actual_frames} frames, expected {frames}")
        if (width, height) != (original["width"], original["height"]):
            raise MediaMismatch(
                f"{label}: dimensions {width}x{height}, expected "
                f"{original['width']}x{original['height']}")
        if not math.isfinite(duration) or abs(duration - original["duration"]) > DURATION_TOLERANCE + 1e-9:
            raise MediaMismatch(
                f"{label}: duration {duration:g}s is outside original "
                f"{original['duration']:g}s +/- {DURATION_TOLERANCE:g}s")
        if has_audio != original["has_audio"]:
            raise MediaMismatch(
                f"{label}: audio presence {has_audio} != original {original['has_audio']}")
        if has_audio:
            expected_start = original.get("audio_start_time")
            if expected_start is not None:
                actual_start = _finite_float(info.get("audio_start_time"))
                if actual_start is None:
                    raise MediaMismatch(f"{label}: audio start time is unavailable")
                if abs(actual_start - expected_start) > DURATION_TOLERANCE + 1e-9:
                    raise MediaMismatch(
                        f"{label}: audio start {actual_start:g}s is outside original "
                        f"{expected_start:g}s +/- {DURATION_TOLERANCE:g}s")
            source_audio_duration = original.get("audio_duration")
            if source_audio_duration is not None:
                source_start = max(
                    0.0, expected_start if expected_start is not None else 0.0)
                expected_end = min(
                    source_start + source_audio_duration, frames / self.fps)
                expected_audio_duration = max(0.0, expected_end - source_start)
                actual_audio_duration = _finite_float(info.get("audio_duration"))
                if actual_audio_duration is None or actual_audio_duration < 0:
                    raise MediaMismatch(f"{label}: audio duration is unavailable")
                if abs(actual_audio_duration - expected_audio_duration) > DURATION_TOLERANCE + 1e-9:
                    raise MediaMismatch(
                        f"{label}: audio duration {actual_audio_duration:g}s is outside "
                        f"expected clipped window {expected_audio_duration:g}s +/- "
                        f"{DURATION_TOLERANCE:g}s")
        return info

    def _backup_raw(self, job: JobExpectation, state: dict,
                    raw_errors: list[dict], counters: dict) -> None:
        raw_sha = state.get("raw_sha256")
        if raw_sha is None:
            if state.get("status") == "complete":
                raw_errors.append(_error(
                    "raw", job.id, "complete state has no raw_sha256"))
            return
        if not _valid_sha(raw_sha):
            raw_errors.append(_error("raw", job.id, "invalid raw_sha256"))
            return
        fingerprint = state.get("fingerprint")
        if not _valid_sha(fingerprint):
            raw_errors.append(_error("raw", job.id, "missing or invalid fingerprint"))
            return
        signature = fingerprint[:16]
        try:
            local = _safe_join(self.local_checkpoint, "cases", job.id, signature, "raw.mp4")
            remote = _remote_join(
                self.remote_checkpoint, "cases", job.id, signature, "raw.mp4")
            outcome = self._download(
                remote, local, raw_sha,
                label=f"{job.id} raw.mp4",
                validator=None,
            )
            counters[outcome] = counters.get(outcome, 0) + 1
        except Exception as exc:  # noqa: BLE001 - contained per-job backup failure
            raw_errors.append(_error("raw", job.id, exc))

    def _backup_output(self, job: JobExpectation, state: dict,
                       output_errors: list[dict], counters: dict) -> int:
        frames = _positive_int(state.get("frames"))
        if frames is None:
            output_errors.append(_error(
                "output", job.id, "complete state has no positive integer frames"))
            return 0
        raw_outputs = state.get("outputs")
        if not isinstance(raw_outputs, list):
            output_errors.append(_error(
                "output", job.id, "complete state has no outputs list"))
            return 0
        outputs: dict[str, list[dict]] = {}
        for item in raw_outputs:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if isinstance(name, str):
                outputs.setdefault(name, []).append(item)
        validated = 0
        for name in job.names:
            matches = outputs.get(name, [])
            if not matches:
                output_errors.append(_error(
                    "output", job.id, f"missing expected output {name!r}"))
                continue
            if len(matches) != 1:
                output_errors.append(_error(
                    "output", job.id, f"duplicate output entry {name!r}"))
                continue
            expected_sha = matches[0].get("sha256")
            if not _valid_sha(expected_sha):
                output_errors.append(_error(
                    "output", job.id, f"invalid SHA256 for {name!r}"))
                continue
            try:
                local = _safe_join(self.local_output, name)
                remote = _remote_join(self.remote_output, name)
                outcome = self._download(
                    remote, local, expected_sha,
                    label=f"{job.id} {name}",
                    validator=lambda path, j=job, f=frames, n=name: self._validate_media(
                        path, f, j.original, label=f"{j.id} {n}"),
                )
                counters[outcome] = counters.get(outcome, 0) + 1
                validated += 1
            except Exception as exc:  # noqa: BLE001 - contained per-file failure
                output_errors.append(_error("output", job.id, exc))
        return validated

    def run_once(self) -> dict:
        """Perform one full read-only poll and write the local evidence report."""
        snapshot = self._ssh_snapshot()
        structural_errors: list[dict] = []
        output_errors: list[dict] = []
        raw_errors: list[dict] = []
        failed_states: list[dict] = []
        pending_jobs: list[str] = []
        status_counts: dict[str, int] = {}
        states: dict[str, dict] = {}
        state_files_saved = 0
        state_files_unchanged = 0
        output_counters: dict[str, int] = {}
        raw_counters: dict[str, int] = {}
        remote_report_summary = None

        report_entry = snapshot.get("report")
        try:
            report_text = _entry_text(report_entry, MAX_REPORT_BYTES, "batch report")
            if report_text is not None:
                remote_report = _parse_json_object(report_text, "batch report")
                remote_report_summary = {
                    "status_counts": remote_report.get("status_counts"),
                    "generated_outputs": remote_report.get("generated_outputs"),
                }
                _save_if_changed(self.local_output / "batch-report.json",
                                 report_text.encode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - report error is evidence, not a crash
            structural_errors.append(_error("report", None, exc))

        state_entries = snapshot.get("states") or {}
        for job in self.expectations.jobs:
            entry = state_entries.get(job.id, {"missing": True})
            try:
                text = _entry_text(entry, MAX_STATE_BYTES, f"state {job.id}")
                if text is None:
                    status_counts["missing"] = status_counts.get("missing", 0) + 1
                    pending_jobs.append(job.id)
                    continue
                state = _parse_json_object(text, f"state {job.id}")
                states[job.id] = state
                state_path = _safe_join(self.local_checkpoint, "state", job.id + ".json")
                if _save_if_changed(state_path, text.encode("utf-8")):
                    state_files_saved += 1
                else:
                    state_files_unchanged += 1
            except Exception as exc:  # noqa: BLE001 - contained per-state corruption
                structural_errors.append(_error("state", job.id, exc))

        complete_jobs = 0
        validated_names = 0
        for job in self.expectations.jobs:
            state = states.get(job.id)
            if state is None:
                continue
            status = state.get("status")
            if not isinstance(status, str) or not status:
                structural_errors.append(_error("state", job.id, "missing or invalid status"))
                continue
            status_counts[status] = status_counts.get(status, 0) + 1
            state_job_id = state.get("job_id")
            if state_job_id is not None and state_job_id != job.id:
                structural_errors.append(_error(
                    "state", job.id, f"job_id mismatch: {state_job_id!r}"))
                continue
            self._backup_raw(job, state, raw_errors, raw_counters)
            if status.startswith("failed"):
                failed_states.append({
                    "job_id": job.id,
                    "source": state.get("source", job.source),
                    "status": status,
                    "error": _short(state.get("error", ""), 1600),
                })
                continue
            if status != "complete":
                pending_jobs.append(job.id)
                continue
            complete_jobs += 1
            validated_names += self._backup_output(
                job, state, output_errors, output_counters)

        declared_raw = sum(
            1 for state in states.values() if _valid_sha(state.get("raw_sha256")))
        raw_ready = (
            raw_counters.get("verified", 0) + raw_counters.get("downloaded", 0))
        complete_condition = (
            complete_jobs == len(self.expectations.jobs)
            and validated_names == len(self.expectations.expected_names)
            and raw_ready == declared_raw
            and not structural_errors
            and not output_errors
            and not raw_errors
        )
        report = {
            "schema_version": 1,
            "checked_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "session": self.session,
            "remote_checkpoint": self.remote_checkpoint,
            "remote_output": self.remote_output,
            "local_output": str(self.local_output),
            "local_checkpoint": str(self.local_checkpoint),
            "expected_jobs": len(self.expectations.jobs),
            "expected_names": len(self.expectations.expected_names),
            "complete_jobs": complete_jobs,
            "validated_names": validated_names,
            "all_complete": bool(complete_condition),
            "status_counts": dict(sorted(status_counts.items())),
            "pending_jobs": pending_jobs,
            "failed_states": failed_states,
            "structural_errors": structural_errors,
            "output_errors": output_errors,
            "raw_errors": raw_errors,
            "raw_backups": {
                "expected": declared_raw,
                "ready": raw_ready,
                "verified": raw_counters.get("verified", 0),
                "downloaded": raw_counters.get("downloaded", 0),
                "failed": len(raw_errors),
            },
            "outputs_verified": output_counters.get("verified", 0),
            "outputs_downloaded": output_counters.get("downloaded", 0),
            "state_files_saved": state_files_saved,
            "state_files_unchanged": state_files_unchanged,
            "remote_report": remote_report_summary,
        }
        _atomic_write_json(self.report_path, report)
        return report


def exit_status(report: dict) -> int:
    """Return 0 only for fully validated outputs; all other outcomes return 1."""
    if report.get("failed_states") or report.get("structural_errors"):
        return 1
    return 0 if report.get("all_complete") else 1


def _progress(report: dict) -> str:
    return (
        f"complete {report['complete_jobs']}/{report['expected_jobs']} jobs, "
        f"{report['validated_names']}/{report['expected_names']} outputs; "
        f"pending {len(report['pending_jobs'])}; "
        f"raw {report['raw_backups']['verified']} verified/"
        f"{report['raw_backups']['downloaded']} downloaded/"
        f"{report['raw_backups']['failed']} failed; "
        f"errors {len(report['output_errors'])} output/"
        f"{len(report['raw_errors'])} raw"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only SCAIL-2 Colab monitor and atomic local backup.")
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--remote-checkpoint", default=DEFAULT_REMOTE_CHECKPOINT)
    parser.add_argument("--remote-output", default=DEFAULT_REMOTE_OUTPUT)
    parser.add_argument("--local-output", type=Path, default=DEFAULT_LOCAL_OUTPUT)
    parser.add_argument("--local-checkpoint", type=Path, default=None,
                        help="default: LOCAL_OUTPUT/checkpoints")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=None,
                        help="default: LOCAL_OUTPUT/monitor-report.json")
    parser.add_argument("--poll", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--command-timeout", type=float, default=DEFAULT_COMMAND_TIMEOUT)
    parser.add_argument("--colab-command", default="colab")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS,
                        help="expected output frame rate (default 16)")
    parser.add_argument("--once", action="store_true",
                        help="single iteration; nonzero unless fully complete")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.poll <= 0:
        print("[monitor] ERROR: --poll must be positive", file=sys.stderr)
        return 1
    try:
        instance = Monitor(
            session=args.session,
            remote_checkpoint=args.remote_checkpoint,
            remote_output=args.remote_output,
            local_output=args.local_output,
            local_checkpoint=args.local_checkpoint,
            manifest_path=args.manifest,
            report_path=args.report,
            command_timeout=args.command_timeout,
            colab_command=args.colab_command,
            fps=args.fps,
        )
    except MonitorError as exc:
        print(f"[monitor] ERROR: {exc}", file=sys.stderr)
        return 1
    while True:
        try:
            report = instance.run_once()
        except SnapshotError as exc:
            print(f"[monitor] snapshot error: {_short(exc)}", file=sys.stderr)
            if args.once:
                return 1
            time.sleep(args.poll)
            continue
        except (MonitorError, OSError) as exc:
            print(f"[monitor] ERROR: {_short(exc)}", file=sys.stderr)
            return 1
        if report["failed_states"] or report["structural_errors"]:
            for failure in report["failed_states"]:
                print(
                    f"[monitor] FAILED {failure['job_id']} {failure['status']}: "
                    f"{failure['error']}", file=sys.stderr)
            for error in report["structural_errors"]:
                print(f"[monitor] ERROR {error['job_id']}: {error['message']}",
                      file=sys.stderr)
            print(f"[monitor] report: {instance.report_path}", file=sys.stderr)
            return 1
        if report["all_complete"]:
            print(f"[monitor] COMPLETE: {_progress(report)}")
            print(f"[monitor] report: {instance.report_path}")
            return 0
        if not report["pending_jobs"]:
            for error in report["output_errors"]:
                print(
                    f"[monitor] OUTPUT ERROR {error['job_id']}: {error['message']}",
                    file=sys.stderr)
            for error in report["raw_errors"]:
                print(
                    f"[monitor] RAW ERROR {error['job_id']}: {error['message']}",
                    file=sys.stderr)
            print(
                "[monitor] INCOMPLETE: no pending jobs, but outputs/raw checkpoints "
                f"did not validate; report: {instance.report_path}",
                file=sys.stderr)
            return 1
        print(f"[monitor] waiting: {_progress(report)}")
        if args.once:
            return 1
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
