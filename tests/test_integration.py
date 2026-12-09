"""End-to-end run_batch tests with real FFmpeg media and fake ML adapters.

These tests intentionally drive the public ``run_batch`` surface.  Only the two
external GPU dependencies are replaced: the SAM tracker and the WAN engine.
Everything else -- source inventory checks, normalization, mask padding,
checkpoint copying, composition, muxing, audio restoration and resumability --
is the production code path and writes real files.

The fake engine consumes the prepared driving frames and inverts them.  That
makes generated content distinguishable from the original background, so the
source-background assertion cannot pass merely because the engine copied the
source pixels.  The fake tracker derives its bool centre rectangle directly
from each video's ffprobe dimensions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from recast_kit import media
from recast_kit.batch import run_batch
from recast_kit.config import SCHEMA_VERSION, RenderSettings
from recast_kit.masks import read_rgb_video, write_rgb_video

FFMPEG = "ffmpeg"
FRAME = 1 / 16
SOURCE_WIDTH = 96
SOURCE_HEIGHT = 128
TARGET = (64, 96)


def _run_text(args: list[str]) -> None:
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"command failed ({result.returncode}): {args!r}\nstderr:\n{result.stderr}"
        )


def _run_bytes(args: list[str]) -> bytes:
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"command failed ({result.returncode}): {args!r}\nstderr:\n"
            f"{result.stderr.decode('utf-8', 'replace')}"
        )
    return result.stdout


def _make_source(path: Path) -> None:
    """A red background with a blue centre subject and real AAC audio."""
    video = (
        f"color=c=red:s={SOURCE_WIDTH}x{SOURCE_HEIGHT}:r=16:d=0.5,"
        "drawbox=x=24:y=32:w=48:h=64:color=blue:t=fill"
    )
    _run_text(
        [
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            video,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-shortest",
            str(path),
        ]
    )


def _make_reference(path: Path) -> None:
    pixels = np.zeros((64, 64, 4), dtype=np.uint8)
    pixels[8:56, 16:48] = (210, 120, 60, 255)
    Image.fromarray(pixels, mode="RGBA").save(path)


def _decode_rgb_frame(path: Path, index: int = 0) -> np.ndarray:
    raw = _run_bytes(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    expected = SOURCE_WIDTH * SOURCE_HEIGHT * 3
    assert len(raw) == expected, f"decoded {len(raw)} bytes, expected {expected}"
    return np.frombuffer(raw, dtype=np.uint8).reshape(SOURCE_HEIGHT, SOURCE_WIDTH, 3)


class Lifecycle:
    """Records SAM/engine lifetimes and rejects any overlapping use."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int, str]] = []
        self._trackers: set[int] = set()
        self._engines: set[int] = set()
        self._next_id = 1

    def open_tracker(self, name: str) -> int:
        assert not self._engines, "SAM tracker opened while the ML engine was alive"
        ident = self._next_id
        self._next_id += 1
        self._trackers.add(ident)
        self.events.append(("sam_open", ident, name))
        return ident

    def close_tracker(self, ident: int, name: str) -> None:
        assert ident in self._trackers, "closing an untracked SAM instance"
        self._trackers.remove(ident)
        self.events.append(("sam_close", ident, name))

    def open_engine(self, name: str) -> int:
        assert not self._trackers, "ML engine opened while SAM was alive"
        assert not self._engines, "second ML engine opened before close"
        ident = self._next_id
        self._next_id += 1
        self._engines.add(ident)
        self.events.append(("engine_open", ident, name))
        return ident

    def close_engine(self, ident: int, name: str) -> None:
        assert ident in self._engines, "closing an untracked ML engine"
        self._engines.remove(ident)
        self.events.append(("engine_close", ident, name))

    def idle(self) -> bool:
        return not self._trackers and not self._engines

    def names(self) -> list[str]:
        return [event[0] for event in self.events]


class FakeTracker:
    """Deterministic centre-rectangle subject masks, shaped from ffprobe."""

    def __init__(self, recorder: Lifecycle, segments: list[dict]) -> None:
        self._recorder = recorder
        self._segments = segments
        self._ident = recorder.open_tracker("fake-tracker")
        self._closed = False

    def segment(self, video: Path) -> np.ndarray:
        video = Path(video)
        info = media.probe_video(video)
        frames, height, width = info["frames"], info["height"], info["width"]
        assert frames > 0 and height > 0 and width > 0
        mask = np.zeros((frames, height, width), dtype=bool)
        mask[:, height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = True
        assert mask.dtype == np.bool_
        assert mask.shape == (frames, height, width)
        self._segments.append({"name": video.name, "shape": mask.shape})
        return mask

    def close(self) -> None:
        if not self._closed:
            self._recorder.close_tracker(self._ident, "fake-tracker")
            self._closed = True


class FakeEngine:
    """Fake WAN renderer: invert the prepared driving frames, keep timings."""

    def __init__(self, fakes: "FakeML", settings: RenderSettings) -> None:
        self._fakes = fakes
        self._settings = settings
        self._ident = fakes.lifecycle.open_engine("fake-engine")
        self._closed = False

    def render(self, case: Path, output: Path, target: tuple[int, int]) -> dict:
        self._fakes.engine_render_calls += 1
        case, output = Path(case), Path(output)
        prepared = case / "rendered_v2.mp4"
        info = media.probe_video(prepared)
        assert (info["width"], info["height"]) == tuple(target)
        assert info["frames"] > 0
        assert (case / "ref.png").is_file()
        assert (case / "replace_mask.mp4").is_file()
        inverted = (
            (255 - frame).astype(np.uint8)
            for frame in read_rgb_video(prepared, target[0], target[1])
        )
        write_rgb_video(output, inverted, target[0], target[1], fps=self._settings.fps)
        generated = media.probe_video(output)
        assert generated["frames"] == info["frames"]
        assert abs(generated["fps"] - self._settings.fps) < 0.001
        return {
            "generation_seconds": 0.0,
            "peak_allocated_gb": 0.0,
            "peak_reserved_gb": 0.0,
            "model_load_seconds": 0.0,
        }

    def close(self) -> None:
        if not self._closed:
            self._fakes.lifecycle.close_engine(self._ident, "fake-engine")
            self._closed = True


class FakeML:
    """Factory bundle passed through run_batch's narrow injection points."""

    def __init__(self, settings: RenderSettings) -> None:
        self.settings = settings
        self.lifecycle = Lifecycle()
        self.engine_batch_calls = 0
        self.engine_render_calls = 0
        self.tracker_batch_calls = 0
        self.segments: list[dict] = []

    def tracker_factory(self, pose_repo: Path, checkpoint: Path) -> FakeTracker:
        self.tracker_batch_calls += 1
        return FakeTracker(self.lifecycle, self.segments)

    def engine_factory(self, repo: Path, paths, settings: RenderSettings) -> FakeEngine:
        self.engine_batch_calls += 1
        return FakeEngine(self, settings)


@dataclass
class Rig:
    source_root: Path
    refs: Path
    work: Path
    checkpoint: Path
    output: Path
    repo: Path
    paths: dict
    source: Path
    alias: Path
    reference: Path
    manifest: dict
    settings: RenderSettings
    fakes: FakeML
    source_sha: str
    source_mtime_ns: int

    @property
    def job(self) -> dict:
        return self.manifest["jobs"][0]

    @property
    def primary_output(self) -> Path:
        return self.output / self.job["source"]

    @property
    def alias_output(self) -> Path:
        return self.output / self.job["aliases"][0]

    @property
    def state_path(self) -> Path:
        return self.checkpoint / "state" / f"{self.job['id']}.json"

    def case_dir(self, signature: str) -> Path:
        return self.checkpoint / "cases" / self.job["id"] / signature[:16]

    def run(self) -> list[dict]:
        return run_batch(
            self.manifest,
            self.source_root,
            self.refs,
            self.work,
            self.checkpoint,
            self.output,
            self.repo,
            self.paths,
            settings=self.settings,
            tracker_factory=self.fakes.tracker_factory,
            engine_factory=self.fakes.engine_factory,
        )


def _make_rig(tmp_path: Path) -> Rig:
    root = tmp_path / "integration workspace"
    source_root = root / "source clips"
    refs = root / "reference images"
    source_root.mkdir(parents=True)
    refs.mkdir(parents=True)

    source = source_root / "source main.mp4"
    alias = source_root / "source duplicate.mp4"
    _make_source(source)
    shutil.copyfile(source, alias)
    reference = refs / "subject reference.png"
    _make_reference(reference)

    source_probe = media.probe_video(source)
    assert source_probe["frames"] == 8
    assert source_probe["has_audio"] is True
    job = {
        "id": "job1",
        "source": source.name,
        "aliases": [alias.name],
        "sha256": media.sha256_file(source),
        "reference": reference.name,
        "target": list(TARGET),
        "prompt": "Subject follows the source motion in the original scene.",
        "original": source_probe,
    }
    settings = RenderSettings()
    repo = root / "fake scail repo"
    repo.mkdir()
    paths = {"sam3_path": str(root / "fake sam3 checkpoint.pt")}
    return Rig(
        source_root=source_root,
        refs=refs,
        work=root / "work with spaces",
        checkpoint=root / "checkpoint with spaces",
        output=root / "outputs with spaces",
        repo=repo,
        paths=paths,
        source=source,
        alias=alias,
        reference=reference,
        manifest={"schema_version": SCHEMA_VERSION, "jobs": [job]},
        settings=settings,
        fakes=FakeML(settings),
        source_sha=media.sha256_file(source),
        source_mtime_ns=source.stat().st_mtime_ns,
    )


def _assert_sources_untouched(rig: Rig) -> None:
    assert media.sha256_file(rig.source) == rig.source_sha
    assert media.sha256_file(rig.alias) == rig.source_sha
    assert rig.source.stat().st_mtime_ns == rig.source_mtime_ns


def _assert_deliverable(rig: Rig) -> dict:
    primary, alias = rig.primary_output, rig.alias_output
    assert primary.is_file() and alias.is_file()
    assert media.sha256_file(primary) == media.sha256_file(alias), "alias bytes differ"

    original = rig.job["original"]
    info = media.probe_video(primary)
    assert info["frames"] == original["frames"] == 8
    assert info["fps"] == pytest.approx(16.0, abs=0.001)
    assert info["duration"] == pytest.approx(original["duration"], abs=FRAME)
    assert (info["width"], info["height"]) == (SOURCE_WIDTH, SOURCE_HEIGHT)
    assert info["has_audio"] is True
    assert info["audio_codec"] == "aac"
    assert info["audio_duration"] == pytest.approx(
        original["audio_duration"], abs=FRAME
    )
    alias_info = media.probe_video(alias)
    assert alias_info["frames"] == info["frames"]
    assert alias_info["has_audio"] is True

    frame = _decode_rgb_frame(primary)
    # The original has a red background and blue centre.  The fake engine
    # inverts prepared driving frames, making generated subject pixels yellow.
    # Every sampled peripheral pixel is outside the union subject matte, so it
    # must remain the untouched original red background.
    for y, x in ((2, 2), (4, SOURCE_WIDTH - 4), (SOURCE_HEIGHT - 4, 2), (2, SOURCE_WIDTH // 2)):
        pixel = frame[y, x].astype(int)
        assert pixel[0] > 180 and pixel[1] < 80 and pixel[2] < 80, (
            f"source background was not retained at ({x},{y}): {pixel.tolist()}"
        )
    centre = frame[SOURCE_HEIGHT // 2, SOURCE_WIDTH // 2].astype(int)
    assert centre[0] > 150 and centre[1] > 150 and centre[2] < 90, (
        f"generated union-matte content missing at centre: {centre.tolist()}"
    )
    _assert_sources_untouched(rig)
    return info


def _assert_checkpoint_geometry(rig: Rig, signature: str) -> Path:
    case = rig.case_dir(signature)
    assert case.is_dir()
    prepared = json.loads((case / "prepared.json").read_text(encoding="utf-8"))
    assert prepared["frames"] == 8
    assert prepared["padded_frames"] == 81
    assert media.probe_video(case / "normalized.mp4")["frames"] == 8
    assert media.probe_video(case / "rendered_v2.mp4")["frames"] == 81
    assert media.probe_video(case / "replace_mask.mp4")["frames"] == 81
    assert media.probe_video(case / "source_matte.mp4")["frames"] == 8
    raw = media.probe_video(case / "raw.mp4")
    assert raw["frames"] == 81
    assert (raw["width"], raw["height"]) == TARGET
    assert raw["has_audio"] is False
    return case


def test_run_batch_end_to_end_media_checkpoint_resume_and_recovery(
    tmp_path: Path,
) -> None:
    rig = _make_rig(tmp_path)
    fakes = rig.fakes

    states = rig.run()
    assert [state["status"] for state in states] == ["complete"]
    state = states[0]
    assert state["frames"] == 8
    assert state["metrics"]["preprocess_seconds"] >= 0
    assert state["metrics"]["finalize_seconds"] >= 0

    report = json.loads((rig.output / "batch-report.json").read_text(encoding="utf-8"))
    assert report["generated_outputs"] == 2
    assert report["jobs"][0]["status"] == "complete"

    case = _assert_checkpoint_geometry(rig, state["fingerprint"])
    _assert_deliverable(rig)
    assert [item["name"] for item in state["outputs"]] == [
        rig.job["source"],
        rig.job["aliases"][0],
    ]
    assert fakes.engine_batch_calls == 1
    assert fakes.engine_render_calls == 1
    assert fakes.tracker_batch_calls == 2  # one prepare pass, one finalize pass
    assert [entry["shape"] for entry in fakes.segments[:2]] == [
        (8, TARGET[1], TARGET[0]),
        (81, TARGET[1], TARGET[0]),
    ]
    assert [entry["name"] for entry in fakes.segments[:2]] == [
        "normalized.mp4",
        "raw.mp4",
    ]
    assert fakes.lifecycle.names() == [
        "sam_open",
        "sam_close",
        "engine_open",
        "engine_close",
        "sam_open",
        "sam_close",
    ]
    assert fakes.lifecycle.idle()

    # A verified completed job must not touch either ML model again.
    baseline_hashes = (
        media.sha256_file(rig.primary_output),
        media.sha256_file(rig.alias_output),
    )
    engine_calls = fakes.engine_render_calls
    tracker_calls = fakes.tracker_batch_calls
    event_count = len(fakes.lifecycle.events)
    resumed = rig.run()
    assert resumed[0]["status"] == "complete"
    assert fakes.engine_batch_calls == 1
    assert fakes.engine_render_calls == engine_calls
    assert fakes.tracker_batch_calls == tracker_calls
    assert len(fakes.lifecycle.events) == event_count
    assert (
        media.sha256_file(rig.primary_output),
        media.sha256_file(rig.alias_output),
    ) == baseline_hashes
    assert fakes.lifecycle.idle()

    # Missing delivery: restore from the rendered raw checkpoint, no WAN call.
    rig.primary_output.unlink()
    restored = rig.run()
    assert restored[0]["status"] == "complete"
    assert fakes.engine_render_calls == engine_calls
    assert fakes.tracker_batch_calls == tracker_calls + 1  # final composite only
    assert fakes.lifecycle.names()[-2:] == ["sam_open", "sam_close"]
    assert fakes.lifecycle.idle()
    _assert_deliverable(rig)

    # Corrupt delivery: checksum rejects it and the checkpoint restores it.
    rig.primary_output.write_bytes(b"not an mp4")
    corrupted = rig.run()
    assert corrupted[0]["status"] == "complete"
    assert fakes.engine_render_calls == engine_calls
    assert fakes.tracker_batch_calls == tracker_calls + 2
    assert fakes.lifecycle.idle()
    _assert_deliverable(rig)

    # Missing delivery + missing raw checkpoint: this one must call the engine
    # again, rebuild raw.mp4 and then finalize a fresh deliverable.
    sig = corrupted[0]["fingerprint"]
    raw_checkpoint = rig.case_dir(sig) / "raw.mp4"
    rig.primary_output.unlink()
    raw_checkpoint.unlink()
    rerendered = rig.run()
    assert rerendered[0]["status"] == "complete"
    assert fakes.engine_batch_calls == 2
    assert fakes.engine_render_calls == engine_calls + 1
    assert raw_checkpoint.is_file()
    assert media.probe_video(raw_checkpoint)["frames"] == 81
    assert fakes.lifecycle.names()[-4:] == [
        "engine_open",
        "engine_close",
        "sam_open",
        "sam_close",
    ]
    assert fakes.lifecycle.idle()
    _assert_deliverable(rig)

    # The same checkpoint/state directory remains the only source path used.
    assert state["outputs"] == rerendered[0]["outputs"] or {
        item["name"] for item in rerendered[0]["outputs"]
    } == {rig.job["source"], rig.job["aliases"][0]}
    assert case.is_dir()
    _assert_sources_untouched(rig)


def test_changed_reference_invalidates_complete_resume(tmp_path: Path) -> None:
    rig = _make_rig(tmp_path)

    first = rig.run()[0]
    assert first["status"] == "complete"
    old_signature = first["fingerprint"]
    old_case = rig.case_dir(old_signature)
    engine_calls = rig.fakes.engine_render_calls
    tracker_calls = rig.fakes.tracker_batch_calls
    _assert_deliverable(rig)

    pixels = np.asarray(Image.open(rig.reference).convert("RGBA")).copy()
    pixels[20:40, 20:40, 0] = 17
    Image.fromarray(pixels).save(rig.reference)
    changed_reference_sha = media.sha256_file(rig.reference)

    second = rig.run()[0]
    assert second["status"] == "complete"
    assert second["fingerprint"] != old_signature
    assert media.sha256_file(rig.reference) == changed_reference_sha
    assert rig.fakes.engine_batch_calls == 2
    assert rig.fakes.engine_render_calls == engine_calls + 1
    assert rig.fakes.tracker_batch_calls == tracker_calls + 2
    new_case = rig.case_dir(second["fingerprint"])
    assert new_case.is_dir() and new_case != old_case
    assert old_case.is_dir(), "old checkpoint case should not be destroyed"
    assert (new_case / "raw.mp4").is_file()
    assert rig.fakes.lifecycle.idle()
    assert rig.fakes.lifecycle.names() == [
        "sam_open",
        "sam_close",
        "engine_open",
        "engine_close",
        "sam_open",
        "sam_close",
        "sam_open",
        "sam_close",
        "engine_open",
        "engine_close",
        "sam_open",
        "sam_close",
    ]
    _assert_deliverable(rig)
    _assert_sources_untouched(rig)
