"""Focused batch tests: output safety, per-job containment and model lifetimes.

These tests never load SAM3, WAN, CUDA or FFmpeg.  Media probing hashing is real
where it is cheap; only the two GPU entry points and the generated-video probe
are replaced.  The lifecycle log asserts that the SAM tracker and the WAN engine
never overlap, including after a contained job failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from recast_kit.batch import Budget, resumable_state, run_batch, validate_manifest
from recast_kit.config import SCHEMA_VERSION, RenderSettings
from recast_kit.media import sha256_file


class Lifecycle:
    def __init__(self):
        self.events = []
        self.sam_open = 0
        self.engine_open = 0

    def open_tracker(self):
        self.sam_open += 1
        self.events.append("sam_open")
        return self.sam_open

    def close_tracker(self):
        self.events.append("sam_close")

    def open_engine(self):
        self.engine_open += 1
        self.events.append("engine_open")
        return self.engine_open

    def close_engine(self):
        self.events.append("engine_close")


class FakeTracker:
    def __init__(self, lifecycle):
        self.lifecycle = lifecycle
        self.lifecycle.open_tracker()
        self.closed = False

    def segment(self, video):
        raise AssertionError(f"unexpected real SAM segmentation: {video}")

    def close(self):
        if not self.closed:
            self.closed = True
            self.lifecycle.close_tracker()


class FakeEngine:
    def __init__(self, lifecycle, failing_sources):
        self.lifecycle = lifecycle
        self.failing_sources = set(failing_sources)
        self.renders = []
        self.lifecycle.open_engine()
        self.closed = False

    def render(self, case, output, target):
        self.renders.append((case, target))
        if Path(case).parent.name in self.failing_sources:
            raise RuntimeError("synthetic render failure")
        Path(output).write_bytes(b"raw video")
        return {"generation_seconds": 0.0}

    def close(self):
        if not self.closed:
            self.closed = True
            self.lifecycle.close_engine()


class Rig:
    def __init__(self, root: Path, jobs):
        self.root = root
        self.source_root = root / "sources"
        self.refs = root / "refs"
        self.work = root / "work"
        self.checkpoint = root / "checkpoint"
        self.output = root / "output"
        self.repo = root / "repo"
        self.source_root.mkdir()
        self.refs.mkdir()
        self.repo.mkdir()
        (self.refs / "ref.png").write_bytes(b"reference")
        for job in jobs:
            (self.source_root / job["source"]).write_bytes(("video-" + job["id"]).encode())
            for alias in job.get("aliases", []):
                (self.source_root / alias).write_bytes(("video-" + job["id"]).encode())
        self.manifest = {"schema_version": SCHEMA_VERSION, "jobs": jobs}
        self.settings = RenderSettings()
        self.lifecycle = Lifecycle()
        self.prepare_calls = []
        self.finalize_calls = []
        self.render_calls = []
        self.failing_prepare = set()
        self.failing_finalize = set()
        self.failing_render = set()
        self.prepared_artifacts = 0

    def prepare(self, job, source, reference, case, settings, tracker):
        self.prepare_calls.append(job["id"])
        if job["id"] in self.failing_prepare:
            raise RuntimeError("synthetic prepare failure")
        case = Path(case)
        case.mkdir(parents=True, exist_ok=True)
        (case / "artifact.bin").write_bytes(("artifact-" + job["id"]).encode())
        prepared = {
            "frames": 4,
            "padded_frames": 81,
            "fps": settings.fps,
            "target": list(job["target"]),
            "artifacts": {"artifact.bin": sha256_file(case / "artifact.bin")},
        }
        (case / "prepared.json").write_text(json.dumps(prepared), encoding="utf-8")
        self.prepared_artifacts += 1
        return prepared

    def finalize(self, job, case, raw, source, output, prepared, settings, tracker):
        self.finalize_calls.append(job["id"])
        if job["id"] in self.failing_finalize:
            raise RuntimeError("synthetic finalize failure")
        Path(output).write_bytes(("final-" + job["id"]).encode())
        return {
            "frames": prepared["frames"],
            "duration": job["original"]["duration"],
            "has_audio": job["original"]["has_audio"],
        }

    def tracker_factory(self, repo, sam3_path):
        return FakeTracker(self.lifecycle)

    def engine_factory(self, repo, paths, settings):
        return FakeEngine(self.lifecycle, self.failing_render)

    def run(self, output=None, prepare_only=False):
        return run_batch(
            self.manifest,
            self.source_root,
            self.refs,
            self.work,
            self.checkpoint,
            self.output if output is None else output,
            self.repo,
            {"sam3_path": "unused"},
            settings=self.settings,
            tracker_factory=self.tracker_factory,
            engine_factory=self.engine_factory,
            prepare_only=prepare_only,
        )

    def state(self, job_id):
        return json.loads((self.checkpoint / "state" / f"{job_id}.json").read_text(encoding="utf-8"))

    def report(self):
        return json.loads((self.output / "batch-report.json").read_text(encoding="utf-8"))


def make_job(job_id, source=None, aliases=None):
    return {
        "id": job_id,
        "source": source or f"{job_id}.mp4",
        "aliases": list(aliases or []),
        "reference": "ref.png",
        "sha256": "",  # Filled after the rig creates the source files.
        "target": [64, 96],
        "prompt": "Subject in the original scene.",
        "original": {"duration": 0.5, "has_audio": False},
    }


class BatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make_rig(self, jobs):
        rig = Rig(self.root, jobs)
        for job in jobs:
            job["sha256"] = sha256_file(rig.source_root / job["source"])
        return rig

    def run_rig(self, rig, **kwargs):
        def fake_probe(path):
            return {"frames": 81, "fps": rig.settings.fps, "width": 64, "height": 96,
                    "duration": 81 / rig.settings.fps, "has_audio": False}

        with mock.patch("recast_kit.batch.prepare_case", side_effect=rig.prepare), \
             mock.patch("recast_kit.batch.finalize_case", side_effect=rig.finalize), \
             mock.patch("recast_kit.media.probe_video", side_effect=fake_probe):
            return rig.run(**kwargs)

    def test_budget_stops_before_units_needed_for_next_job(self):
        budget = Budget(starting_cu=10, cu_per_hour=5, start_time=0, reserve_cu=1)
        self.assertFalse(budget.can_start(estimated_seconds=1800, now=5400))
        self.assertTrue(budget.can_start(estimated_seconds=60, now=3600))

    def test_manifest_rejects_duplicate_job_ids_and_path_traversal_aliases(self):
        job = {"id": "a", "source": "a.mp4", "aliases": [], "reference": "ref.png",
               "sha256": "a" * 64, "target": [512, 896], "prompt": "Subject", "original": {}}
        with self.assertRaises(ValueError):
            validate_manifest({"schema_version": 1, "jobs": [job, job]})
        with self.assertRaises(ValueError):
            validate_manifest({"schema_version": 1, "jobs": [dict(job, aliases=["../escape.mp4"])]})

    def test_stale_or_missing_output_is_not_treated_as_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(resumable_state({"fingerprint": "old", "status": "complete"}, "new", root))
            self.assertFalse(resumable_state({"fingerprint": "current", "status": "complete",
                "outputs": [{"name": "missing.mp4", "sha256": "f" * 64}]}, "current", root))

    def test_output_equal_to_source_root_is_rejected_before_any_write(self):
        rig = self.make_rig([make_job("a")])
        source = rig.source_root / "a.mp4"
        before = (sha256_file(source), source.stat().st_mtime_ns)
        with self.assertRaisesRegex(ValueError, "refusing to overwrite source originals"):
            rig.run(output=rig.source_root)
        self.assertEqual((sha256_file(source), source.stat().st_mtime_ns), before)
        self.assertFalse((rig.output / "batch-report.json").exists())
        self.assertFalse((rig.checkpoint / "state").exists())
        self.assertEqual(rig.prepare_calls, [])

    def test_prepare_failure_is_persisted_and_later_job_continues(self):
        rig = self.make_rig([make_job("a"), make_job("b")])
        rig.failing_prepare = {"a"}
        states = self.run_rig(rig)

        self.assertEqual([state["status"] for state in states], ["failed_prepare", "complete"])
        failed = rig.state("a")
        self.assertEqual(failed["status"], "failed_prepare")
        self.assertIn("RuntimeError: synthetic prepare failure", failed["error"])
        self.assertEqual(rig.state("b")["status"], "complete")
        report = rig.report()
        self.assertEqual(report["status_counts"], {"failed_prepare": 1, "complete": 1})
        self.assertTrue((rig.output / "b.mp4").is_file())
        self.assertEqual(rig.lifecycle.events, [
            "sam_open", "sam_close", "engine_open", "engine_close", "sam_open", "sam_close",
        ])

    def test_changed_source_is_contained_as_failed_prepare_and_later_job_continues(self):
        rig = self.make_rig([make_job("a"), make_job("b")])
        (rig.source_root / "a.mp4").write_bytes(b"source changed after manifest")
        states = self.run_rig(rig)

        self.assertEqual([state["status"] for state in states], ["failed_prepare", "complete"])
        failed = rig.state("a")
        self.assertEqual(failed["status"], "failed_prepare")
        self.assertIn("Source missing or checksum changed", failed["error"])
        self.assertNotIn("fingerprint", failed)
        self.assertEqual(rig.prepare_calls, ["b"])
        self.assertEqual(rig.report()["status_counts"], {"failed_prepare": 1, "complete": 1})
        self.assertTrue((rig.output / "b.mp4").is_file())
        self.assertFalse((rig.output / "a.mp4").exists())

    def test_render_failure_is_persisted_and_later_job_reuses_isolated_engine(self):
        rig = self.make_rig([make_job("a"), make_job("b")])
        rig.failing_render = {"a"}
        states = self.run_rig(rig)

        self.assertEqual([state["status"] for state in states], ["failed_render", "complete"])
        failed = rig.state("a")
        self.assertEqual(failed["status"], "failed_render")
        self.assertIn("RuntimeError: synthetic render failure", failed["error"])
        self.assertEqual(rig.state("b")["status"], "complete")
        self.assertEqual(rig.lifecycle.engine_open, 1)
        self.assertEqual(rig.lifecycle.events, [
            "sam_open", "sam_close", "engine_open", "engine_close", "sam_open", "sam_close",
        ])
        self.assertEqual(rig.report()["status_counts"], {"failed_render": 1, "complete": 1})
        self.assertFalse((rig.output / "a.mp4").exists())
        self.assertTrue((rig.output / "b.mp4").is_file())

    def test_finalize_failure_is_persisted_without_outputs_and_later_job_continues(self):
        rig = self.make_rig([make_job("a", aliases=["a-alias.mp4"]), make_job("b")])
        rig.failing_finalize = {"a"}
        states = self.run_rig(rig)

        self.assertEqual([state["status"] for state in states], ["failed_finalize", "complete"])
        failed = rig.state("a")
        self.assertEqual(failed["status"], "failed_finalize")
        self.assertIn("RuntimeError: synthetic finalize failure", failed["error"])
        self.assertNotIn("outputs", failed)
        self.assertEqual(rig.state("b")["status"], "complete")
        self.assertEqual(rig.report()["status_counts"], {"failed_finalize": 1, "complete": 1})
        self.assertFalse((rig.output / "a.mp4").exists())
        self.assertFalse((rig.output / "a-alias.mp4").exists())
        self.assertTrue((rig.output / "b.mp4").is_file())
        self.assertEqual(rig.lifecycle.events, [
            "sam_open", "sam_close", "engine_open", "engine_close", "sam_open", "sam_close",
        ])

    def test_escaping_error_still_writes_report_in_finally(self):
        rig = self.make_rig([make_job("a")])

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt("synthetic interrupt")

        def fake_probe(path):
            return {"frames": 81, "fps": 16.0, "width": 64, "height": 96,
                    "duration": 81 / 16.0, "has_audio": False}

        with mock.patch("recast_kit.batch.prepare_case", side_effect=interrupted), \
             mock.patch("recast_kit.media.probe_video", side_effect=fake_probe):
            with self.assertRaises(KeyboardInterrupt):
                rig.run()

        report = rig.report()
        self.assertEqual(report["jobs"][0]["status"], "pending")
        self.assertIn("status_counts", report)
        self.assertEqual(rig.lifecycle.events, ["sam_open", "sam_close"])


if __name__ == "__main__":
    unittest.main()
