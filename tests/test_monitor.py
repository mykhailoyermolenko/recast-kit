"""Regression tests for the read-only Colab batch monitor.

All cloud access is replaced by an in-memory command runner.  The tests use
real temporary files for atomic hashing and path checks, plus a fake ffprobe
function so no model, video, network, or Colab runtime is touched.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
MONITOR_PATH = ROOT / "scripts" / "monitor_colab.py"
SPEC = importlib.util.spec_from_file_location("monitor_colab", MONITOR_PATH)
monitor = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = monitor
SPEC.loader.exec_module(monitor)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def completed(argv, code=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(argv, code, stdout=stdout, stderr=stderr)


class FakeCloud:
    """Mock subprocess runner that serves a JSON snapshot and named files."""

    def __init__(self, snapshot, files=None, corrupt=None):
        self.snapshot = snapshot
        self.files = dict(files or {})
        self.corrupt = dict(corrupt or {})
        self.commands = []
        self.snapshot_calls = 0
        self.download_calls = []

    def __call__(self, argv, timeout):
        argv = [str(item) for item in argv]
        self.commands.append(argv)
        if "ssh" in argv:
            self.snapshot_calls += 1
            snapshot = self.snapshot() if callable(self.snapshot) else self.snapshot
            return completed(argv, stdout=json.dumps(snapshot))
        if "download" in argv:
            remote, destination = argv[-2], Path(argv[-1])
            self.download_calls.append((remote, destination))
            if remote in self.corrupt:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(self.corrupt[remote])
                return completed(argv, code=0)
            if remote not in self.files:
                return completed(argv, code=1, stderr="remote file not found")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.files[remote])
            return completed(argv, code=0)
        raise AssertionError(f"unexpected cloud command: {argv}")

    @property
    def downloads(self):
        return [remote for remote, _ in self.download_calls]


class FakeProber:
    def __init__(self, by_sha=None, default=None):
        self.by_sha = dict(by_sha or {})
        self.default = dict(default or {
            "width": 1080, "height": 1920, "duration": 5.0625,
            "fps": 16.0, "frames": 81, "has_audio": True,
            "audio_start_time": 0.0, "audio_duration": 5.0,
        })
        self.calls = []

    def __call__(self, path):
        self.calls.append(Path(path))
        data = Path(path).read_bytes()
        value = self.by_sha.get(sha(data), self.default)
        if isinstance(value, Exception):
            raise value
        return dict(value)


class MonitorTestBase(unittest.TestCase):
    def scenario(self, root: Path, *, aliases=(), status="complete", probe_overrides=None,
                 state_overrides=None, manifest_names=None):
        """Build one-job local/remote fixture with valid hashes by default."""
        job_id = "a" * 16
        fingerprint = "b" * 64
        name = "clip.mp4"
        names = (name, *aliases)
        output_bytes = {item: ("video:" + item).encode() for item in names}
        raw_bytes = b"raw-checkpoint"
        output_sha = {item: sha(data) for item, data in output_bytes.items()}
        state = {
            "job_id": job_id, "fingerprint": fingerprint, "status": status,
            "fps": 16, "frames": 81, "raw_sha256": sha(raw_bytes),
            "outputs": [{"name": item, "sha256": output_sha[item]} for item in names],
            "source": name,
        }
        if state_overrides:
            state.update(state_overrides)
        report = {"status_counts": {status: 1}, "generated_outputs": len(names)}
        snapshot = {
            "schema": 1,
            "states": {job_id: {"text": json.dumps(state)}},
            "report": {"text": json.dumps(report)},
        }
        full_names = manifest_names or names
        source_root = root / "sources"
        source_root.mkdir(exist_ok=True)
        manifest = {
            "schema_version": 1, "source_files": len(full_names), "unique_videos": 1,
            "source_root_at_preparation": str(source_root),
            "jobs": [{
                "id": job_id, "source": full_names[0], "aliases": list(full_names[1:]),
                "original": {"width": 1080, "height": 1920, "duration": 5.0,
                             "has_audio": True, "audio_start_time": 0.0,
                             "audio_duration": 5.0},
            }],
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        remote_checkpoint = "/content/recast-checkpoints"
        remote_output = "/content/recast-output"
        files = {
            f"{remote_checkpoint}/cases/{job_id}/{fingerprint[:16]}/raw.mp4": raw_bytes,
        }
        files.update({f"{remote_output}/{item}": output_bytes[item] for item in names})
        cloud = FakeCloud(snapshot, files)
        probe = FakeProber(probe_overrides, {
            "width": 1080, "height": 1920, "duration": 5.0625,
            "fps": 16.0, "frames": 81, "has_audio": True,
            "audio_start_time": 0.0, "audio_duration": 5.0,
        })
        instance = monitor.Monitor(
            session="recast-scail2",
            remote_checkpoint=remote_checkpoint,
            remote_output=remote_output,
            local_output=root / "out",
            local_checkpoint=root / "checkpoints",
            manifest_path=manifest_path,
            report_path=root / "out" / "monitor-report.json",
            runner=cloud,
            prober=probe,
        )
        return instance, cloud, probe, {
            "job_id": job_id, "fingerprint": fingerprint, "names": names,
            "output_bytes": output_bytes, "raw_bytes": raw_bytes, "root": root,
            "remote_checkpoint": remote_checkpoint, "remote_output": remote_output,
            "source_root": source_root,
        }

    def test_load_manifest_counts_unique_jobs_and_aliases(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sources = root / "inputs"
            sources.mkdir()
            manifest_path = root / "manifest.json"
            jobs = [{
                "id": f"job{i:013d}",
                "source": f"clip_{i:02d}.mp4",
                "sha256": f"{i:064x}",
                "aliases": [f"clip_{i:02d}_copy.mp4"] if i == 0 else [],
                "target": [512, 896],
                "reference": "ref.png",
                "prompt": "Subject moves naturally.",
                "original": {"width": 576, "height": 1024, "duration": 5.0, "fps": 30.0, "frames": 150, "has_audio": True},
            } for i in range(4)]
            manifest_path.write_text(json.dumps({
                "schema_version": 1,
                "source_root_at_preparation": str(sources),
                "unique_videos": 4,
                "source_files": 5,
                "unique_duration_seconds": 20.0,
                "jobs": jobs,
            }), encoding="utf-8")
            expectations = monitor.load_manifest(manifest_path)
            self.assertEqual(len(expectations.jobs), 4)
            self.assertEqual(len(expectations.expected_names), 5)
            self.assertEqual(expectations.source_root_at_preparation, sources.resolve())

    def test_complete_backup_validates_all_files_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            instance, cloud, probe, fixture = self.scenario(
                Path(td), aliases=("clip (1).mp4",))
            report = instance.run_once()

            self.assertTrue(report["all_complete"])
            self.assertEqual(report["complete_jobs"], 1)
            self.assertEqual(report["validated_names"], 2)
            self.assertEqual(report["raw_backups"]["downloaded"], 1)
            self.assertEqual(report["outputs_downloaded"], 2)
            self.assertEqual(monitor.exit_status(report), 0)
            self.assertFalse(report["failed_states"])
            self.assertFalse(report["structural_errors"])
            self.assertFalse(report["output_errors"])
            self.assertTrue((fixture["root"] / "out" / "monitor-report.json").is_file())
            self.assertTrue((fixture["root"] / "out" / "batch-report.json").is_file())
            state_path = (fixture["root"] / "checkpoints" / "state" /
                          (fixture["job_id"] + ".json"))
            self.assertTrue(state_path.is_file())
            raw_path = (fixture["root"] / "checkpoints" / "cases" /
                        fixture["job_id"] / fixture["fingerprint"][:16] / "raw.mp4")
            self.assertEqual(raw_path.read_bytes(), fixture["raw_bytes"])
            for name in fixture["names"]:
                delivered = fixture["root"] / "out" / name
                self.assertEqual(delivered.read_bytes(), fixture["output_bytes"][name])
            self.assertEqual(len(probe.calls), 2)
            self.assertEqual(len(cloud.downloads), 3)

            # The second pass has no changed remote bytes: verify locally and
            # do not issue another download.  The state file must remain inode-stable.
            state_inode = state_path.stat().st_ino
            before = len(cloud.download_calls)
            report2 = instance.run_once()
            self.assertTrue(report2["all_complete"])
            self.assertEqual(len(cloud.download_calls), before)
            self.assertEqual(state_path.stat().st_ino, state_inode)
            self.assertEqual(report2["state_files_saved"], 0)
            self.assertEqual(report2["raw_backups"]["verified"], 1)
            self.assertEqual(report2["outputs_verified"], 2)

    def test_pending_and_missing_states_never_look_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            instance, cloud, _, fixture = self.scenario(
                root, status="rendering", state_overrides={"outputs": []})
            # Remove the state file from the snapshot to exercise a missing state too.
            snapshot = cloud.snapshot
            snapshot["states"][fixture["job_id"]] = {"missing": True}
            report = instance.run_once()
            self.assertFalse(report["all_complete"])
            self.assertEqual(report["complete_jobs"], 0)
            self.assertEqual(report["validated_names"], 0)
            self.assertEqual(report["pending_jobs"], [fixture["job_id"]])
            self.assertEqual(report["status_counts"], {"missing": 1})
            self.assertEqual(cloud.downloads, [])
            self.assertEqual(monitor.exit_status(report), 1)
            self.assertFalse((root / "out" / "clip.mp4").exists())

    def test_failed_state_is_reported_and_exits_one(self):
        with tempfile.TemporaryDirectory() as td:
            instance, _, _, fixture = self.scenario(
                Path(td), status="failed_render",
                state_overrides={"error": "CUDA context lost", "outputs": []})
            report = instance.run_once()
            self.assertEqual(len(report["failed_states"]), 1)
            failed = report["failed_states"][0]
            self.assertEqual(failed["job_id"], fixture["job_id"])
            self.assertEqual(failed["status"], "failed_render")
            self.assertIn("CUDA context lost", failed["error"])
            self.assertEqual(monitor.exit_status(report), 1)
            saved = json.loads((fixture["root"] / "out" / "monitor-report.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual(saved["failed_states"][0]["status"], "failed_render")

    def test_hash_failure_does_not_replace_existing_backup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            instance, cloud, _, fixture = self.scenario(root)
            output_path = root / "out" / "clip.mp4"
            output_path.parent.mkdir(parents=True)
            output_path.write_bytes(b"previous-good-evidence")
            raw_path = (root / "checkpoints" / "cases" / fixture["job_id"] /
                        fixture["fingerprint"][:16] / "raw.mp4")
            raw_path.parent.mkdir(parents=True)
            raw_path.write_bytes(b"previous-raw-evidence")
            remote_output = f"{fixture['remote_output']}/clip.mp4"
            remote_raw = (f"{fixture['remote_checkpoint']}/cases/{fixture['job_id']}/"
                          f"{fixture['fingerprint'][:16]}/raw.mp4")
            cloud.corrupt[remote_output] = b"wrong-output-bytes"
            cloud.corrupt[remote_raw] = b"wrong-raw-bytes"

            report = instance.run_once()
            self.assertFalse(report["all_complete"])
            self.assertEqual(report["validated_names"], 0)
            self.assertEqual(len(report["output_errors"]), 1)
            self.assertEqual(len(report["raw_errors"]), 1)
            self.assertEqual(output_path.read_bytes(), b"previous-good-evidence")
            self.assertEqual(raw_path.read_bytes(), b"previous-raw-evidence")
            self.assertEqual(monitor.exit_status(report), 1)
            self.assertEqual(list((root / "out").glob("*.part")), [])

    def test_expected_fps_is_configurable(self):
        """A 30 fps batch must validate when the monitor is told to expect 30."""
        values = {
            "width": 1080, "height": 1920, "duration": 5.0,
            "fps": 30.0, "frames": 150, "has_audio": True,
            "audio_start_time": 0.0, "audio_duration": 5.0,
        }
        overrides = {"frames": 150, "fps": 30}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            instance, cloud, _, fixture = self.scenario(root, state_overrides=overrides)
            instance.fps = 30.0
            instance.prober = FakeProber({}, values)
            report = instance.run_once()
            self.assertTrue(report["all_complete"], report.get("output_errors"))
            self.assertEqual(report["validated_names"], 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            instance, cloud, _, fixture = self.scenario(root, state_overrides=overrides)
            instance.fps = 30.0
            instance.prober = FakeProber({}, {**values, "fps": 16.0})
            report = instance.run_once()
            self.assertFalse(report["all_complete"])
            self.assertTrue(any("fps 16" in item["message"]
                                for item in report["output_errors"]))

    def test_each_media_contract_violation_is_rejected(self):
        variants = {
            "fps": {"fps": 15.0},
            "frames": {"frames": 80},
            "duration": {"duration": 5.2},
            "width": {"width": 720},
            "height": {"height": 1080},
            "audio": {"has_audio": False},
        }
        for label, override in variants.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                instance, cloud, _, fixture = self.scenario(root)
                digest = sha(fixture["output_bytes"]["clip.mp4"])
                probe_values = {
                    "width": 1080, "height": 1920, "duration": 5.0625,
                    "fps": 16.0, "frames": 81, "has_audio": True,
                    "audio_start_time": 0.0, "audio_duration": 5.0,
                }
                probe_values.update(override)
                cloud.snapshot = cloud.snapshot  # keep the snapshot callable/static contract
                # New prober instance is required because the existing one has defaults.
                instance.prober = FakeProber({digest: probe_values}, probe_values)
                report = instance.run_once()
                self.assertFalse(report["all_complete"], label)
                self.assertTrue(report["output_errors"], label)
                self.assertFalse((root / "out" / "clip.mp4").exists(), label)
                self.assertEqual(monitor.exit_status(report), 1, label)

    def test_complete_state_without_expected_output_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            instance, cloud, _, fixture = self.scenario(
                Path(td), state_overrides={"outputs": []})
            report = instance.run_once()
            self.assertFalse(report["all_complete"])
            self.assertEqual(report["complete_jobs"], 1)
            self.assertEqual(report["validated_names"], 0)
            self.assertTrue(report["output_errors"])
            self.assertNotIn(
                f"{fixture['remote_output']}/clip.mp4", cloud.downloads)

    def test_unsafe_manifest_names_are_rejected_before_any_cloud_call(self):
        for bad_name in ("../escape.mp4", "-option.mp4", "subdir/clip.mp4",
                         "back\\slash.mp4", "clip.safetensors"):
            with self.subTest(name=bad_name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                manifest = {
                    "schema_version": 1, "source_files": 1, "unique_videos": 1,
                    "source_root_at_preparation": str(root / "sources"),
                    "jobs": [{
                        "id": "a" * 16, "source": bad_name, "aliases": [],
                        "original": {"width": 1080, "height": 1920,
                                     "duration": 5.0, "has_audio": True},
                    }],
                }
                path = root / "manifest.json"
                path.write_text(json.dumps(manifest), encoding="utf-8")
                cloud = FakeCloud({"schema": 1, "states": {}, "report": {"missing": True}})
                with self.assertRaises(monitor.MonitorError):
                    monitor.Monitor(
                        session="recast-scail2",
                        remote_checkpoint="/content/recast-checkpoints",
                        remote_output="/content/recast-output",
                        local_output=root / "out",
                        local_checkpoint=root / "checkpoints",
                        manifest_path=path,
                        report_path=root / "out" / "monitor-report.json",
                        runner=cloud, prober=FakeProber(),
                    )
                self.assertEqual(cloud.commands, [])

    def test_state_job_identity_mismatch_is_structural_error(self):
        with tempfile.TemporaryDirectory() as td:
            instance, cloud, _, _ = self.scenario(
                Path(td), state_overrides={"job_id": "f" * 16})
            report = instance.run_once()
            self.assertFalse(report["all_complete"])
            self.assertTrue(report["structural_errors"])
            self.assertEqual(monitor.exit_status(report), 1)
            self.assertEqual(cloud.downloads, [])

    def test_only_manifest_expected_output_names_are_downloaded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            instance, cloud, _, fixture = self.scenario(
                root, state_overrides={"outputs": [
                    {"name": "clip.mp4", "sha256": sha(b"video:clip.mp4")},
                    {"name": "../evil.mp4", "sha256": "c" * 64},
                ]})
            # The extra output exists remotely but must never be requested.
            cloud.files[f"{fixture['remote_output']}/../evil.mp4"] = b"evil"
            report = instance.run_once()
            self.assertTrue(report["all_complete"])
            self.assertFalse(any("evil" in remote for remote in cloud.downloads))
            self.assertFalse((root / "evil.mp4").exists())
            self.assertFalse((root / "out" / ".." / "evil.mp4").exists())

    def test_cli_commands_are_read_only_and_use_the_exact_ssh_shape(self):
        with tempfile.TemporaryDirectory() as td:
            instance, cloud, _, fixture = self.scenario(Path(td))
            instance.run_once()
            ssh = [argv for argv in cloud.commands if "ssh" in argv]
            downloads = [argv for argv in cloud.commands if "download" in argv]
            self.assertEqual(len(ssh), 1)
            self.assertEqual(ssh[0][:7], ["colab", "--auth", "adc", "ssh", "-s",
                                          "recast-scail2", "--"])
            self.assertEqual(ssh[0][7:9], ["python3", "-c"])
            snapshot_script = ssh[0][9]
            compile(snapshot_script, "<remote-snapshot>", "exec")
            self.assertIn(fixture["job_id"], snapshot_script)
            self.assertIn("/content/recast-checkpoints", snapshot_script)
            self.assertIn("/content/recast-output", snapshot_script)
            self.assertNotIn("recast-cache", snapshot_script)
            self.assertNotIn("safetensors", snapshot_script)
            for argv in cloud.commands:
                joined = " ".join(argv)
                self.assertEqual(argv[:3], ["colab", "--auth", "adc"])
                for forbidden in (" stop", " start", " restart", " delete", " rm "):
                    self.assertNotIn(forbidden, joined)
            for argv in downloads:
                self.assertEqual(argv[:5], ["colab", "--auth", "adc", "download", "-s"])
                self.assertEqual(argv[5], "recast-scail2")
                self.assertTrue(argv[6].startswith("/content/recast-"))
                self.assertTrue(argv[6].endswith(".mp4"))

    def test_ffprobe_parser_returns_the_contract_fields(self):
        payload = {
            "streams": [
                {"codec_type": "video", "width": 1080, "height": 1920,
                 "avg_frame_rate": "16/1", "nb_read_frames": "81",
                 "duration": "5.0625"},
                {"codec_type": "audio", "codec_name": "aac",
                 "start_time": "0.000000", "duration": "5.041000"},
            ],
            "format": {"duration": "5.0625"},
        }
        argv = ["ffprobe"]
        with mock.patch.object(monitor.subprocess, "run",
                               return_value=completed(argv, stdout=json.dumps(payload))):
            info = monitor.probe_video(Path("clip.mp4"))
        self.assertEqual(info, {
            "width": 1080, "height": 1920, "duration": 5.0625,
            "fps": 16.0, "frames": 81, "has_audio": True,
            "audio_start_time": 0.0, "audio_duration": 5.041,
        })

    def test_manifest_source_root_and_local_evidence_paths_must_not_overlap(self):
        cases = {
            "output_inside_source": {"local_output": "SOURCE/renders"},
            "source_inside_output": {"local_output": "ROOT"},
            "checkpoint_inside_source": {"local_checkpoint": "SOURCE/checkpoints"},
            "source_inside_checkpoint": {"local_checkpoint": "ROOT"},
            "report_inside_source": {"report_path": "SOURCE/monitor-report.json"},
            "source_inside_report": {"report_path": "ROOT"},
        }
        for label, overrides in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _, cloud, probe, fixture = self.scenario(root)
                source = fixture["source_root"]
                values = {
                    "local_output": root / "out",
                    "local_checkpoint": root / "checkpoints",
                    "report_path": root / "out" / "monitor-report.json",
                }
                for key, value in overrides.items():
                    if isinstance(value, str):
                        value = (source if value.startswith("SOURCE") else root) / (
                            value.split("/", 1)[1] if "/" in value else "")
                    values[key] = value
                with self.assertRaisesRegex(monitor.MonitorError, "overlaps source tree"):
                    monitor.Monitor(
                        session="recast-scail2",
                        remote_checkpoint="/content/recast-checkpoints",
                        remote_output="/content/recast-output",
                        manifest_path=root / "manifest.json",
                        runner=cloud,
                        prober=probe,
                        **values,
                    )
                self.assertEqual(cloud.commands, [])

    def test_source_overlap_check_resolves_symlinks_before_ssh(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, cloud, probe, fixture = self.scenario(root)
            link = root / "linked-source"
            link.symlink_to(fixture["source_root"], target_is_directory=True)
            with self.assertRaisesRegex(monitor.MonitorError, "overlaps source tree"):
                monitor.Monitor(
                    session="recast-scail2",
                    remote_checkpoint="/content/recast-checkpoints",
                    remote_output="/content/recast-output",
                    local_output=link / "renders",
                    local_checkpoint=root / "checkpoints",
                    manifest_path=root / "manifest.json",
                    report_path=root / "out" / "monitor-report.json",
                    runner=cloud,
                    prober=probe,
                )
            self.assertEqual(cloud.commands, [])

    def test_default_local_evidence_is_safe_for_the_repository_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.scenario(root)
            cloud = FakeCloud({"schema": 1, "states": {}, "report": {"missing": True}})
            instance = monitor.Monitor(
                manifest_path=root / "manifest.json",
                local_output=root / "output" / "scail2",
                runner=cloud,
                prober=FakeProber(),
            )
            source = instance.expectations.source_root_at_preparation
            for path in (instance.local_output, instance.local_checkpoint,
                         instance.report_path):
                self.assertFalse(monitor._overlaps(path, source))
            self.assertEqual(instance.local_checkpoint,
                             (root / "output" / "scail2").resolve() / "checkpoints")
            self.assertEqual(cloud.commands, [])

    def test_manifest_requires_source_root_at_preparation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.scenario(root)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest.pop("source_root_at_preparation")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(monitor.MonitorError,
                                        "source_root_at_preparation"):
                monitor.load_manifest(path)

    def test_local_checkpoint_defaults_below_custom_local_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, cloud, probe, _ = self.scenario(root)
            local_output = root / "custom-output"
            instance = monitor.Monitor(
                session="recast-scail2",
                remote_checkpoint="/content/recast-checkpoints",
                remote_output="/content/recast-output",
                local_output=local_output,
                manifest_path=root / "manifest.json",
                runner=cloud,
                prober=probe,
            )
            self.assertEqual(instance.local_checkpoint,
                             (local_output / "checkpoints").resolve())
            self.assertEqual(instance.report_path,
                             (local_output / "monitor-report.json").resolve())
            self.assertIsNone(monitor.build_parser().parse_args([]).local_checkpoint)
            self.assertEqual(cloud.commands, [])

    def test_complete_output_cannot_hide_a_raw_backup_failure(self):
        variants = {
            "remote_raw_hash_mismatch": (None, True),
            "complete_state_without_raw_sha": ({"raw_sha256": None}, False),
        }
        for label, (overrides, corrupt) in variants.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                instance, cloud, _, fixture = self.scenario(
                    Path(td), state_overrides=overrides)
                if corrupt:
                    remote_raw = (
                        f"{fixture['remote_checkpoint']}/cases/{fixture['job_id']}/"
                        f"{fixture['fingerprint'][:16]}/raw.mp4")
                    cloud.corrupt[remote_raw] = b"wrong-raw-bytes"
                report = instance.run_once()
                self.assertEqual(report["complete_jobs"], 1)
                self.assertEqual(report["validated_names"], 1)
                self.assertTrue(report["raw_errors"])
                self.assertFalse(report["all_complete"])
                self.assertEqual(monitor.exit_status(report), 1)

    def test_audio_timing_mismatches_are_rejected_when_source_values_are_known(self):
        variants = {
            "start": {"audio_start_time": 0.25},
            "duration": {"audio_duration": 5.25},
        }
        for label, override in variants.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                instance, _, _, fixture = self.scenario(root)
                digest = sha(fixture["output_bytes"]["clip.mp4"])
                values = {
                    "width": 1080, "height": 1920, "duration": 5.0625,
                    "fps": 16.0, "frames": 81, "has_audio": True,
                    "audio_start_time": 0.0, "audio_duration": 5.0,
                }
                values.update(override)
                instance.prober = FakeProber({digest: values}, values)
                report = instance.run_once()
                self.assertFalse(report["all_complete"], label)
                self.assertTrue(report["output_errors"], label)
                self.assertIn("audio", report["output_errors"][0]["message"].lower())
                self.assertFalse((root / "out" / "clip.mp4").exists(), label)

    def test_audio_duration_is_clipped_to_the_generated_video_length(self):
        with tempfile.TemporaryDirectory() as td:
            instance, _, _, _ = self.scenario(Path(td))
            instance.prober = lambda _path: {
                "width": 1080, "height": 1920, "duration": 2.0,
                "fps": 16.0, "frames": 32, "has_audio": True,
                "audio_start_time": 0.0, "audio_duration": 1.984,
            }
            original = {
                "width": 1080, "height": 1920, "duration": 2.0,
                "has_audio": True, "audio_start_time": 0.0,
                "audio_duration": 3.2,
            }
            info = instance._validate_media(
                Path("clip.mp4"), 32, original, label="clipped audio")
            self.assertEqual(info["audio_duration"], 1.984)

    def test_main_exit_codes_for_complete_pending_and_failed_reports(self):
        base = {
            "complete_jobs": 1, "expected_jobs": 1, "validated_names": 1,
            "expected_names": 1, "pending_jobs": [],
            "raw_backups": {"verified": 1, "downloaded": 0, "failed": 0},
            "output_errors": [], "raw_errors": [], "structural_errors": [],
            "failed_states": [], "all_complete": True,
        }
        class FakeMonitor:
            report_path = Path("/tmp/monitor-report.json")
            def __init__(self, report):
                self.report = dict(report)
                self.next_report = self.report
            def run_once(self):
                return self.next_report
        cases = [
            (dict(base), 0),
            (dict(base, all_complete=False, complete_jobs=0, validated_names=0,
                  pending_jobs=["a" * 16]), 1),
            (dict(base, all_complete=False, failed_states=[{
                "job_id": "a" * 16, "status": "failed_render", "error": "boom"}]), 1),
        ]
        for report, expected in cases:
            with self.subTest(expected=expected):
                fake = FakeMonitor(report)
                with mock.patch.object(monitor, "Monitor", return_value=fake):
                    self.assertEqual(monitor.main(["--once"]), expected)

    def test_continuous_mode_does_not_wait_when_no_jobs_are_pending(self):
        base = {
            "complete_jobs": 1, "expected_jobs": 1, "validated_names": 1,
            "expected_names": 1, "pending_jobs": [], "outputs_verified": 1,
            "outputs_downloaded": 0,
            "raw_backups": {"verified": 1, "downloaded": 0, "failed": 0},
            "output_errors": [], "raw_errors": [], "structural_errors": [],
            "failed_states": [], "all_complete": False,
        }
        class FakeMonitor:
            report_path = Path("/tmp/monitor-report.json")
            def __init__(self, report):
                self.report = report
            def run_once(self):
                return self.report
        cases = {
            "output": {"output_errors": [{"job_id": "a" * 16,
                                          "message": "bad frames"}]},
            "raw": {"raw_errors": [{"job_id": "a" * 16,
                                    "message": "bad raw hash"}]},
        }
        for label, errors in cases.items():
            with self.subTest(label=label):
                report = dict(base)
                report.update(errors)
                fake = FakeMonitor(report)
                with mock.patch.object(monitor, "Monitor", return_value=fake), \
                     mock.patch.object(monitor.time, "sleep",
                                       side_effect=AssertionError("must not sleep")):
                    self.assertEqual(monitor.main([]), 1)


if __name__ == "__main__":
    unittest.main()
