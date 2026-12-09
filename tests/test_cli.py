import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock
import zipfile

from recast_kit.cli import benchmark_inputs, safe_extract


class ArchiveTests(unittest.TestCase):
    def test_input_bundle_cannot_write_outside_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            z = Path(tmp) / 'bad.zip'
            with zipfile.ZipFile(z, 'w') as archive:
                archive.writestr('../escape.txt', 'bad')
            with self.assertRaises(ValueError):
                safe_extract(z, Path(tmp) / 'project')
            self.assertFalse((Path(tmp) / 'escape.txt').exists())

    def test_valid_bundle_extracts_nested_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            z = Path(tmp) / 'good.zip'
            with zipfile.ZipFile(z, 'w') as archive:
                archive.writestr('inputs/source with spaces.mp4', 'content')
            target = Path(tmp) / 'project'
            safe_extract(z, target)
            self.assertEqual((target / 'inputs/source with spaces.mp4').read_text(), 'content')


class BenchmarkInputsTests(unittest.TestCase):
    def test_benchmark_inputs_extracts_requested_jobs_and_frame_count(self):
        keys = ('clip_01_closeup', 'clip_02_stairs', 'clip_03_hair', 'clip_04_reclining')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({
                'schema_version': 1,
                'jobs': [{'id': f'job-{i}', 'source': key + '.mp4'} for i, key in enumerate(keys)],
            }), encoding='utf-8')
            args = SimpleNamespace(
                manifest=manifest,
                source=root / 'sources',
                destination=root / 'benchmark',
                job=['job-0', 'job-3'],
                frames=81,
                fps=16,
                count=3,
                character=None,
            )
            sentinel = object()
            with mock.patch('recast_kit.cli.subprocess.run') as run, \
                 mock.patch('recast_kit.cli.inventory', return_value=sentinel) as inventory:
                result = benchmark_inputs(args)

        self.assertIs(result, sentinel)
        self.assertEqual(run.call_count, 2)
        commands = {Path(call.args[0][call.args[0].index('-i') + 1]).name: call.args[0]
                    for call in run.call_args_list}
        self.assertEqual(set(commands), {'clip_01_closeup.mp4', 'clip_04_reclining.mp4'})
        for command in commands.values():
            self.assertNotIn('-ss', command)
            self.assertEqual(command[command.index('-t') + 1], '5.0625')
        self.assertEqual(inventory.call_count, 1)


if __name__ == '__main__':
    unittest.main()
