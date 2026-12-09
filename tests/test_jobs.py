import json
from pathlib import Path
import tempfile
import unittest

from recast_kit.config import RenderSettings
from recast_kit.jobs import (
    DEFAULT_CHARACTER,
    atomic_json,
    job_fingerprint,
    load_character_profile,
    make_job,
    resolve_source,
)

DEMO_PROFILE = Path(__file__).resolve().parents[1] / 'examples' / 'demo-character.json'


class JobTests(unittest.TestCase):
    def test_invalid_temporal_settings_rejected_before_model_load(self):
        for values in ({'fps': 0}, {'segment_len': 80}, {'overlap': 4}, {'steps': 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                RenderSettings(**values)

    def test_default_character_builds_deterministic_job(self):
        source = {'name': 'clip_01.mp4', 'sha256': 'a' * 64,
                  'aliases': [], 'probe': {'width': 576, 'height': 1024, 'duration': 9.86}}
        job = make_job(source)
        self.assertEqual(job['reference'], DEFAULT_CHARACTER['default_reference'])
        self.assertEqual(job['target'], [512, 896])
        self.assertIn(DEFAULT_CHARACTER['identity'], job['prompt'])

    def test_character_profile_selects_scene_override_and_full_body_reference(self):
        profile = load_character_profile(DEMO_PROFILE)
        stairs = make_job({
            'name': 'clip_02_stairs.mp4', 'sha256': 'b' * 64, 'aliases': [],
            'probe': {'width': 576, 'height': 1024, 'duration': 9.86},
        }, character=profile)
        self.assertEqual(stairs['reference'], 'nova-full-body.png')
        self.assertIn('indoor staircase', stairs['prompt'])
        self.assertIn('anatomically complete and grounded', stairs['prompt'])

        closeup = make_job({
            'name': 'clip_01_closeup.mp4', 'sha256': 'c' * 64, 'aliases': [],
            'probe': {'width': 576, 'height': 1024, 'duration': 5.0},
        }, character=profile)
        self.assertEqual(closeup['reference'], 'nova-closeup-pose-matched.png')
        self.assertIn('indoor close-up', closeup['prompt'])

        generic = make_job({
            'name': 'clip_99_other.mp4', 'sha256': 'd' * 64, 'aliases': [],
            'probe': {'width': 576, 'height': 1024, 'duration': 5.0},
        }, character=profile)
        self.assertEqual(generic['reference'], 'nova-upper-body.png')
        self.assertIn(profile['default_scene'], generic['prompt'])

    def test_invalid_character_profile_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.json'
            bad.write_text(json.dumps({'name': '   '}), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_character_profile(bad)

    def test_prompt_or_reference_change_invalidates_resume_fingerprint(self):
        job = {'id': 'example', 'sha256': 'a' * 64, 'prompt': 'one', 'reference': 'ref.png', 'target': [512, 896]}
        one = job_fingerprint(job, RenderSettings(), 'reference-hash')
        two = job_fingerprint(dict(job, prompt='two'), RenderSettings(), 'reference-hash')
        three = job_fingerprint(job, RenderSettings(), 'different-reference')
        self.assertNotEqual(one, two)
        self.assertNotEqual(one, three)

    def test_source_cannot_escape_uploaded_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                resolve_source(Path(tmp), {'source': '../private.mp4'})

    def test_atomic_json_replaces_previous_valid_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'state.json'
            atomic_json(p, {'status': 'running'})
            atomic_json(p, {'status': 'complete', 'frames': 159})
            self.assertEqual(json.loads(p.read_text()), {'status': 'complete', 'frames': 159})
            self.assertEqual(list(Path(tmp).glob('*.tmp')), [])


class ResumeFingerprintTests(unittest.TestCase):
    def test_source_and_sorted_aliases_invalidate_resume(self):
        job = {'id': 'example', 'source': 'primary.mp4',
               'aliases': ['alias-b.mp4', 'alias-a.mp4'],
               'sha256': 'a' * 64, 'prompt': 'one', 'reference': 'ref.png',
               'target': [512, 896]}
        base = job_fingerprint(job, RenderSettings(), 'reference-hash')
        self.assertEqual(
            base,
            job_fingerprint(dict(job, aliases=['alias-a.mp4', 'alias-b.mp4']),
                            RenderSettings(), 'reference-hash'),
            'alias input order must not change the resume fingerprint',
        )
        self.assertNotEqual(
            base,
            job_fingerprint(dict(job, source='renamed.mp4'),
                            RenderSettings(), 'reference-hash'),
            'a source filename change must invalidate resume',
        )
        self.assertNotEqual(
            base,
            job_fingerprint(dict(job, aliases=['alias-a.mp4']),
                            RenderSettings(), 'reference-hash'),
            'an alias removal must invalidate resume',
        )
        self.assertNotEqual(
            base,
            job_fingerprint(dict(job, aliases=['alias-a.mp4', 'alias-c.mp4']),
                            RenderSettings(), 'reference-hash'),
            'an alias change must invalidate resume',
        )


if __name__ == '__main__':
    unittest.main()
