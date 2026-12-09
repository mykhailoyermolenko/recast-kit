from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from recast_kit.masks import reference_inputs, semantic_frame, union_alpha, write_rgb_video, read_rgb_video


class MaskTests(unittest.TestCase):
    def test_driving_background_white_reference_background_black_same_subject_blue(self):
        fg = np.array([[True, False], [False, True]])
        driving = semantic_frame(fg, reference=False)
        reference = semantic_frame(fg, reference=True)
        self.assertEqual(driving[0, 1].tolist(), [255, 255, 255])
        self.assertEqual(reference[0, 1].tolist(), [0, 0, 0])
        self.assertEqual(driving[0, 0].tolist(), [0, 0, 255])
        self.assertEqual(reference[0, 0].tolist(), [0, 0, 255])

    def test_transparent_reference_letterboxes_without_cropping_clothes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            im = Image.new('RGBA', (100, 200), (200, 100, 50, 0))
            for y in range(10, 190):
                for x in range(10, 90):
                    im.putpixel((x, y), (200, 100, 50, 255))
            im.save(p / 'ref.png')
            reference_inputs(p / 'ref.png', p / 'out', (128, 128))
            rgb = np.asarray(Image.open(p / 'out/ref.png'))
            mask = np.asarray(Image.open(p / 'out/ref_mask.png'))
            self.assertEqual(rgb.shape, (128, 128, 3))
            self.assertTrue(np.array_equal(mask[64, 64], [0, 0, 255]))
            self.assertTrue(np.array_equal(mask[64, 0], [0, 0, 0]))
            self.assertTrue(np.array_equal(rgb[0, 0], [0, 0, 0]))

    def test_union_keeps_both_clothing_silhouettes_and_excludes_explicit_occlusion(self):
        source = np.zeros((8, 8), dtype=bool); source[2:5, 2:4] = True
        generated = np.zeros_like(source); generated[2:6, 3:6] = True
        occlusion = np.zeros_like(source); occlusion[3, 3] = True
        alpha = union_alpha(source, generated, occlusion=occlusion, feather=0, expand=0)
        self.assertEqual(float(alpha[2, 2]), 1.)
        self.assertEqual(float(alpha[5, 5]), 1.)
        self.assertEqual(float(alpha[0, 0]), 0.)
        self.assertEqual(float(alpha[3, 3]), 0.)

    def test_rgb_mask_video_round_trips_without_palette_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mask video.mp4'
            a = np.full((32, 32, 3), 255, dtype=np.uint8); a[:, :16] = [0, 0, 255]
            write_rgb_video(p, [a, a], 32, 32, fps=16)
            frames = list(read_rgb_video(p, 32, 32))
            self.assertEqual(len(frames), 2)
            self.assertTrue(np.array_equal(frames[1], a))

    def test_source_reader_resamples_timestamps_without_reencoding_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'source.mp4'
            a = np.full((32, 32, 3), 120, dtype=np.uint8)
            write_rgb_video(p, [a, a], 32, 32, fps=8)
            frames = list(read_rgb_video(p, 32, 32, fps=16))
            self.assertEqual(len(frames), 4)

    @staticmethod
    def _fake_decord_bridge(initial='torch'):
        decord = ModuleType('decord')
        decord.__path__ = []
        bridge = ModuleType('decord.bridge')
        bridge.current = initial

        class BridgeScope:
            def __init__(self, bridge_type):
                self._type = bridge_type
                self._previous = None

            def __enter__(self):
                self._previous = bridge.current
                bridge.current = self._type
                return self

            def __exit__(self, exc_type, exc, traceback):
                if self._previous != self._type:
                    bridge.current = self._previous
                return False

        bridge._BridgeScope = BridgeScope
        decord.bridge = bridge
        return decord, bridge

    @staticmethod
    def _tracker_with_extract(extract):
        from recast_kit.masks import SamTracker

        tracker = object.__new__(SamTracker)
        tracker._extract = extract
        tracker.predictor = object()
        return tracker

    def test_segment_uses_native_bridge_inside_extract_and_restores_prior_torch(self):
        decord, bridge = self._fake_decord_bridge('torch')
        observed = []

        def extract(*args, **kwargs):
            observed.append(bridge.current)
            mask = np.zeros((2, 4, 4), dtype=bool)
            mask[:, 1:3, 1:3] = True
            return [mask], None

        tracker = self._tracker_with_extract(extract)
        with mock.patch.dict(sys.modules, {'decord': decord, 'decord.bridge': bridge}):
            result = tracker.segment(Path('mask input.mp4'))

        self.assertEqual(observed, ['native'])
        self.assertEqual(bridge.current, 'torch')
        self.assertEqual(result.shape, (2, 4, 4))
        self.assertTrue(result[:, 1:3, 1:3].all())
        self.assertFalse(result[:, 0, 0].any())

    def test_segment_restores_prior_torch_bridge_when_extract_raises(self):
        decord, bridge = self._fake_decord_bridge('torch')

        def extract(*args, **kwargs):
            self.assertEqual(bridge.current, 'native')
            raise RuntimeError('synthetic mask extraction failure')

        tracker = self._tracker_with_extract(extract)
        with mock.patch.dict(sys.modules, {'decord': decord, 'decord.bridge': bridge}):
            with self.assertRaisesRegex(RuntimeError, 'synthetic mask extraction failure'):
                tracker.segment(Path('mask input.mp4'))

        self.assertEqual(bridge.current, 'torch')

    def test_importing_masks_does_not_eagerly_import_decord(self):
        import os
        project_root = Path(__file__).resolve().parents[1]
        env = {**os.environ, 'PYTHONPATH': str(project_root / 'src')}
        code = "import sys; import recast_kit.masks; assert 'decord' not in sys.modules, 'eager decord import'"
        result = subprocess.run(
            [sys.executable, '-c', code], cwd=project_root, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
