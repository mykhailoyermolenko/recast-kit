import numpy as np
import pytest

from recast_kit import pipeline_v2 as v2
from recast_kit.finish_v2 import composite_frame


def test_shadow_darkens_plate_without_pulling_in_generated_background():
    source = np.full((2, 3, 3), 180, dtype=np.uint8)
    generated = np.full_like(source, 250)
    alpha = np.zeros((2, 3), dtype=np.float32)
    alpha[0, 0] = 1
    shadow = np.zeros_like(alpha)
    shadow[0, 1:] = .5
    occlusion = np.zeros_like(alpha, dtype=bool)
    occlusion[0, 2] = True
    result = composite_frame(source, generated, alpha, alpha.astype(bool),
                             occlusion=occlusion, shadow=shadow,
                             foreground_gain=(.5, .5, .5))
    assert 175 < result[0, 0, 0] < 200
    assert 120 < result[0, 1, 0] < 140
    assert np.array_equal(result[0, 2], source[0, 2])
    assert np.array_equal(result[1], source[1])


def test_shadow_does_not_cover_an_exposed_actor():
    rgb = np.full((1, 1, 3), 120, dtype=np.uint8)
    alpha = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match='subject is exposed'):
        composite_frame(rgb, rgb, alpha, np.ones_like(alpha, dtype=bool),
                        shadow=np.ones_like(alpha))


def test_adaptive_uses_two_windows_for_a_nearly_empty_stairs_tail():
    profile = {**v2.PROFILES['fast'], 'overlap': 5, 'adaptive_windows': True}
    picked = v2.select_window_length(158, profile)
    assert picked == 85
    assert len(v2.windows(158, picked, 5)) == 2
    assert v2.select_window_length(46, profile) == 49
    assert v2.select_window_length(46, v2.PROFILES['fast']) == 81


def test_studio_evidence_counts_abstentions_and_rejects_regressions():
    from recast_kit.studio import studio_score

    pilot_jobs = ('hard-0', 'hard-1', 'hard-2', 'hard-3')
    jobs = list(pilot_jobs) + [f'other-{i}' for i in range(10)]
    manifest = {'pilot_jobs': list(pilot_jobs),
                'jobs': [{'id': job, 'aliases': ['alias.mp4'] if job == jobs[0] else []}
                         for job in jobs]}
    rows = {}
    for job in jobs:
        rows[job] = {'candidate_sha256': 'a' * 64, 'baseline_sha256': 'b' * 64,
                     'alias_sha256': ['a' * 64] if job == jobs[0] else [],
                     'reviews': [{'reviewer': f'r{i}', 'baseline_preference': 'candidate',
                                  'challenger_preference': 'candidate', 'candidate_score': 4,
                                  'baseline_score': 3, 'severe_defects': []} for i in range(3)]}
        if job in pilot_jobs:
            rows[job]['challenger_sha256'] = 'c' * 64
        else:
            for review in rows[job]['reviews']:
                review.pop('challenger_preference')
    evidence = {'jobs': rows,
                'throughput': {'gpu': 'A100 80 GB', 'uncached_billed_seconds': 120,
                               'candidate_billed_seconds': 75, 'accepted_seconds': 10,
                               'job_ids': [jobs[0]]},
                'resume': {'previous_runtime': 'one', 'new_runtime': 'two',
                           'verified_reused_windows': 1, 'first_rendered_window': 1}}
    assert studio_score(manifest, evidence)['passes']
    rows[jobs[0]]['reviews'][1]['severe_defects'] = ['identity swap']
    assert studio_score(manifest, evidence)['gates']['no_severe_defects'] is False
    rows[jobs[0]]['reviews'][2]['reviewer'] = 'r0'
    with pytest.raises(ValueError, match='three distinct'):
        studio_score(manifest, evidence)


def test_short_pilot_preserves_reproducible_stage_profiles():
    from recast_kit.studio import pilot_manifest

    job = {'id': 'clip', 'source': 'hair.mp4', 'sha256': '1' * 64,
           'aliases': [], 'target': [768, 1344], 'reference': 'subject.png',
           'prompt': 'Subject reaches for their hair.', 'original': {'duration': 49 / 16}}
    manifest = pilot_manifest(job, 'hero')
    assert manifest['profiles']['studio-hero']['stack'] == ['relight']
    assert manifest['profiles']['studio-hero']['segment_len'] == 49
    assert manifest['jobs'][0]['finish'] == 'flow'
    assert manifest['jobs'][0]['profile'] == 'studio-hero'


def test_adaptive_tail_keeps_committed_window_positions_and_real_frames():
    profile = {**v2.PROFILES['fast'], 'adaptive_windows': True}
    plan = v2.planned_windows(173, profile)
    assert [(w.start, w.end, w.discard) for w in plan] == [
        (0, 81, 0), (72, 153, 9), (144, 193, 9)]
    assert plan[-1].end >= 173
    assert len(plan) == len(v2.windows(173, 81, 9))


def test_conditioning_cache_is_bounded_and_reuses_exact_keys():
    from recast_kit.engine_v2 import ConditioningCache

    class Value:
        def cpu(self):
            return self

        def to(self, device):
            assert device == 'gpu'
            return self

    cache = ConditioningCache(limit=1)
    first = cache.get('clip', 'ref-a', 'gpu', Value)
    assert cache.get('clip', 'ref-a', 'gpu', lambda: None) is first
    cache.get('clip', 'ref-b', 'gpu', Value)
    assert cache.get('clip', 'ref-a', 'gpu', Value) is not first


def test_matte_at_delivery_uses_same_timeline_and_model_foreground(tmp_path, monkeypatch):
    from recast_kit import finish_v2

    source, raw, out = [tmp_path / name for name in ('source.mp4', 'raw.mkv', 'out.mp4')]

    def probe(path):
        native = path == raw
        return {'duration': 1, 'frames': 16 if native else 30,
                'fps': 16 if native else 30, 'width': 96, 'height': 64}

    def adapter(command, **args):
        assert args['input_fps'] == 30 and args['frames'] == 30
        assert args['input'].name == 'timed.mkv'
        assert args['foreground'].name == 'foreground.mkv'

    def composite(foreground, alpha, input_path, *args):
        assert foreground.name == 'foreground.mkv'
        assert alpha.name == 'alpha.mkv'
        assert input_path == source

    monkeypatch.setattr(finish_v2, 'probe_video', probe)
    monkeypatch.setattr(finish_v2, '_retime', lambda *a: None)
    monkeypatch.setattr(finish_v2, '_run_adapter', adapter)
    monkeypatch.setattr(finish_v2, '_compose', composite)
    monkeypatch.setattr(finish_v2, 'mux_output', lambda *a, **kw: kw)
    result = finish_v2.finish_candidate(
        raw, source, {'fps': 16, 'frames': 16},
        {'mode': 'matte', 'interpolation': 'flow', 'matte_command': ['test'], 'matte_seed': 'seed',
         'matte_at_delivery': True, 'matte_emits_foreground': True}, out)
    assert result == {'crop_padding': False}


def test_production_estimate_checks_hard_cap_with_reserve():
    from recast_kit.studio import size_production

    routes = [{'windows': [2, 3], 'cold_seconds': 100, 'warm_window_seconds': 600,
               'finish_seconds': 100, 'retry_seconds': 300, 'resume_seconds': 0}]
    result = size_production(routes, 8.88, 10)
    assert result['fits'] is False
    assert result['gpu_hours'] == 1
    assert result['cu_with_reserve'] == pytest.approx(10.656)
