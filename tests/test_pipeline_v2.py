import json
from pathlib import Path

import pytest

from recast_kit import pipeline_v2 as v2


def job_fixture():
    return {
        'id': 'clip', 'source': 'clip.mp4', 'sha256': '1' * 64,
        'aliases': ['alias.mp4'], 'target': [768, 1344],
        'reference': 'subject.png', 'prompt': 'Subject walks.',
        'original': {'duration': 10.4},
    }


def test_manifest_freezes_aliases_and_separates_render_from_delivery():
    original = {'schema_version': 1, 'jobs': [job_fixture()]}
    manifest = v2.upgrade_manifest(original)
    assert original['schema_version'] == 1
    assert manifest['jobs'][0]['aliases'] == ['alias.mp4']
    assert manifest['profiles']['fast']['render_fps'] == 16
    assert manifest['profiles']['native30']['delivery_fps'] == 30
    assert manifest['profiles']['hero']['guidance'] == 4
    v2.validate_v2(manifest)


def test_jobs_skip_a_full_overlap_and_seed_is_window_specific():
    windows = v2.windows(173, 81, 9)
    assert [(w.start, w.end, w.discard) for w in windows] == [
        (0, 81, 0), (72, 153, 9), (144, 225, 9),
    ]
    assert v2.window_seed(12345, 0) == 12345
    assert v2.window_seed(12345, 1) == v2.window_seed(12345, 1)
    assert v2.window_seed(12345, 1) != v2.window_seed(12345, 2)


def test_finishing_and_alias_edits_do_not_invalidate_render_keys():
    job = v2.upgrade_manifest({'schema_version': 1, 'jobs': [job_fixture()]})['jobs'][0]
    profile = v2.PROFILES['fast']
    generation = {'base': 'pinned', 'adapter': 'pinned'}
    before = v2.stage_keys(job, profile, {'reference': 'abc'}, generation, {'mode': 'raw'})
    job['aliases'] = ['renamed.mp4']
    after = v2.stage_keys(job, profile, {'reference': 'abc'}, generation, {'mode': 'matte'})
    assert before['prepare'] == after['prepare']
    assert before['render'] == after['render']
    assert before['finish'] != after['finish']
    assert before['delivery'] != after['delivery']
    changed_prompt = v2.stage_keys({**job, 'prompt': 'Subject sits.'}, profile, {'reference': 'abc'}, generation, {'mode': 'raw'})
    assert changed_prompt['prepare'] != before['prepare']


def test_corrupt_window_restarts_at_first_bad_record(tmp_path):
    journal = v2.WindowJournal(tmp_path / 'durable', 'lineage')
    for index in range(3):
        video = tmp_path / 'frames'
        anchor = tmp_path / 'anchor'
        video.write_text(str(index))
        anchor.write_text('anchor' + str(index))
        journal.commit(index, video, anchor)
    assert len(journal.prefix(3)) == 3
    journal.paths(1)[1].write_text('corrupt')
    assert len(journal.prefix(3)) == 1
    video.write_text('new frames')
    anchor.write_text('new anchor')
    journal.commit(1, video, anchor)
    assert len(journal.prefix(3)) == 2


def test_reviewed_rejection_consumes_at_most_one_seed_retry_and_one_alternate():
    past = [{'profile': 'fast', 'seed': 12345, 'review': 'reject_generation'}]
    assert v2.next_attempt(past, 'fast', 'hero') == ('fast', v2.window_seed(12345, 1))
    past.append({'profile': 'fast', 'seed': 2, 'review': 'reject_generation'})
    assert v2.next_attempt(past, 'fast', 'hero') == ('hero', 12345)
    past.append({'profile': 'hero', 'seed': 12345, 'review': 'reject_generation'})
    assert v2.next_attempt(past, 'fast', 'hero') is None
    assert v2.next_attempt([{'review': 'reject_matte'}], 'fast', 'hero') is None


def test_cli_builds_v2_manifest_with_control_job_selection(tmp_path):
    from recast_kit.cli import main
    source = tmp_path / 'v1.json'
    source.write_text(json.dumps({'schema_version': 1, 'jobs': [job_fixture()]}))
    output = tmp_path / 'v2.json'
    assert main(['modernize', 'manifest', '--from', str(source), '--output', str(output),
                 '--job', 'clip', '--profile', 'hero']) == 0
    assert json.loads(output.read_text())['jobs'][0]['profile'] == 'hero'


def test_pinned_sampler_instrumentation_compiles_and_keeps_scheduler():
    import ast

    from recast_kit.engine_v2 import instrument_sampler
    pinned = Path(__file__).resolve().parents[1] / 'tests/fixtures/upstream-scail.py'
    tree = ast.parse(pinned.read_text())
    pipeline = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SCAIL2Pipeline')
    method = next(node for node in pipeline.body if isinstance(node, ast.FunctionDef) and node.name == 'generate')
    source = ast.get_source_segment(pinned.read_text(), method)
    result = instrument_sampler(source)
    compile(result, 'sampler', 'exec')
    assert 'sample_scheduler.step(' in result
    assert 'seed_g.manual_seed(recast_seed(seed, seg_idx))' in result
    assert 'recast_commit(seg_idx, segment_video)' in result
    with pytest.raises(RuntimeError, match='pinned'):
        instrument_sampler(source.replace('output_segments = []', 'output_segments = list()'))


def test_subject_selection_uses_seed_and_preserves_track_id():
    import numpy as np

    from recast_kit.track_v2 import select_track
    seed = np.zeros((8, 8), dtype=bool)
    seed[1:3, 1:3] = True
    passerby = np.zeros_like(seed)
    passerby[4:, 3:] = True
    observed = list(select_track([[(10, passerby), (9, seed)],
                                  [(10, passerby), (9, seed)]], seed))
    assert all(np.array_equal(frame, seed) for frame in observed)
    with pytest.raises(ValueError, match='track 9'):
        list(select_track([[(9, seed)], [(10, seed)]], seed))
    with pytest.raises(ValueError, match='ambiguous'):
        list(select_track([[(9, seed), (10, seed)]], seed))


def test_composite_requires_plate_for_exposed_actor_and_preserves_outside():
    import numpy as np

    from recast_kit.finish_v2 import composite_frame
    source = np.full((5, 5, 3), 42, dtype=np.uint8)
    generated = np.full_like(source, 200)
    old = np.zeros((5, 5), dtype=bool)
    old[2, 1:3] = True
    alpha = np.zeros((5, 5), dtype=float)
    alpha[2, 2] = 1
    with pytest.raises(ValueError, match='clean plate'):
        composite_frame(source, generated, alpha, old)
    plate = np.full_like(source, 14)
    result = composite_frame(source, generated, alpha, old, plate=plate)
    assert (result[0, 0] == 42).all()
    assert (result[2, 1] == 14).all()
    assert (result[2, 2] == 200).all()


def test_publish_waits_for_review_and_leaves_existing_master_intact(tmp_path):
    from recast_kit.qa_v2 import publish_candidate
    candidate = tmp_path / 'candidate.mp4'
    candidate.write_bytes(b'candidate')
    review = tmp_path / 'review.json'
    output = tmp_path / 'output'
    expected = v2.sha256_file(candidate)
    job = job_fixture()
    assert publish_candidate(job, candidate, expected, review, output) is None
    v2.atomic_json(review, {'candidate_sha256': expected, 'decision': 'accept'})
    files = publish_candidate(job, candidate, expected, review, output)
    assert [item['name'] for item in files] == ['clip.mp4', 'alias.mp4']
    assert (output / 'alias.mp4').read_bytes() == b'candidate'
    (output / 'clip.mp4').write_bytes(b'other master')
    with pytest.raises(ValueError, match='Existing delivery'):
        publish_candidate(job, candidate, expected, review, output)


def test_finish_contract_preserves_source_rate_geometry_and_audio(tmp_path):
    import subprocess

    from recast_kit.finish_v2 import finish_candidate
    from recast_kit.qa_v2 import verify_candidate
    source, raw, output = [tmp_path / name for name in ('source.mp4', 'raw.mkv', 'out.mp4')]
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=30:duration=1',
                    '-f', 'lavfi', '-i', 'sine=frequency=400:duration=1',
                    '-c:v', 'libx264', '-c:a', 'aac', str(source)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=16:duration=1',
                    '-c:v', 'libx264', str(raw)], check=True)
    finish_candidate(raw, source, {'fps': 16, 'frames': 16, 'target': [128, 96]},
                     {'mode': 'raw', 'interpolation': 'duplicate'}, output)
    info = verify_candidate(output, source)
    assert info['video']['frames'] == 30
    assert (info['video']['width'], info['video']['height']) == (96, 64)
    assert info['video']['has_audio']


def test_resident_queue_recovers_windows_and_gates_delivery(tmp_path):
    import subprocess

    import numpy as np
    from PIL import Image

    from recast_kit.queue_v2 import run_queue

    source_root, refs, work, checkpoint, output = [tmp_path / label for label in
                                                   ('inputs', 'refs', 'scratch', 'drive', 'delivery')]
    source_root.mkdir()
    refs.mkdir()
    job = job_fixture()
    source = source_root / 'clip.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=30:duration=0.6',
                    '-c:v', 'libx264', str(source)], check=True)
    image = Image.new('RGBA', (96, 64))
    image.paste((230, 210, 11, 255), (20, 15, 50, 55))
    image.save(refs / 'subject.png')
    job.update(sha256=v2.sha256_file(source), target=[96, 64], original={'duration': .6})
    second = {**job, 'id': 'second', 'source': 'second.mp4', 'aliases': []}
    (source_root / second['source']).write_bytes(source.read_bytes())
    manifest = v2.upgrade_manifest({'schema_version': 1, 'jobs': [job, second]})
    manifest['profiles']['fast'].update(segment_len=5, overlap=1)
    calls = []
    class Tracker:
        def __init__(self, *_):
            pass
        def segment(self, video, **kwargs):
            from recast_kit.media import probe_video
            return np.ones((probe_video(video)['frames'], 64, 96), dtype=bool)
        def close(self):
            pass
    class Engine:
        load_seconds = .2
        def __init__(self, *_):
            calls.append(('load',))
        def render_windows(self, case, prepared, profile, skip, tail, commit):
            calls.append((case.parent.name, skip, tail is not None))
            for window in v2.windows(prepared['frames'], 5, 1)[skip:]:
                commit(window.index, np.full((3, 5, 64, 96), .2, dtype=np.float32), {})
                if window.index == 0 and len(calls) == 2:
                    raise RuntimeError('simulated worker interruption')
        def close(self):
            pass
    def run(phase):
        return run_queue(manifest, source_root, refs, work, checkpoint, output,
                         tmp_path, {}, phase=phase, tracker_factory=Tracker,
                         engine_factory=Engine, stack_resolver=lambda *_: {'base': 'testing'})
    first = run('render')
    assert first['jobs'][0]['status'] == 'failed_render'
    assert first['jobs'][1]['status'] == 'rendered'
    assert calls.count(('load',)) == 1
    final = run('all')
    assert ('clip', 1, True) in calls
    assert [item['status'] for item in final['jobs']] == ['pending_review', 'pending_review']
    assert not output.exists()
    first_candidate = final['jobs'][0]
    review = Path(first_candidate['review'])
    v2.atomic_json(review, {'candidate_sha256': first_candidate['candidate_sha256'],
                           'decision': 'accept'})
    published = run('finish')
    assert published['jobs'][0]['status'] == 'delivered'
    assert (output / 'alias.mp4').read_bytes() == (output / 'clip.mp4').read_bytes()
    assert published['jobs'][1]['status'] == 'pending_review'


def test_gimm_timestamps_use_exact_delivery_positions(monkeypatch):
    import numpy as np

    from scripts import modernization_models as models

    frames = iter(np.full((4, 4, 3), 10 + i, dtype=np.uint8) for i in range(3))
    monkeypatch.setattr(models, 'read_rgb_video', lambda *args: frames)
    observed = []
    def interpolate(left, right, fraction):
        observed.append((int(left[0, 0, 0]), int(right[0, 0, 0]), fraction))
        return left
    assert len(list(models.retime_frames('unused', 4, 4, 16, 30, 6, interpolate))) == 6
    assert observed == [(10, 11, 16 / 30), (11, 12, 2 / 30), (11, 12, 18 / 30)]


def test_face_blur_only_changes_pixels_inside_the_selected_subject():
    import numpy as np

    from recast_kit.track_v2 import blur_face

    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[20, 20] = 255
    frame[22, 29] = 255
    subject = np.zeros((40, 40), dtype=bool)
    subject[10:30, 10:25] = True
    blurred = blur_face(frame, subject, (17, 17, 10, 10))
    assert not np.array_equal(blurred, frame)
    assert np.array_equal(blurred[~subject], frame[~subject])
