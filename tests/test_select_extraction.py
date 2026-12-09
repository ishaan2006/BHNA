import hashlib
import importlib.util
import json

spec = importlib.util.spec_from_file_location('select_extraction', 'scripts/02_select_extraction.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_select_paired_records_and_hashes(tmp_path):
    for seed in range(5):
        for arm, retention in [('activation', .7), ('whitened', .6), ('random', .8)]:
            mask = tmp_path / f'{seed}_{arm}.bin'
            mask.write_bytes(f'{seed}-{arm}'.encode())
            record = {'retention': retention, 'op_scores': {}, 'mask_path': str(mask), 'mask_sha256': hashlib.sha256(mask.read_bytes()).hexdigest()}
            (tmp_path / f'seed{seed}_{arm}.json').write_text(json.dumps(record))
    result = module.select(tmp_path)
    assert result['selected_arm'] == 'random'
    assert len(result['selected_masks_by_seed']) == 5
    assert result['kill_switch']['random_beats_both']
    (tmp_path / 'seed3_random.json').write_text(json.dumps({**json.loads((tmp_path / 'seed3_random.json').read_text()), 'mask_sha256': 'bad'}))
    import pytest
    with pytest.raises(ValueError, match='SHA256'):
        module.select(tmp_path)
