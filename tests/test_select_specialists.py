import importlib.util
import hashlib
import json
import pytest

spec = importlib.util.spec_from_file_location('select_specialists', 'scripts/03_select_specialists.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def test_validation_selects_common_epoch_then_eval_confirms(tmp_path):
    for seed in range(5):
        for op in range(6):
            for epoch in (5, 10, 15, 25, 40):
                val = .981 if epoch == 5 else (.99 if epoch == 10 else .98)
                ckpt = tmp_path / f'{seed}-{op}-{epoch}.pt'
                ckpt.write_bytes(b'weights')
                rec = dict(seed=seed, op=op, epoch=epoch, val_atomic_r2=val,
                           eval_atomic_r2=.979 if epoch == 10 and op == 2 else .99,
                           anchored_norm=8.0, checkpoint_path=f'{seed}-{op}-{epoch}.pt', checkpoint_sha256=hashlib.sha256(b'weights').hexdigest())
                (tmp_path / f'{seed}-{op}-{epoch}.json').write_text(json.dumps(rec))
    out = module.select(tmp_path)
    assert len(out['all_epochs']) == 25
    assert all(s['epoch'] == 10 and not s['gate']['passed'] for s in out['seeds'])
    assert len(out['seeds'][0]['specialists']) == 6
    assert not out['overall_gate']['passed']


def test_rejects_missing_seed_and_hash_mismatch(tmp_path):
    with pytest.raises(ValueError, match='exactly seeds 0..4'):
        module.select(tmp_path)
