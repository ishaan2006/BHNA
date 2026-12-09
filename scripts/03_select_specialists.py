"""Select common E2 specialist checkpoints using validation, then confirm gates."""
import argparse
import hashlib
import json
import math
import numbers
from pathlib import Path

OPS = range(6)
EPOCHS = (5, 10, 15, 25, 40)


def select(results_dir, seeds=range(5)):
    root = Path(results_dir)
    records = {}
    for path in sorted(root.glob('*.json')):
        if path.name == 'selection.json':
            continue
        r = json.loads(path.read_text())
        required = ('seed', 'op', 'epoch', 'val_atomic_r2', 'eval_atomic_r2', 'anchored_norm', 'checkpoint_path', 'checkpoint_sha256')
        if any(k not in r for k in required):
            raise ValueError(f'{path}: missing required fields')
        key = (int(r['seed']), int(r['op']), int(r['epoch']))
        if key in records: raise ValueError(f'duplicate record {key}')
        records[key] = r
    expected_seeds = sorted(int(s) for s in seeds)
    found_seeds = sorted({k[0] for k in records})
    if found_seeds != expected_seeds:
        label = "0..4" if expected_seeds == [0, 1, 2, 3, 4] else str(expected_seeds)
        raise ValueError(f"expected exactly seeds {label}; found {found_seeds}")
    expected = {(s, op, e) for s in expected_seeds for op in OPS for e in EPOCHS}
    if set(records) != expected:
        raise ValueError(f'incomplete/extra records; expected {len(expected)}, found {len(records)}')
    for key, r in records.items():
        for metric in ('val_atomic_r2', 'eval_atomic_r2', 'anchored_norm'):
            value = r[metric]
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
                raise ValueError(f'{key}: {metric} must be finite')
    table, selected = [], []
    for seed in expected_seeds:
        candidates = []
        for epoch in EPOCHS:
            rs = [records[seed, op, epoch] for op in OPS]
            meanval = sum(float(r['val_atomic_r2']) for r in rs) / 6
            eligible = all(float(r['val_atomic_r2']) >= .98 for r in rs)
            table.append({'seed': seed, 'epoch': epoch, 'mean_val_atomic_r2': meanval, 'all_six_val_at_least_0.98': eligible,
                          'specialists': [{'op': op, 'val_atomic_r2': float(records[seed,op,epoch]['val_atomic_r2']), 'eval_atomic_r2': float(records[seed,op,epoch]['eval_atomic_r2']), 'anchored_norm': float(records[seed,op,epoch]['anchored_norm']), 'checkpoint_path': records[seed,op,epoch]['checkpoint_path'], 'checkpoint_sha256': records[seed,op,epoch]['checkpoint_sha256']} for op in OPS]})
            if eligible: candidates.append((meanval, -epoch, epoch))
        if not candidates:
            selected.append({'seed': seed, 'selected': False, 'reason': 'no common epoch has all six validation R2 >= 0.98'})
            continue
        epoch = max(candidates)[2]
        rs = [records[seed, op, epoch] for op in OPS]
        for op, r in enumerate(rs):
            checkpoint = Path(r['checkpoint_path'])
            if not checkpoint.is_absolute():
                checkpoint = root / checkpoint
            if not checkpoint.is_file():
                raise ValueError(f'{seed}/{op}/{epoch}: checkpoint missing: {checkpoint}')
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if digest != r['checkpoint_sha256']:
                raise ValueError(f'{seed}/{op}/{epoch}: checkpoint SHA256 mismatch')
        eval_ok = all(float(r['eval_atomic_r2']) >= .98 for r in rs)
        norms_ok = all(abs(float(r['anchored_norm']) / math.sqrt(64) - 1) <= .01 for r in rs)
        selected.append({'seed': seed, 'selected': True, 'epoch': epoch, 'specialists': [{'op': op, 'checkpoint_path': records[seed,op,epoch]['checkpoint_path'], 'checkpoint_sha256': records[seed,op,epoch]['checkpoint_sha256'], 'eval_atomic_r2': float(records[seed,op,epoch]['eval_atomic_r2']), 'anchored_norm': float(records[seed,op,epoch]['anchored_norm'])} for op in OPS], 'gate': {'passed': eval_ok and norms_ok, 'eval_atomic_r2_all_at_least_0.98': eval_ok, 'all_norms_within_1pct_sqrt64': norms_ok, 'reason': 'passed' if eval_ok and norms_ok else 'independent eval or anchored norm criterion failed'}})
    passed = len(selected) == len(expected_seeds) and all(s.get('selected') and s['gate']['passed'] for s in selected)
    return {'rule': 'Among common epochs where all six validation R2 >= 0.98, maximize mean validation R2; ties favor earlier epoch. Eval is confirmatory only.', 'overall_gate': {'passed': passed, 'reason': 'all five seeds selected and confirmed' if passed else 'one or more seeds have no eligible epoch or failed confirmatory gates'}, 'all_epochs': table, 'seeds': selected}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--results-dir', required=True); p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4]); a = p.parse_args()
    result = select(a.results_dir, seeds=a.seeds)
    (Path(a.results_dir) / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')

if __name__ == '__main__': main()
