"""Recompute this delivery using Python's standard library; never train a model."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
METRICS = ('tox_macro_roc_auc', 'tox_macro_pr_auc', 'affinity_pearson_r',
           'affinity_rmse', 'affinity_ci', 'affinity_spearman_rho')
GROUPS = ('joint', 'pcgrad', 'A', 'B', 'C_default', 'C_tuned')


def read(name):
    with (HERE / name).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def encoded(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8')


def stats(values):
    return {'n': len(values), 'mean': statistics.mean(values) if values else '',
            'sample_sd': statistics.stdev(values) if values else ''}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-derived', action='store_true')
    args = parser.parse_args()
    rows = read('formal_per_seed.csv')
    protocol = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    index = {(r['group'], int(r['seed'])): r for r in rows}
    assert len(rows) == len(index) == 30
    assert set(index) == {(g, s) for g in GROUPS for s in range(5)}
    for r in rows:
        terms = [float(r[k]) for k in ('valid_tox_macro_roc_auc', 'valid_affinity_pearson_r') if r[k]]
        assert terms and all(math.isfinite(v) for v in terms)
        assert math.isclose(float(r['best_validation_objective']), sum(terms), abs_tol=1e-12)
    summary = []
    for group in GROUPS:
        selected = [index[group, seed] for seed in range(5)]
        for r in selected:
            assert 0 < int(r['epochs_run']) <= 60
            assert 0 <= int(r['best_epoch_zero_based']) < int(r['epochs_run'])
            assert r['loss_weight'] == ('' if group in ('A', 'B') else
                                        '0.5' if group == 'C_tuned' else '1.0')
        for metric in METRICS:
            statuses = {r[metric + '_status'] for r in selected}
            expected = ('not_applicable' if (group == 'A' and metric.startswith('affinity_'))
                        or (group == 'B' and metric.startswith('tox_')) else
                        'not_recorded' if group in ('joint', 'pcgrad') and
                        metric == 'affinity_spearman_rho' else 'measured')
            assert statuses == {expected}
            values = [float(r[metric]) for r in selected] if expected == 'measured' else []
            assert all(math.isfinite(v) for v in values)
            if not values:
                assert all(r[metric] == '' for r in selected)
            summary.append({'group': group, 'metric': metric, **stats(values), 'status': expected})
    pairs, paired_summary = [], []
    for treatment, control in [('C_tuned', 'C_default'), ('pcgrad', 'joint')]:
        for metric in METRICS:
            if index[treatment, 0][metric + '_status'] != 'measured':
                continue
            values = []
            for seed in range(5):
                delta = float(index[treatment, seed][metric]) - float(index[control, seed][metric])
                values.append(delta)
                pairs.append({'comparison': treatment + '_minus_' + control,
                              'seed': seed, 'metric': metric, 'difference': delta})
            paired_summary.append({'comparison': treatment + '_minus_' + control,
                                   'metric': metric, **stats(values)})
    # Selection reads this validation-only table, never the formal test results.
    candidates = read('validation_selection.csv')
    assert len(candidates) == 20
    assert set(candidates[0]) == set(('config encoder tasks seed loss_weight affinity_split '
        'n_parameters epochs_run configured_epochs patience batch_size validation_objective '
        'best_validation_objective best_epoch train_seconds valid_tox_macro_roc_auc '
        'valid_affinity_pearson_r').split())
    cells = {(float(r['loss_weight']), int(r['seed'])): r for r in candidates}
    assert len(cells) == 20 and set(cells) == {(w, s) for w in (0.1, 0.5, 2.0, 5.0) for s in range(5)}
    selection = []
    for weight in (0.1, 0.5, 2.0, 5.0):
        values = []
        for seed in range(5):
            r = cells[weight, seed]
            assert r['config'] == 'C' and r['affinity_split'] == 'random'
            assert (int(r['configured_epochs']), int(r['patience']), int(r['batch_size'])) == (60, 10, 256)
            value = float(r['best_validation_objective'])
            assert math.isfinite(value) and math.isclose(value, float(r['valid_tox_macro_roc_auc']) +
                                                        float(r['valid_affinity_pearson_r']), abs_tol=1e-12)
            values.append(value)
        selection.append({'loss_weight': weight, **stats(values)})
    winner = max(selection, key=lambda r: r['mean'])['loss_weight']
    assert winner == protocol['selected_loss_weight'] == 0.5
    assert protocol['selection_test_evaluated'] is False
    derived = {'summary.csv': summary, 'paired_differences.csv': pairs,
               'paired_summary.csv': paired_summary, 'validation_summary.csv': selection}
    for name, values in derived.items():
        payload = encoded(values)
        if args.write_derived:
            (HERE / name).write_bytes(payload)
        else:
            assert (HERE / name).read_bytes() == payload, name + ' does not match recomputation'
    if not args.write_derived:
        manifest = json.loads((HERE / 'SHA256.json').read_text(encoding='utf-8'))
        for name, expected in manifest.items():
            assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name
        assert {p.name for p in HERE.iterdir() if p.is_file()} == set(manifest) | {'SHA256.json'}
    print('PASS: 30 formal cells; 20 validation-only candidates; weight 0.5; '
          'six-group and paired means/sample SD recomputed; no training executed.')


if __name__ == '__main__':
    main()
