"""Paired, animal-stratified bootstrap and exact McNemar reporting."""
import csv
import itertools
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from .experiment import metrics, write_json
from .conditions import variant_name, CONDITIONS


def read(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def bootstrap(rows, repetitions=2000):
    rng = np.random.default_rng(42)
    pairs = {}
    for r in rows:
        pairs.setdefault((r['animal'], r['pair_id']), []).append(r)
    strata = {}
    for animal, pair in pairs:
        strata.setdefault(animal, []).append(pair)
    samples = []
    for _ in range(repetitions):
        sampled = []
        for animal, ids in strata.items():
            for pair in rng.choice(sorted(ids), len(ids), replace=True):
                sampled.extend(pairs[(animal, pair)])
        samples.append(metrics([int(r['truth']) for r in sampled], [float(r['p_1']) for r in sampled], float(rows[0]['threshold'])))
    return {key: [float(v) for v in np.percentile([s[key] for s in samples if s[key] is not None], [2.5, 97.5])]
            for key in ('accuracy', 'macro_f1', 'auroc', 'ap') if any(s[key] is not None for s in samples)}


def summarize(run_dir, output, repetitions=2000):
    output = Path(output)
    runs = {}
    training_sizes = {}
    for path in sorted(Path(run_dir).glob('*/seed_*/detection*/predictions.csv')):
        rows = read(path)
        if not rows: raise ValueError(f'Empty prediction file: {path}')
        base_model, seed = rows[0]['model'], int(rows[0]['seed'])
        condition = rows[0].get('training_condition', 'mixed')
        if condition not in CONDITIONS:
            raise ValueError('Unknown probe training condition')
        model = variant_name(base_model, condition)
        if seed in runs.get(model, {}):
            raise ValueError('Duplicate model/seed prediction files')
        for row in rows:
            if row['model'] != base_model or int(row['seed']) != seed or row.get('training_condition', 'mixed') != condition:
                raise ValueError('Mixed model/seed prediction rows')
            probability, cutoff = float(row['p_1']), float(row['threshold'])
            if not np.isfinite(probability) or not np.isfinite(cutoff) or not 0 <= probability <= 1:
                raise ValueError('Invalid probability or threshold')
            if float(row['threshold']) != float(rows[0]['threshold']):
                raise ValueError('Threshold changed within an evaluation set')
            if int(row['truth']) != int(row['source'] != 'real') or int(row['prediction']) != int(probability >= cutoff):
                raise ValueError('Prediction labels disagree with truth/source/threshold')
        condition_file = path.with_name('condition.json')
        if condition_file.exists():
            description = json.loads(condition_file.read_text(encoding='utf-8'))
            sizes = {key: description.get(key) for key in ('unique_train_real','unique_train_ai','real_exposures','ai_exposures')}
            if model in training_sizes and training_sizes[model] != sizes:
                raise ValueError('Training sizes changed across seeds')
            training_sizes[model] = sizes
        runs.setdefault(model, {})[seed] = rows
    if not runs: raise ValueError('No detection predictions')
    reference = None
    expected_seeds = None
    for model, seeds in runs.items():
        if expected_seeds is not None and set(seeds) != expected_seeds:
            raise ValueError('Models have different seed sets; comparisons would be unfair')
        expected_seeds = set(seeds)
        for rows in seeds.values():
            identity = {r['image_id']: tuple(r[k] for k in ('truth','pair_id','animal','source')) for r in rows}
            if len(identity) != len(rows):
                raise ValueError('Duplicate prediction image IDs')
            if reference is not None and identity != reference:
                raise ValueError('Evaluation IDs or labels differ across models/seeds')
            reference = identity
    summaries = {}
    for model, seeds in runs.items():
        values = [metrics([int(r['truth']) for r in rows], [float(r['p_1']) for r in rows], float(rows[0]['threshold'])) for rows in seeds.values()]
        summaries[model] = {'backbone': next(iter(seeds.values()))[0]['model'],
                            'training_counts': training_sizes.get(model), 'training_condition': next(iter(seeds.values()))[0].get('training_condition', 'mixed'), 'seed_count': len(seeds), 'seeds': sorted(seeds), 'metrics': {}}
        for key in ('accuracy', 'macro_f1', 'auroc', 'ap', 'real_as_ai', 'ai_as_real'):
            v = [r[key] for r in values if r[key] is not None]
            summaries[model]['metrics'][key] = {'mean': float(np.mean(v)) if v else None, 'std': float(np.std(v, ddof=1)) if len(v)>1 else None}
        summaries[model]['subgroups'] = {}
        for group in ['sd14', 'sdxl', 'flux'] + sorted({r['animal'] for rows in seeds.values() for r in rows}):
            group_values = []
            for rows in seeds.values():
                subset = [r for r in rows if r['source'] in {'real', group}] if group in {'sd14','sdxl','flux'} else [r for r in rows if r['animal'] == group]
                if subset:
                    group_values.append(metrics([int(r['truth']) for r in subset], [float(r['p_1']) for r in subset], float(subset[0]['threshold'])))
            summaries[model]['subgroups'][group] = {key: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)) if len(v)>1 else None} for key in ('accuracy','macro_f1','auroc','ap','real_as_ai','ai_as_real') if (v := [row[key] for row in group_values if row[key] is not None])}
        summaries[model]['representative_seed_42_ci'] = bootstrap(seeds[42], repetitions) if 42 in seeds else None
    comparisons = []
    for a, b in itertools.combinations(sorted(runs), 2):
        if 42 not in runs[a] or 42 not in runs[b]: continue
        if summaries[a]['training_condition'] != summaries[b]['training_condition'] and summaries[a]['backbone'] != summaries[b]['backbone']:
            continue
        ra, rb = ({r['image_id']: r for r in runs[m][42]} for m in (a,b))
        if set(ra) != set(rb): raise ValueError('Models evaluated on different images')
        ca, cb = [], []
        for k in sorted(ra):
            if any(ra[k][f] != rb[k][f] for f in ('truth','pair_id','animal','source')):
                raise ValueError('Prediction metadata mismatch')
            ca.append(ra[k]['prediction'] == ra[k]['truth']); cb.append(rb[k]['prediction'] == rb[k]['truth'])
        ca, cb = np.array(ca), np.array(cb)
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
        pair_deltas = {}
        for k, delta in zip(sorted(ra), ca.astype(float)-cb.astype(float)):
            pair_deltas.setdefault((ra[k]['animal'], ra[k]['pair_id']), []).append(float(delta))
        strata = {}
        for animal, pair in pair_deltas:
            strata.setdefault(animal, []).append(pair)
        rng = np.random.default_rng(42)
        differences = []
        for _ in range(repetitions):
            draws = []
            for animal, pairs in strata.items():
                for pair in rng.choice(sorted(pairs), len(pairs), replace=True):
                    draws.extend(pair_deltas[(animal, pair)])
            differences.append(float(np.mean(draws)))
        comparisons.append({'accuracy_difference_a_minus_b': float(np.mean(ca.astype(float)-cb.astype(float))),
                            'paired_accuracy_difference_ci95': np.percentile(differences,[2.5,97.5]).tolist(), 'a':a,'b':b,'a_wrong_b_right':n01,'a_right_b_wrong':n10,
                            'mcnemar_p': float(binomtest(n01,n01+n10,.5).pvalue) if n01+n10 else 1.,
                            'note':'image-level test; within-pair dependence is not corrected'})
    ordered = sorted(comparisons,key=lambda r:r['mcnemar_p']); adjusted = 0.
    for i, row in enumerate(ordered):
        adjusted = max(adjusted,min(1.,(len(ordered)-i)*row['mcnemar_p']))
        row['holm_p'] = adjusted
    output.mkdir(parents=True, exist_ok=False)
    input_paths = sorted(Path(run_dir).glob('*/seed_*/detection*/predictions.csv')) + sorted(Path(run_dir).glob('*/seed_*/animal/metrics.json'))
    write_json(output/'inputs.json', {str(path.relative_to(run_dir)): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths})
    write_json(output/'summary.json',summaries)
    write_json(output/'comparisons.json',comparisons)
    matrix = []
    for variant, data in summaries.items():
        first = next(iter(runs[variant].values()))
        for generator in ('sd14','sdxl','flux'):
            selected = [r for r in first if r['source'] in {'real',generator}]
            if not any(r['source'] == generator for r in selected):
                continue
            row = {'backbone': data['backbone'], 'training_condition': data['training_condition'],
                   'evaluation_generator': generator, 'included_in_probe_training': data['training_condition'] in {'mixed',generator},
                   'seed_count': data['seed_count'], 'n': len(selected),
                   'real_n': sum(r['source']=='real' for r in selected), 'ai_n': sum(r['source']==generator for r in selected)}
            row.update(data.get('training_counts') or {})
            for metric, values in data['subgroups'][generator].items():
                row[metric+'_mean'], row[metric+'_std'] = values['mean'], values['std']
            matrix.append(row)
    write_json(output/'generator_matrix.json', matrix)
    if matrix:
        fields = list(dict.fromkeys(key for row in matrix for key in row))
        with (output/'generator_matrix.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(matrix)

    animal_summaries = {}
    for path in sorted(Path(run_dir).glob('*/seed_*/animal/metrics.json')):
        model = path.parts[-4]
        for group, values in json.loads(path.read_text(encoding='utf-8')).items():
            animal_summaries.setdefault(model, {}).setdefault(group, []).append(float(values['accuracy']))
    animal_summaries = {model: {group: {'seed_count': len(values), 'accuracy_mean': float(np.mean(values)),
        'accuracy_std': float(np.std(values, ddof=1)) if len(values)>1 else None}
        for group, values in groups.items()} for model, groups in animal_summaries.items()}
    write_json(output/'animal_summary.json', animal_summaries)
