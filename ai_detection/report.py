"""Portable tables, source predictions and figures without trained weight files."""
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile


def export(run_dir, comparison, explanations, output):
    output = Path(output).resolve()
    sources = {'runs':Path(run_dir).resolve()}
    if comparison: sources['comparison']=Path(comparison).resolve()
    if explanations: sources['explanations']=Path(explanations).resolve()
    for source in sources.values():
        if not source.is_dir(): raise ValueError(f'Missing source directory: {source}')
        if source == output or source in output.parents:
            raise ValueError('Report output cannot be inside a source directory')
    if comparison and (sources['comparison']/'inputs.json').exists():
        for relative, digest in json.loads((sources['comparison']/'inputs.json').read_text(encoding='utf-8')).items():
            source = (sources['runs']/relative).resolve()
            if sources['runs'] not in source.parents or not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError('Comparison no longer matches run inputs')
    if explanations and (sources['explanations']/'provenance.json').exists():
        explanation_provenance = json.loads((sources['explanations']/'provenance.json').read_text(encoding='utf-8'))
        training_provenance = json.loads((sources['runs']/'provenance.json').read_text(encoding='utf-8'))
        if explanation_provenance['training_inputs'] != training_provenance or explanation_provenance['run_config_sha256'] != hashlib.sha256((sources['runs']/'config.json').read_bytes()).hexdigest():
            raise ValueError('Explanation does not match the training run')
    if output.with_name(output.name+'.zip').exists():
        raise FileExistsError('Report ZIP already exists')
    output.mkdir(parents=True,exist_ok=False)
    for label, source in sources.items():
        for p in source.rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in {'.csv','.json','.png','.npz','.html','.md'}:
                target=output/label/p.relative_to(source)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    performance=[]
    for path in sorted((output/'runs').glob('*/seed_*/*/metrics.json')):
        model, seed, task=path.parts[-4:-1]
        backbone_file = path.with_name('backbone.json')
        backbone = json.loads(backbone_file.read_text(encoding='utf-8')) if backbone_file.exists() else {}
        for group, values in json.loads(path.read_text(encoding='utf-8')).items():
            performance.append({'model':model,'seed':seed,'task': 'detection' if task.startswith('detection') else task,
                'training_condition': ('mixed' if task == 'detection' else task.removeprefix('detection_')) if task.startswith('detection') else 'real_only', 'group':group,
                'backbone_seen_status': (backbone.get('seen') or {}).get(group, 'mixed_generators' if backbone.get('seen') else 'not_applicable'), **values})
    fields=list(dict.fromkeys(k for row in performance for k in row))
    if performance:
        with (output/'performance.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(performance)
    summary_rows = []
    summary_path = output/'comparison/summary.json'
    if summary_path.is_file():
        for model, data in json.loads(summary_path.read_text(encoding='utf-8')).items():
            for metric, values in data['metrics'].items():
                interval = (data.get('representative_seed_42_ci') or {}).get(metric)
                summary_rows.append({'model': model, 'metric': metric, 'seed_count': data['seed_count'], 'group': 'all', **values, 'ci95_low_seed42': interval[0] if interval else None, 'ci95_high_seed42': interval[1] if interval else None})
        for model, data in json.loads(summary_path.read_text(encoding='utf-8')).items():
            for group, metrics in data.get('subgroups', {}).items():
                for metric, values in metrics.items():
                    summary_rows.append({'model': model, 'metric': metric, 'seed_count': data['seed_count'],
                        'group': group, **values, 'ci95_low_seed42': None, 'ci95_high_seed42': None})
        if summary_rows:
            with (output/'seed_summary.csv').open('w', newline='', encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(summary_rows[0]));w.writeheader();w.writerows(summary_rows)
    links=['<h1>A–D experiment report</h1><p>AI is the positive class. A uses ImageNet features.</p>']
    if comparison:
        links.append('<p><a href="comparison/summary.json">Seed summary and uncertainty</a> · <a href="comparison/comparisons.json">Paired model comparisons</a></p>')
    matrix_file = output/'comparison/generator_matrix.json'
    if matrix_file.exists():
        matrix = json.loads(matrix_file.read_text(encoding='utf-8'))
        if matrix:
            for backbone_name in sorted({r['backbone'] for r in matrix}):
                lookup = {(r['training_condition'], r['evaluation_generator']): r for r in matrix if r['backbone'] == backbone_name}
                links.append('<h3>'+html.escape(backbone_name)+' — AUROC / AP</h3><table border="1"><tr><th>Training / evaluation</th><th>sd14</th><th>sdxl</th><th>flux</th></tr>')
                for condition in ('sd14','sdxl','flux','mixed'):
                    if not any(key[0] == condition for key in lookup):
                        continue
                    links.append('<tr><th>'+condition+(' (reference)' if condition == 'mixed' else '')+'</th>')
                    for generator in ('sd14','sdxl','flux'):
                        values = lookup.get((condition,generator), {})
                        text = []
                        for metric in ('auroc','ap'):
                            mean, std = values.get(metric+'_mean'), values.get(metric+'_std')
                            text.append('—' if mean is None else f'{mean:.3f}'+(f' ± {std:.3f}' if std is not None else ''))
                        links.append('<td>'+html.escape(' / '.join(text))+'</td>')
                    links.append('</tr>')
                links.append('</table>')
            fields_matrix = ['backbone','training_condition','evaluation_generator','included_in_probe_training','unique_train_real','unique_train_ai','real_exposures','ai_exposures','n','auroc_mean','auroc_std','ap_mean','ap_std','macro_f1_mean','macro_f1_std']
            links.append('<h2>Training generator × evaluation generator</h2><p><a href="comparison/generator_matrix.csv">Matrix CSV</a></p><table border="1"><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields_matrix)+'</tr>')
            for row in matrix:
                links.append('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in fields_matrix)+'</tr>')
            links.append('</table>')
    if summary_rows:
        links.append('<h2>Seed summary</h2><p><a href="seed_summary.csv">Summary CSV</a></p><table border="1"><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in summary_rows[0])+'</tr>')
        for row in summary_rows:
            links.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>')
        links.append('</table>')
    if performance:
        links.append('<p><a href="performance.csv">Full performance table (CSV)</a></p><table border="1"><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>')
        for row in performance:
            links.append('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in fields)+'</tr>')
        links.append('</table>')
    galleries={}
    for path in (output/'explanations').glob('*/*.json'):
        data=json.loads(path.read_text(encoding='utf-8'));galleries.setdefault(data['image_id'],[]).append((data,path.with_suffix('.png')))
    for image_id, entries in sorted(galleries.items()):
        links.append('<h2>'+html.escape(image_id)+'</h2>')
        for data,p in entries:
            links.append('<p>'+html.escape(data['model'])+'</p><img loading="lazy" style="max-width:100%" src="'+html.escape(p.relative_to(output).as_posix(),quote=True)+'">')
    links.append('<p>Heatmap colors show positive contribution; signed numeric arrays are included. Per-panel colors are scaled independently. Occlusion measures perturbation effects, not gaze.</p>')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>A–D report</title>'+''.join(links), encoding='utf-8')
    checksums={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob('*') if p.is_file()}
    (output/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n', encoding='utf-8')
    archive=output.with_name(output.name+'.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(output))
    return archive
