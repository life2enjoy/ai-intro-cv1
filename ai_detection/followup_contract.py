"""Validate complete experiment bundles before calibration or hand-off."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .manifest import inspect
from .conditions import variant_name
from .followup_core import conditions,SIGMAS


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def required(root,names):
    for name in names:
        if not (root/name).is_file():raise ValueError(f'Missing required result: {root/name}')


def names():
    root=Path(__file__).resolve().parents[1]/'configs/detection'
    return [n for worker in ('worker_A.json','worker_B.json') for n in json.loads((root/worker).read_text())['models']]


def validate_task(root,task,prepared,reference=False):
    root=Path(root);rows,_=inspect(Path(prepared)/'manifest.csv')
    protocol=json.loads((Path(prepared)/'protocol.json').read_text())
    models=['resnet18'] if reference else names()
    seeds=[42] if reference else list(range(42,47))
    evaluation=rows[:20] if reference else [r for r in rows if r['split']=='test']
    sample=evaluation if reference else [r for r in rows if r['image_id'] in protocol['sample_image_ids']]
    ids={r['image_id'] for r in sample}
    required(root,['provenance.json'])
    if task in ('task1','task2','task3'):
        required(root,['statistics.json','index.html'])
        stats=json.loads((root/'statistics.json').read_text())
        multiplier=4 if task in ('task1','task2') else 1
        if len(stats)!=len(ids)*len(models)*multiplier:raise ValueError('Incomplete map statistics')
        expected=set()
        for model in models:
            for r in sample:
                variants=('mixed','sd14','sdxl','flux') if task=='task1' else ((112,56,32,16) if task=='task2' else (0,))
                for v in variants:expected.add((model,r['image_id'],v))
            if task!='task1':required(root/model/'maps',['index.html'])
        seen=set()
        for p in root.rglob('*.npz'):
            required(p.parent,[p.with_suffix('.json').name,p.with_suffix('.png').name])
            record=json.loads(p.with_suffix('.json').read_text())
            key=(record['model'],record['image_id'],record['training_condition'] if task=='task1' else record.get('tile',0))
            if key in seen:raise ValueError('Duplicate map identity')
            seen.add(key)
            with np.load(p,allow_pickle=False) as z:
                if task=='task1':keys=[k+s for k in ('occlusion','blur_occlusion','animal_occlusion','gradcam','patches') for s in ('','_logit')]
                elif task=='task2':keys=[f'{prefix}_{s}' for prefix in ['original']+[f'{v}_{i}' for i in range(3) for v in ('permutation','restored')] for s in ('probability','logit')]
                else:keys=[f'{v}_{s}' for v in ('original','sigma_1.0','sigma_2.0') for s in ('probability','logit')]
                if not set(keys)<=set(z.files):raise ValueError(f'Missing map arrays: {p}')
                for key in keys:
                    shape=(169,3) if key.startswith('patches') else ((224//record['tile'],)*2 if task=='task2' else (224,224))
                    if z[key].shape!=shape or not np.isfinite(z[key]).all():raise ValueError(f'Invalid map values or shape: {p}/{key}')
        if seen!=expected:raise ValueError('Map models, images or conditions differ from protocol')
    if task in ('task2','task3'):
        required(root,['per_permutation.csv','seed_summary.csv','seed_summary.json','summary.csv','summary.json','bootstrap.json'])
        variants=list(conditions()) if task=='task2' else [('original',0,0,-1,0.)]+[('gaussian',0,0,-1,s) for s in SIGMAS]
        expected={(r['image_id'],*v) for r in evaluation for v in variants}
        for model in models:
            for seed in seeds:
                path=root/model/f'seed_{seed}'/'predictions.csv';required(path.parent,['predictions.csv'])
                seen=set()
                with path.open() as f:
                    for r in csv.DictReader(f):
                        key=(r['image_id'],r['condition'],int(r['tile']),int(r['offset']),int(r['permutation']),float(r['sigma']))
                        if key in seen or r['model']!=model or int(r['seed'])!=seed:raise ValueError('Invalid prediction identity')
                        seen.add(key)
                if seen!=expected:raise ValueError(f'Incomplete prediction conditions: {path}')
    if task=='task4':
        required(root,['per_seed.csv','summary.csv','summary.json','bootstrap.json','diagnostics.json'])
        checks=json.loads((root/'diagnostics.json').read_text())
        model_names=['resnet18'] if reference else names()[:6]
        if len(checks)!=2*len(model_names) or any(not r['passed'] for r in checks):raise ValueError('Random diagnostics incomplete or failed')
        for seed in seeds:
            run=root/f'seed_{seed}'
            required(run,['config.json','protocol.json','manifest.csv','provenance.json','conditions.json'])
            for model in model_names:
                for head in ('detection','animal'):
                    folder=run/('random_'+model)/f'seed_{seed}'/head
                    required(folder,['predictions.csv','metrics.json','history.json'])
                    with (folder/'predictions.csv').open() as f:pred=list(csv.DictReader(f))
                    if len(pred)!=440 or {r['image_id'] for r in pred}!={r['image_id'] for r in rows if r['split']=='test'}:raise ValueError('Incomplete random evaluation')
    for p in root.glob('*.csv'):
        with p.open() as f:
            if next(csv.DictReader(f),None) is None:raise ValueError(f'Empty table: {p}')
    for name in ('summary.json','seed_summary.json','bootstrap.json'):
        if (root/name).exists() and not json.loads((root/name).read_text()):raise ValueError(f'Empty summary: {root/name}')
    return True


def validate_reference(root,prepared):
    for task in ('task1','task2','task3','task4'):validate_task(Path(root)/task,task,prepared,True)
