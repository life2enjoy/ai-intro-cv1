"""Collect checked lightweight A/B reports for joint statistics, preserving both origins.

Input roots are extracted report ZIPs (index.html, checksums.json, runs/, explanations/).
No checkpoint/provenance fabrication and no merge of incompatible explanation roots.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def collect(a, b, output):
    a, b, output = Path(a).resolve(), Path(b).resolve(), Path(output).resolve()
    for root in (a,b):
        if root == output or root in output.parents:
            raise ValueError('Output must be outside input reports')
    if output.exists():
        raise FileExistsError(output)
    roots={'A':a,'B':b}
    configs={role:read(root/'runs/config.json') for role,root in roots.items()}
    provenances={role:read(root/'runs/provenance.json') for role,root in roots.items()}
    common=('epochs','seeds','batch_size','learning_rate','training_conditions')
    for key in common:
        if configs['A'].get(key)!=configs['B'].get(key):
            raise ValueError(f'A/B settings differ: {key}')
    if configs['A']['seeds'] != [42,43,44,45,46] or configs['A']['epochs'] != 30:
        raise ValueError('Handoff requires five seeds 42–46 and 30 epochs; smoke is not accepted')
    if configs['A']['training_conditions'] != ['mixed','sd14','sdxl','flux']:
        raise ValueError('Handoff requires all four detection conditions')
    commit=provenances['A']['git']['git_commit_hash']
    if not commit or commit != provenances['B']['git']['git_commit_hash']:
        raise ValueError('A/B source commits differ')
    if any(p['git']['git_dirty'] for p in provenances.values()):
        raise ValueError('Uncommitted training source changes need review before collection')
    for name in ('manifest.csv','protocol.json','conditions.json'):
        if (a/'runs'/name).read_bytes() != (b/'runs'/name).read_bytes():
            raise ValueError(f'A/B frozen inputs differ: {name}')
    for key in ('manifest_sha256','protocol_sha256','conditions_sha256'):
        if provenances['A'].get(key)!=provenances['B'].get(key):
            raise ValueError(f'A/B input fingerprint differs: {key}')
    template_root=Path(__file__).resolve().parents[1]/'configs/detection'
    expected={role:read(template_root/f'worker_{role}.json')['models'] for role in roots}
    copies=[]
    for role,root in roots.items():
        config=configs[role]
        for key, filename in [('manifest_sha256','manifest.csv'),('protocol_sha256','protocol.json'),('conditions_sha256','conditions.json')]:
            if provenances[role].get(key) != hashlib.sha256((root/'runs'/filename).read_bytes()).hexdigest():
                raise ValueError(f'{role}: frozen input fingerprint does not match {filename}')
        if config['models'] != expected[role]:
            raise ValueError(f'{role}: models/weight specifications differ from the assigned config')
        # Verify the actual supplied report files, not just their filenames/counts.
        checksums=read(root/'checksums.json')
        for relative,digest in checksums.items():
            path=(root/relative).resolve()
            if root not in path.parents or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'{role}: damaged or changed report file: {relative}')
        protocol=read(root/'runs/protocol.json')
        selected=set(protocol['sample_image_ids'])
        if len(selected)!=96:
            raise ValueError(f'{role}: common sample is not 96 images')
        for model in config['models']:
            copies.append((root/'runs'/model,model))
            for seed in config['seeds']:
                for task in ('detection','detection_sd14','detection_sdxl','detection_flux','animal'):
                    path=root/'runs'/model/f'seed_{seed}'/task
                    for name in ('metrics.json','backbone.json','history.json','predictions.csv'):
                        if not (path/name).is_file():
                            raise ValueError(f'{role}: incomplete task {path}/{name}')
                    if len(read(path/'history.json')) != config['epochs']:
                        raise ValueError(f'{role}: incomplete epoch history: {path}')
                    with (path/'predictions.csv').open(newline='',encoding='utf-8') as stream:
                        predictions=list(csv.DictReader(stream))
                    if len(predictions)!=440 or len({r['image_id'] for r in predictions})!=440:
                        raise ValueError(f'{role}: incomplete test predictions: {path}')
            for condition in config['training_conditions']:
                variant=model if condition=='mixed' else f'{model}__train_{condition}'
                directory=root/'explanations'/variant
                metadata=list(directory.glob('*.json'))
                if len(metadata)!=96 or {read(p)['image_id'] for p in metadata}!=selected:
                    raise ValueError(f'{role}: incomplete common-sample maps: {variant}')
                if any(not p.with_suffix(ext).is_file() or p.with_suffix(ext).stat().st_size==0 for p in metadata for ext in ('.png','.npz')):
                    raise ValueError(f'{role}: missing PNG/NPZ maps: {variant}')
        explanation=read(root/'explanations/provenance.json')
        if explanation['training_inputs']!=provenances[role] or explanation['run_config_sha256']!=hashlib.sha256((root/'runs/config.json').read_bytes()).hexdigest():
            raise ValueError(f'{role}: explanations belong to a different run')
    for baseline in ('metadata_before','metadata_after'):
        copies.append((b/'runs'/baseline,baseline))
        for seed in configs['B']['seeds']:
            for task in ('detection','detection_sd14','detection_sdxl','detection_flux'):
                path=b/'runs'/baseline/f'seed_{seed}'/task
                for name in ('predictions.csv','metrics.json','baseline.json','condition.json'):
                    if not (path/name).is_file():
                        raise ValueError(f'B: incomplete metadata baseline: {path}/{name}')
                with (path/'predictions.csv').open(newline='',encoding='utf-8') as stream:
                    predictions=list(csv.DictReader(stream))
                if len(predictions)!=440 or len({r['image_id'] for r in predictions})!=440:
                    raise ValueError(f'B: incomplete metadata baseline predictions: {path}')
    output.mkdir(parents=True)
    for source,name in copies:
        shutil.copytree(source,output/name)
    for role,root in roots.items():
        context=output/'source_runs'/role
        context.mkdir(parents=True)
        for path in (root/'runs').iterdir():
            if path.is_file():
                shutil.copy2(path,context/path.name)
    (output/'collection.json').write_text(json.dumps({
        'kind':'lightweight_statistics_collection','source_commit':commit,
        'reports':{role:str(root) for role,root in roots.items()},
        'models':list(expected['A'])+list(expected['B']),
        'maps':'Preserved in original A/B report ZIPs; do not rewrite their provenance',
        'checkpoints':'Not in report ZIPs; original runs remain with each operator'},indent=2)+'\n',encoding='utf-8')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a',required=True,type=Path)
    parser.add_argument('--b',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    print(collect(args.a,args.b,args.output))
