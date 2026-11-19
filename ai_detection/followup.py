"""Frozen follow-up protocol. Run ``python -m ai_detection.followup --help``."""
import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, normalize
from animal_training.reporting import git_metadata, environment_metadata
from animal_training.trainer import seed_everything
from .experiment import restore, write_json, verify_run_inputs, validate_protocol, metrics
from .manifest import inspect, ANIMALS
from .conditions import task_directory, variant_name
from .followup_core import (SCORES,TILES,SIGMAS,permutations,conditions,transform,scores,
    sliding_maps,cell_masks,drops,removal,concentration,compare_maps,keyed_seed)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bank_generate(manifest, output):
    """Deterministic ZIP metadata and .npy payloads; no pickle objects."""
    rows,_ = inspect(manifest)
    needed = {r['pair_id'] for r in rows if r['split']=='test'} | {r['pair_id'] for r in rows[:20]}
    with Path(output).open('xb') as stream, zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_STORED) as z:
        for pair in sorted(needed):
            for tile,offset in [(None,0)]+[(t,o) for t in TILES for o in (0,t//2)]:
                key = f'{pair}|pixel' if tile is None else f'{pair}|tile|{tile}|{offset}'
                b=io.BytesIO(); np.save(b,permutations(pair,tile,offset),allow_pickle=False)
                info=zipfile.ZipInfo(key+'.npy'); info.compress_type=zipfile.ZIP_STORED
                z.writestr(info,b.getvalue())
        metadata={'version':1,'removal_seed_template':'{image_id}|{model}|{training_condition}|{map_name}|{score}',
                  'scores':list(SCORES),'map_names':['occlusion_mean.pixel','occlusion_mean.sliding',
                    'tile_{tile}.offset_{offset}.original.cells','tile_{tile}.offset_{offset}.permutation_{p}.cells'],
                  'manifest_sha256':sha(manifest)}
        protocol=json.loads((Path(manifest).parent/'protocol.json').read_text())
        chosen=[r for r in rows if r['image_id'] in protocol['sample_image_ids'] or r in rows[:20]]
        config_root=Path(__file__).resolve().parents[1]/'configs/detection'
        names=[name for worker in ('worker_A.json','worker_B.json') for name in json.loads((config_root/worker).read_text())['models']]
        seeds={}
        for row in chosen:
            for name in names:
                for condition in ('mixed','sd14','sdxl','flux'):
                    for m in ('occlusion_mean.pixel','occlusion_mean.sliding'):
                        for score in SCORES:
                            key=f'{row["image_id"]}|{name}|{condition}|{m}|{score}';seeds[key]=keyed_seed(key)
                for tile in (112,56,32,16):
                    for variant in ('original',*(f'permutation_{p}' for p in range(3))):
                        m=f'tile_{tile}.offset_{tile//2}.{variant}.cells'
                        for score in SCORES:
                            key=f'{row["image_id"]}|{name}|mixed|{m}|{score}';seeds[key]=keyed_seed(key)
        metadata['removal_seeds']=seeds
        z.writestr(zipfile.ZipInfo('metadata.json'),json.dumps(metadata,sort_keys=True).encode())


def rows_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def inputs(args):
    seed_everything(42)
    if git_metadata()['git_dirty'] is not False:
        raise ValueError('Follow-up execution requires a committed clean working tree')
    rows,_=inspect(args.prepared/'manifest.csv')
    protocol=json.loads((args.prepared/'protocol.json').read_text())
    validate_protocol(args.prepared/'manifest.csv',rows,protocol)
    subprocess.run(['sha256sum','--quiet','-c',str((args.prepared/'SHA256SUMS').resolve())],check=True,
                   cwd=args.prepared.resolve().parent)
    configs=[]
    for run,config in ((args.run_a,args.config_a),(args.run_b,args.config_b)):
        verify_run_inputs(run,args.prepared/'manifest.csv')
        cfg=json.loads(config.read_text())
        if cfg != json.loads((run/'config.json').read_text()):
            raise ValueError('Supplied configuration differs from original run snapshot')
        configs.append(cfg)
    args.output.mkdir(parents=True,exist_ok=False)
    from importlib import metadata as packages
    environment=environment_metadata(torch.device(args.device))
    for package in ('scikit-learn','scipy','timm','clip','ftfy','regex','tqdm'):
        try:environment['packages'][package]=packages.version(package)
        except packages.PackageNotFoundError:environment['packages'][package]=None
    try:environment['clip_installation']=packages.distribution('clip').read_text('direct_url.json')
    except packages.PackageNotFoundError:environment['clip_installation']=None
    if torch.cuda.is_available():
        try:environment['gpu_driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        except (OSError,subprocess.CalledProcessError):environment['gpu_driver']=None
    write_json(args.output/'provenance.json',{'git':git_metadata(),'environment':environment,
        'python':platform.python_version(),'command':sys.argv,'time':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':sha(args.prepared/'manifest.csv'),'protocol_sha256':sha(args.prepared/'protocol.json'),
        'permutations_sha256':sha(args.permutations),'inputs':[{'run':str(r.resolve()),'config':str(c.resolve()),
            'config_sha256':sha(c),'training_provenance':json.loads((r/'provenance.json').read_text())}
            for r,c in ((args.run_a,args.config_a),(args.run_b,args.config_b))]})
    return rows,protocol,configs


def models(args,configs,seed,condition):
    for run,cfg in zip((args.run_a,args.run_b),configs):
        for name,spec in cfg['models'].items():
            if args.command=='reference' and name!='resnet18':continue
            loaded={}; saved={}
            for task in ('detection','animal'):
                path=run/name/f'seed_{seed}'/task_directory(task,condition)/'best.pt'
                if hasattr(args,'_checkpoint_hashes') and args._checkpoint_hashes.get(str(path.resolve()))!=sha(path):raise ValueError('Checkpoint changed after preflight')
                state=torch.load(path,map_location=args.device,weights_only=True)
                if state['seed']!=seed or state['task']!=task or state['factory']!=spec:
                    raise ValueError(f'Checkpoint identity mismatch: {path}')
                if task=='detection' and state.get('training_condition','mixed')!=condition:
                    raise ValueError('Wrong detection training condition')
                loaded[task]=restore(state,torch.device(args.device));saved[task]=state
            a,b=(loaded[t].backbone.state_dict() for t in ('detection','animal'))
            if a.keys()!=b.keys() or any(not torch.equal(a[k],b[k]) for k in a):
                raise ValueError('Detection/animal backbone mismatch')
            yield name,spec,loaded,saved


def image(args,row,model):
    with Image.open(args.prepared/row['path']) as im:
        raw=to_tensor(im.convert('RGB'))
    spec=model.backbone.preprocessing
    return raw.to(args.device),spec


def render(path,raw,panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,len(panels),squeeze=False,figsize=(4*len(panels),8))
    for i,score in enumerate(SCORES):
        vmax=max((float(np.maximum(p[2][score],0).max()) for p in panels),default=0)
        for ax,(title,rgb,maps) in zip(axes[i],panels):
            ax.imshow(rgb.detach().cpu().permute(1,2,0).clamp(0,1))
            if vmax>0: ax.imshow(np.maximum(maps[score],0),cmap='inferno',alpha=.6,vmin=0,vmax=vmax)
            ax.set_title(f'{score}: {title}');ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)


def gallery(output):
    import html
    images=sorted(output.rglob('*.png'))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8">'+''.join(
        f'<p>{html.escape(str(p.relative_to(output)))}</p><img loading="lazy" width="100%" src="{html.escape(p.relative_to(output).as_posix())}">' for p in images))


def task1(args,rows,protocol,configs):
    from .explain import gradcam
    selected=rows[:20] if args.command=='reference' else [r for r in rows if r['image_id'] in protocol['sample_image_ids']]
    stats=[]
    for condition in ('mixed','sd14','sdxl','flux'):
        for name,spec,loaded,saved in models(args,configs,42,condition):
            if args.command=='reference' and name!='resnet18': continue
            dest=args.output/variant_name(name,condition);dest.mkdir()
            for i,row in enumerate(selected):
                raw,prep=image(args,row,loaded['detection']);x=normalize(raw,prep.mean,prep.std)
                with torch.no_grad(): p=scores(loaded['detection'](x[None]),1)['probability'].item()
                target=int(p>=saved['detection']['threshold'])
                mean,patches=sliding_maps(loaded['detection'],x,target,return_patches=True)
                blur=sliding_maps(loaded['detection'],x,target,True)
                animal=sliding_maps(loaded['animal'],x,ANIMALS.index(row['animal']))
                cam={}
                for score in SCORES:
                    cam[score]=gradcam(loaded['detection'],x[None],target,
                        loaded['detection'].get_submodule(spec['cam_layer']),spec.get('cam_layout','nchw'),score=score)
                arrays={};record={**row,'model':name,'training_condition':condition,'prediction':target,'ai_probability':p}
                for score in SCORES:
                    suffix='' if score=='probability' else '_logit'
                    arrays['patches'+suffix]=patches[score]
                    for key,m in [('occlusion',mean),('blur_occlusion',blur),('animal_occlusion',animal),('gradcam',cam)]:
                        arrays[key+suffix]=m[score]
                    record['statistics'+suffix]={'task_comparison':compare_maps(mean[score],animal[score]),
                        'occlusion_fill_comparison':compare_maps(mean[score],blur[score]),
                        'method_comparison':compare_maps(mean[score],cam[score]),'concentration':concentration(mean[score])}
                    from .followup_core import sliding_masks
                    for mode,mask in [('pixel',None),('sliding',list(sliding_masks()))]:
                        key=f'{row["image_id"]}|{name}|{condition}|occlusion_mean.{mode}'
                        record['statistics'+suffix]['removal_'+mode]=removal(loaded['detection'],x,target,mean[score],key,mask,score)[score]
                record.update(record['statistics'])
                record['deletion']=record['statistics']['removal_pixel']
                if args.command=='task1':
                    gate=json.loads(args.preflight.read_text())
                    report=Path(gate['reports']['A' if name in configs[0]['models'] else 'B'])
                    old_dir=report/'explanations'/variant_name(name,condition)
                    matches=[p for p in old_dir.glob('*.json') if json.loads(p.read_text()).get('image_id')==row['image_id']]
                    if len(matches)!=1:raise ValueError('Original map identity missing')
                    with np.load(matches[0].with_suffix('.npz'),allow_pickle=False) as old:
                        for k in ('occlusion','blur_occlusion','animal_occlusion','gradcam'):
                            if not np.allclose(old[k],arrays[k],atol=1e-5,rtol=0):raise ValueError('Legacy probability map differs: '+k)
                stem=dest/f'{i:03d}';np.savez_compressed(str(stem)+'.npz',**arrays);write_json(str(stem)+'.json',record)
                render(str(stem)+'.png',raw,[('mean',raw,mean),('blur',raw,blur),('animal',raw,animal),('CAM',raw,cam)])
                stats.append(record)
            print('task1',name,condition,'complete',flush=True)
    write_json(args.output/'statistics.json',stats);gallery(args.output)


def evaluate(args,rows,configs,bank,gaussian=False):
    selected=rows[:20] if args.command=='reference' else [r for r in rows if r['split']=='test']
    variants=[('original',0,0,-1,0.)]+[('gaussian',0,0,-1,s) for s in SIGMAS] if gaussian else list(conditions())
    for seed in ([42] if args.command=='reference' else range(42,47)):
        for name,_,loaded,saved in models(args,configs,seed,'mixed'):
            if args.command=='reference' and name!='resnet18':continue
            dest=args.output/name/f'seed_{seed}';dest.mkdir(parents=True)
            records=[]
            for cond in variants:
                for start in range(0,len(selected),32):
                    rr=selected[start:start+32];batch=[]
                    for row in rr:
                        raw,prep=image(args,row,loaded['detection'])
                        batch.append(normalize(transform(raw,cond,bank,row['pair_id']),prep.mean,prep.std))
                    with torch.no_grad():
                        x=torch.stack(batch);dz=loaded['detection'](x);az=loaded['animal'](x)
                        ds=scores(dz,1);ats=scores(az,torch.tensor([ANIMALS.index(r['animal']) for r in rr],device=x.device))
                    for j,r in enumerate(rr):
                        records.append({**{k:r[k] for k in ('image_id','pair_id','source','animal')},'model':name,'seed':seed,
                            'condition':cond[0],'tile':cond[1],'offset':cond[2],'permutation':cond[3],'sigma':cond[4],
                            'probability':ds['probability'][j].item(),'logit':ds['logit'][j].item(),
                            'threshold':saved['detection']['threshold'],'prediction':int(ds['probability'][j]>=saved['detection']['threshold']),
                            'truth':int(r['source']!='real'),'animal_prediction':az[j].argmax().item(),
                            'animal_truth':ANIMALS.index(r['animal']),'animal_probability':ats['probability'][j].item(),
                            'animal_logit':ats['logit'][j].item()})
            rows_csv(dest/'predictions.csv',records)
            print('evaluation',name,seed,'complete',flush=True)


def examples(args,rows,bank):
    from PIL import ImageDraw
    pair=next(r['pair_id'] for r in rows if r['split']=='test')
    folder=args.output/'examples';folder.mkdir()
    variants=list(conditions())+[('gaussian',0,0,-1,s) for s in SIGMAS]
    for row in [r for r in rows if r['pair_id']==pair]:
        with Image.open(args.prepared/row['path']) as im:raw=to_tensor(im.convert('RGB'))
        for i,cond in enumerate(variants):
            x=transform(raw,cond,bank,pair)
            rgb=(x.clamp(0,1).permute(1,2,0).numpy()*255).round().astype(np.uint8)
            Image.fromarray(rgb).save(folder/f'{row["image_id"]}_{i:03d}.png')
    write_json(folder/'conditions.json',[dict(zip(('condition','tile','offset','permutation','sigma'),c)) for c in variants])
    gallery(args.output)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['permutations','task1','task2','task3','reference','task4','preflight','verify-reference','examples','package'])
    for key in ('prepared','run-a','run-b','config-a','config-b','permutations','task1-results','preflight','reference-check','training-code-record','report-a','report-b','reference','candidate','output'):
        p.add_argument('--'+key,type=Path,required=key in ('prepared','output'))
    p.add_argument('--device',default='cuda',help='PyTorch device (default: cuda)')
    return p


def main():
    args=parser().parse_args()
    if args.command=='permutations':bank_generate(args.prepared/'manifest.csv',args.output);return
    if args.command in ('package','verify-reference'):
        if git_metadata()['git_dirty'] is not False:raise ValueError('Commit the implementation before execution')
        from .followup_validation import package,compare_reference
        (package if args.command=='package' else compare_reference)(args);return
    for key in ('run_a','run_b','config_a','config_b','permutations'):
        if getattr(args,key) is None:raise ValueError(f'Missing input path: {key}')
    rows,protocol,configs=inputs(args)
    expected=Path(__file__).resolve().parents[1]/'configs/followup/SHA256SUMS'
    if not expected.exists() or expected.read_text().split()[0]!=sha(args.permutations):raise ValueError('Unrecognized permutation file')
    from .followup_validation import preflight,require_gate
    if args.command=='preflight':preflight(args,rows,protocol,configs);return
    require_gate(args)
    with np.load(args.permutations,allow_pickle=False) as bank:
        from . import followup_core
        metadata=json.loads(bytes(bank.zip.read('metadata.json')))
        if metadata['manifest_sha256']!=sha(args.prepared/'manifest.csv'):raise ValueError('Permutation manifest mismatch')
        followup_core.REMOVAL_SEEDS=metadata['removal_seeds']
        if args.command=='task1':task1(args,rows,protocol,configs)
        elif args.command=='reference':
            from .followup_analysis import perturbation_maps
            from .followup_training import train_random
            root=args.output
            for task in ('task1','task2','task3','task4'):
                args.output=root/task;args.output.mkdir()
                (args.output/'provenance.json').write_bytes((root/'provenance.json').read_bytes())
                if task=='task1':task1(args,rows,protocol,configs)
                elif task=='task4':train_random(args,rows,configs)
                else:
                    evaluate(args,rows,configs,bank,task=='task3')
                    from .followup_analysis import aggregate
                    aggregate(args.output)
                    args.task1_results=root/'task1'
                    perturbation_maps(args,rows,protocol,configs,bank,task=='task3')
            args.output=root
        elif args.command=='examples':
            examples(args,rows,bank)
        elif args.command in ('task2','task3'):
            from .followup_analysis import perturbation_maps,aggregate
            evaluate(args,rows,configs,bank,args.command=='task3')
            aggregate(args.output)
            perturbation_maps(args,rows,protocol,configs,bank,args.command=='task3')
        elif args.command=='task4':
            from .followup_training import train_random
            train_random(args,rows,configs)


if __name__=='__main__':main()
