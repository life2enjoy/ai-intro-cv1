"""Random controls delegate unchanged training to the original experiment runner."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from animal_training.backbone import load_backbone
from animal_training.trainer import seed_everything
from .experiment import run,Probe,Images,restore,write_json
from .manifest import inspect
from .followup import rows_csv


@torch.no_grad()
def diagnostic(model,dataset,device):
    losses=[];features=[]
    for x,y in DataLoader(dataset,batch_size=32):
        x=x.to(device);y=y.to(device)
        f=model.backbone(x)
        if not torch.isfinite(f).all():raise FloatingPointError('Random features contain NaN/Inf')
        features.append(f.cpu())
        losses.extend(torch.nn.functional.cross_entropy(model.head(f),y,reduction='none').cpu().tolist())
    f=torch.cat(features)
    if torch.equal(f,f[0].expand_as(f)):raise ValueError('Random features are constant across images')
    return float(np.mean(losses))


def train_random(args,rows,configs):
    original=configs[0]; reference=args.command=='reference'
    for seed in ([42] if reference else range(42,47)):
        config=json.loads(json.dumps(original));config['manifest']=str((args.prepared/'manifest.csv').resolve())
        config['device']=args.device;config['seeds']=[seed];config['training_conditions']=['mixed']
        config['models']={'random_'+n:{**spec,'kwargs':{**spec.get('kwargs',{}),'pretrained':False}}
            for n,spec in original['models'].items() if not reference or n=='resnet18'}
        if any('checkpoint' in s for s in config['models'].values()):raise ValueError('Random controls cannot use checkpoint initialization')
        configpath=args.output/f'config_seed_{seed}.json';write_json(configpath,config)
        # This does not consume the training RNG: run() reseeds before every initialization.
        initial={}
        if seed==42:
            for name,spec in config['models'].items():
                for task in ('detection','animal'):
                    seed_everything(seed);model=Probe(load_backbone(spec['factory'],**spec['kwargs']),2 if task=='detection' else 8).to(args.device).eval()
                    rr=[r for r in rows if r['split']=='train']
                    if task=='detection':
                        lookup={r['image_id']:r for r in rr};protocol=json.loads((args.prepared/'protocol.json').read_text())
                        rr=[lookup[k] for k in protocol['train_exposures']]
                    else:rr=[r for r in rr if r['source']=='real']
                    ds=Images(rr,args.prepared,model.backbone.preprocessing,task)
                    initial[name,task]=(diagnostic(model,ds,args.device),rr)
                    del model
        dest=args.output/f'seed_{seed}';run(configpath,dest)
        if seed==42:
            checks=[]
            for (name,task),(before,rr) in initial.items():
                saved=torch.load(dest/name/f'seed_{seed}'/task/'best.pt',map_location=args.device,weights_only=True)
                model=restore(saved,args.device)
                after=diagnostic(model,Images(rr,args.prepared,model.backbone.preprocessing,task),args.device)
                checks.append({'model':name,'task':task,'initial_loss':before,'best_loss':after,'passed':after<before})
                del model
            write_json(args.output/'diagnostics.json',checks)
            if not all(r['passed'] for r in checks):raise ValueError('Random-control loss did not decrease; stop and contact the team')
    summary=[]
    for seed in ([42] if reference else range(42,47)):
        for name in config['models']:
            base=name.removeprefix('random_')
            record={'model':base,'seed':seed}
            for prefix,root,modelname in [('random',args.output/f'seed_{seed}',name),('imagenet',args.run_a,base)]:
                path=root/modelname/f'seed_{seed}'
                m=json.loads((path/'detection/metrics.json').read_text())
                a=json.loads((path/'animal/metrics.json').read_text())
                h=json.loads((path/'detection/history.json').read_text());best=max(h,key=lambda v:v['val_macro_f1'])
                for metric in ('auroc','ap','accuracy','real_as_ai','ai_as_real'):record[prefix+'_'+metric]=m['all'][metric]
                for src in ('sd14','sdxl','flux'):record[prefix+'_auroc_'+src]=m[src]['auroc']
                for src in ('all','real','sd14','sdxl','flux'):record[prefix+'_animal_accuracy_'+src]=a[src]['accuracy']
                record[prefix+'_best_val_macro_f1']=best['val_macro_f1'];record[prefix+'_best_epoch']=best['epoch']
            from .followup_analysis import ratio
            record['error_ratio']=ratio(1-record['random_auroc'],1-record['imagenet_auroc'])
            record['ladder']=ratio(record['random_auroc']-.69,record['imagenet_auroc']-.69)
            summary.append(record)
    rows_csv(args.output/'per_seed.csv',summary)
    result=[]
    for model in sorted({r['model'] for r in summary}):
        rr=[r for r in summary if r['model']==model];item={'model':model}
        for k in rr[0]:
            if k in ('model','seed'):continue
            values=[r[k] for r in rr if r[k] is not None]
            item[k+'_mean']=float(np.mean(values)) if values else None
            item[k+'_std']=float(np.std(values,ddof=1)) if len(values)>1 else None
        result.append(item)
    rows_csv(args.output/'summary.csv',result);write_json(args.output/'summary.json',result)
    write_json(args.output/'bootstrap.json',{name.removeprefix('random_'):random_bootstrap(args,name.removeprefix('random_')) for name in config['models']})


def random_bootstrap(args,model):
    import csv
    from collections import defaultdict
    from .experiment import metrics
    pairs={};strata={}
    datasets={}
    for label,root,name in [('random',args.output/'seed_42','random_'+model),('imagenet',args.run_a,model)]:
        p=root/name/'seed_42'
        detection=list(csv.DictReader((p/'detection/predictions.csv').open()))
        animal={r['image_id']:r for r in csv.DictReader((p/'animal/predictions.csv').open())}
        datasets[label]={}
        for r in detection:
            r['animal_correct']=int(animal[r['image_id']]['prediction'])==int(animal[r['image_id']]['truth'])
            datasets[label].setdefault(r['pair_id'],[]).append(r)
            if label=='random':strata.setdefault(r['animal'],set()).add(r['pair_id'])
    rng=np.random.default_rng(42);values=defaultdict(list)
    for _ in range(2000):
        draw=[p for ids in strata.values() for p in rng.choice(sorted(ids),len(ids),replace=True)]
        measures={}
        for label,lookup in datasets.items():
            rr=[r for p in draw for r in lookup[p]]
            def calc(sub):return metrics([int(r['truth']) for r in sub],[float(r['p_1']) for r in sub],float(sub[0]['threshold']))
            m=calc(rr);measures[label]=m
            for k in ('auroc','ap','accuracy','real_as_ai','ai_as_real'):values[label+'_'+k].append(m[k])
            for src in ('sd14','sdxl','flux'):
                values[label+'_auroc_'+src].append(calc([r for r in rr if r['source'] in ('real',src)])['auroc'])
            for src in ('all','real','sd14','sdxl','flux'):
                sub=rr if src=='all' else [r for r in rr if r['source']==src]
                values[label+'_animal_accuracy_'+src].append(float(np.mean([r['animal_correct'] for r in sub])))
        from .followup_analysis import ratio
        for k,v in [('error_ratio',ratio(1-measures['random']['auroc'],1-measures['imagenet']['auroc'])),
                    ('ladder',ratio(measures['random']['auroc']-.69,measures['imagenet']['auroc']-.69))]:
            if v is not None:values[k].append(v)
    return {k:{'ci95':np.percentile(v,[2.5,97.5]).tolist(),'valid_repetitions':len(v)} for k,v in values.items()}
