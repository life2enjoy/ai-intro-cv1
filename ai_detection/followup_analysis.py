"""Maps and paired statistics for fixed follow-up conditions."""
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms.functional import normalize
from .followup_core import *
from .followup import image,models,render,gallery,rows_csv
from .experiment import metrics,write_json


def perturbation_maps(args,rows,protocol,configs,bank,gaussian=False):
    selected=rows[:20] if args.command=='reference' else [r for r in rows if r['image_id'] in protocol['sample_image_ids']]
    all_stats=[]
    for name,_,loaded,saved in models(args,configs,42,'mixed'):
        if args.command=='reference' and name!='resnet18':continue
        model=loaded['detection'];dest=args.output/name/'maps';dest.mkdir(parents=True)
        for index,row in enumerate(selected):
            raw,prep=image(args,row,model);x=normalize(raw,prep.mean,prep.std)
            with torch.no_grad(): target=int(scores(model(x[None]),1)['probability'].item()>=saved['detection']['threshold'])
            if gaussian:
                if args.task1_results is None:raise ValueError('Gaussian maps require --task1-results')
                previous=json.loads((args.task1_results/'provenance.json').read_text())
                current=json.loads((args.output/'provenance.json').read_text())
                for field in ('git','manifest_sha256','protocol_sha256','permutations_sha256','inputs'):
                    if previous[field]!=current[field]:raise ValueError('Original task1 maps provenance differs')
                legacy=args.task1_results/name
                files=list(legacy.glob('*.json'))
                match=[p for p in files if json.loads(p.read_text()).get('image_id')==row['image_id']]
                if len(match)!=1:raise ValueError('Missing or duplicate original task1 map')
                if json.loads(match[0].read_text())['prediction']!=target:raise ValueError('Original task1 target differs')
                with np.load(match[0].with_suffix('.npz')) as z:
                    original={s:z['occlusion'+('' if s=='probability' else '_logit')] for s in SCORES}
                panels=[('original',raw,original)];arrays={f'original_{s}':original[s] for s in SCORES};stats=[]
                for sigma in (1.,2.):
                    changed=transform(raw,('gaussian',0,0,-1,sigma),bank,row['pair_id'])
                    heat=sliding_maps(model,normalize(changed,prep.mean,prep.std),target)
                    for s in SCORES:
                        arrays[f'sigma_{sigma}_{s}']=heat[s]
                        stats.append({'sigma':sigma,'score':s,**compare_maps(original[s],heat[s]),
                                      'original_concentration':concentration(original[s]),'concentration':concentration(heat[s])})
                    panels.append((f'sigma={sigma}',changed,heat))
                stem=dest/f'{index:03d}';render(str(stem)+'.png',raw,panels)
                np.savez_compressed(str(stem)+'.npz',**arrays)
                record={**row,'model':name,'target':target,'statistics':stats};write_json(str(stem)+'.json',record);all_stats.append(record)
                continue
            for tile in (112,56,32,16):
                offset=tile//2;masks=list(cell_masks(tile,offset));g=224//tile
                base=drops(model,x,target,masks)
                arrays={f'original_{s}':base[s].reshape(g,g) for s in SCORES}
                dense=lambda a: torch.stack([m.float()*float(v) for v,m in zip(a,masks)]).sum(0).numpy()
                panels=[('original',raw,{s:dense(base[s]) for s in SCORES})];stats={s:[] for s in SCORES};restored={s:[] for s in SCORES}
                deletion={}
                for s in SCORES:
                    key=f'{row["image_id"]}|{name}|mixed|tile_{tile}.offset_{offset}.original.cells'
                    deletion[s]=removal(model,x,target,dense(base[s]),key,masks,s,base[s])[s]
                for p in range(3):
                    perm=bank[f'{row["pair_id"]}|tile|{tile}|{offset}'][p]
                    changed=shuffle(raw,perm,tile,offset);cx=normalize(changed,prep.mean,prep.std)
                    heat=drops(model,cx,target,masks)
                    back={s:heat[s][np.argsort(perm)] for s in SCORES}
                    for s in SCORES:
                        arrays[f'permutation_{p}_{s}']=heat[s].reshape(g,g)
                        arrays[f'restored_{p}_{s}']=back[s].reshape(g,g);restored[s].append(back[s])
                        key=f'{row["image_id"]}|{name}|mixed|tile_{tile}.offset_{offset}.permutation_{p}.cells'
                        stats[s].append({'permutation':p,'content':compare_maps(base[s],back[s]),
                            'position':compare_maps(base[s],heat[s]),'concentration':concentration(heat[s]),
                            'removal':removal(model,cx,target,dense(heat[s]),key,masks,s,heat[s])[s]})
                    if p==0:panels.extend([('shuffle 0',changed,{s:dense(heat[s]) for s in SCORES}),('restored 0',raw,{s:dense(back[s]) for s in SCORES})])
                def avg(comparisons):
                    return {k:float(np.mean(v)) if (v:=[c[k] for c in comparisons if c[k] is not None]) else None for k in ('spearman','iou')}
                record={**row,'model':name,'tile':tile,'offset':offset,'target':target,'insufficient_cells':tile==112,'statistics':{}}
                for s in SCORES:
                    import itertools
                    record['statistics'][s]={'permutations':stats[s],
                        'content':avg([v['content'] for v in stats[s]]),'position':avg([v['position'] for v in stats[s]]),
                        'between_permutations':avg([compare_maps(a,b) for a,b in itertools.combinations(restored[s],2)]),
                        'original_concentration':concentration(base[s]),'original_removal':deletion[s]}
                stem=dest/f'{index:03d}_tile_{tile}';np.savez_compressed(str(stem)+'.npz',**arrays)
                write_json(str(stem)+'.json',record);render(str(stem)+'.png',raw,panels);all_stats.append(record)
        gallery(dest)
    write_json(args.output/'statistics.json',all_stats);gallery(args.output)


def measure(rows):
    result=metrics([int(r['truth']) for r in rows],[float(r['probability']) for r in rows],float(rows[0]['threshold']))
    result['animal_accuracy']=float(np.mean([int(r['animal_prediction'])==int(r['animal_truth']) for r in rows]))
    for source in ('real','sd14','sdxl','flux'):
        subset=[r for r in rows if r['source']==source]
        result['animal_accuracy_'+source]=float(np.mean([int(r['animal_prediction'])==int(r['animal_truth']) for r in subset])) if subset else None
    for label,truth in [('real',0),('ai',1)]:
        subset=[r for r in rows if int(r['truth'])==truth]
        for score in SCORES:
            result[label+'_mean_'+score]=float(np.mean([float(r[score]) for r in subset])) if subset else None
    return result


def ratio(a,b):return float(a/b) if b!=0 else None


def retention(m,base):
    rd=ratio(m['auroc']-.5,base['auroc']-.5)
    ra=ratio(m['animal_accuracy']-.125,base['animal_accuracy']-.125)
    return {'R_det':rd,'R_animal':ra,'difference':rd-ra if rd is not None and ra is not None else None}


def aggregate(output):
    import csv
    from collections import defaultdict
    per_seed=[];ci=[]
    for path in sorted(Path(output).glob('*/seed_*/predictions.csv')):
        records=list(csv.DictReader(path.open()));groups=defaultdict(list)
        for r in records:groups[tuple(r[k] for k in ('condition','tile','offset','sigma','permutation'))].append(r)
        original=next(v for k,v in groups.items() if k[0]=='original');baseline=measure(original)
        for key,rows in groups.items():
            header=dict(zip(('condition','tile','offset','sigma','permutation'),key))
            for subgroup in ('all','sd14','sdxl','flux'):
                subset=rows if subgroup=='all' else [r for r in rows if r['source'] in ('real',subgroup)]
                m=measure(subset)
                per_seed.append({'model':rows[0]['model'],'seed':int(rows[0]['seed']),**header,'subgroup':subgroup,**m,
                                 **(retention(m,baseline) if subgroup=='all' else {})})
        if int(records[0]['seed'])==42:
            strata={}
            for r in original:strata.setdefault(r['animal'],set()).add(r['pair_id'])
            by_pair={key:{p:[r for r in rr if r['pair_id']==p] for ids in strata.values() for p in ids} for key,rr in groups.items()}
            original_key=next(k for k in groups if k[0]=='original')
            # Common draws for original, every permutation and both tasks.
            rng=np.random.default_rng(42);samples=defaultdict(list)
            for _ in range(2000):
                draw=[p for ids in strata.values() for p in rng.choice(sorted(ids),len(ids),replace=True)]
                bm=measure([r for p in draw for r in by_pair[original_key][p]])
                values=defaultdict(list)
                for key,pp in by_pair.items():
                    m=measure([r for p in draw for r in pp[p]])
                    values[key[:4]].append(retention(m,bm))
                for key,v in values.items():
                    for metric in ('R_det','R_animal','difference'):
                        a=[r[metric] for r in v if r[metric] is not None]
                        if a:samples[(key,metric)].append(float(np.mean(a)))
            for (key,metric),v in samples.items():ci.append({'model':records[0]['model'],**dict(zip(('condition','tile','offset','sigma'),key)),
                'metric':metric,'ci95':np.percentile(v,[2.5,97.5]).tolist(),'valid_repetitions':len(v)})
    rows_csv(Path(output)/'per_permutation.csv',per_seed)
    def summarize(data,groupkeys):
        groups=defaultdict(list)
        for r in data:groups[tuple(r[k] for k in groupkeys)].append(r)
        result=[]
        for key,rr in groups.items():
            out=dict(zip(groupkeys,key))
            for metric in rr[0]:
                if metric in groupkeys or metric in ('permutation','seed'):continue
                vals=[r.get(metric) for r in rr if isinstance(r.get(metric),(int,float))]
                if vals:out[metric+'_mean']=float(np.mean(vals));out[metric+'_std']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
            result.append(out)
        return result
    keys=('model','seed','condition','tile','offset','sigma','subgroup')
    seed_summary=summarize(per_seed,keys)
    write_json(Path(output)/'seed_summary.json',seed_summary);rows_csv(Path(output)/'seed_summary.csv',seed_summary)
    # Aggregate each seed's permutation mean, not its individual permutations.
    clean=[{k.removesuffix('_mean') if k.endswith('_mean') else k:v for k,v in r.items() if not k.endswith('_std')} for r in seed_summary]
    final=summarize(clean,tuple(k for k in keys if k!='seed'))
    write_json(Path(output)/'summary.json',final);rows_csv(Path(output)/'summary.csv',final)
    write_json(Path(output)/'bootstrap.json',ci)
