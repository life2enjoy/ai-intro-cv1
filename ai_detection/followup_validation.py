"""Fail-closed hand-off checks, reference comparison and weight-free packaging."""
import csv
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
from .experiment import evaluate_run,write_json
from .followup import sha


def preflight(args,rows,protocol,configs):
    if args.training_code_record is None:
        raise ValueError('--training-code-record must identify the reviewed A dirty training state')
    review=json.loads(args.training_code_record.read_text())
    if review.get('confirmed') is not True or not review.get('actual_code_description'):
        raise ValueError('Training code state has not been confirmed by the original operator')
    checks=[];checkpoint_hashes={}
    for label,run,cfg,report in [('A',args.run_a,args.config_a,args.report_a),('B',args.run_b,args.config_b,args.report_b)]:
        if report is None:raise ValueError('Both original full reports are required')
        reeval=args.output/label
        effective=json.loads(cfg.read_text());effective['device']=args.device;effective['manifest']=str((args.prepared/'manifest.csv').resolve())
        effective_path=args.output/f'effective_{label}.json';write_json(effective_path,effective)
        evaluate_run(effective_path,run,reeval)
        for checkpoint in run.glob('*/seed_*/*/best.pt'):checkpoint_hashes[str(checkpoint.resolve())]=sha(checkpoint)
        predictions=list(reeval.rglob('predictions.csv'))
        expected_count=len(json.loads(cfg.read_text())['models'])*25
        if len(predictions)!=expected_count:raise ValueError('Incomplete original checkpoint collection')
        for prediction in predictions:
            expected=report/'runs'/prediction.relative_to(reeval)
            if not expected.is_file() or prediction.read_bytes()!=expected.read_bytes():
                raise ValueError(f'Original predictions differ: {expected}')
            checks.append({'path':str(expected),'sha256':sha(expected)})
        from .conditions import variant_name
        for name in json.loads(cfg.read_text())['models']:
            for condition in ('mixed','sd14','sdxl','flux'):
                folder=report/'explanations'/variant_name(name,condition)
                records=list(folder.glob('*.json'))
                ids=[json.loads(p.read_text()).get('image_id') for p in records]
                if len(ids)!=96 or set(ids)!=set(protocol['sample_image_ids']) or any(not p.with_suffix('.npz').is_file() for p in records):
                    raise ValueError(f'Full original numerical maps missing: {folder}')
    write_json(args.output/'verified.json',{'passed':True,'checks':checks,'checkpoint_hashes':checkpoint_hashes,'training_code_record':review,
        'reports':{'A':str(args.report_a.resolve()),'B':str(args.report_b.resolve())},'input_provenance':json.loads((args.output/'provenance.json').read_text())})


def require_gate(args):
    if args.preflight is None:raise ValueError('Run preflight first and supply --preflight verified.json')
    gate=json.loads(args.preflight.read_text())
    if gate.get('passed') is not True:raise ValueError('Preflight failed')
    args._checkpoint_hashes=gate['checkpoint_hashes']
    old=gate['input_provenance'];now=json.loads((args.output/'provenance.json').read_text())
    for key in ('manifest_sha256','protocol_sha256','permutations_sha256','git','inputs'):
        if old[key]!=now[key]:raise ValueError(f'Preflight no longer applies: {key}')
    if args.command not in ('reference','examples'):
        if args.reference_check is None:raise ValueError('Reproduce the developer reference first; supply --reference-check')
        check=json.loads(args.reference_check.read_text())
        if check.get('passed') is not True:raise ValueError('Reference reproduction failed')
        if check['commit']!=now['git']['git_commit_hash']:raise ValueError('Reference code commit differs')
        if check.get('candidate_environment')!=now['environment']:raise ValueError('Environment changed since reference reproduction')
        for k in ('manifest_sha256','protocol_sha256','permutations_sha256','inputs'):
            if check.get('candidate_inputs',{}).get(k)!=now[k]:raise ValueError('Inputs changed since reference reproduction')


def compare_reference(args):
    if args.reference is None or args.candidate is None:raise ValueError('Supply --reference and --candidate')
    from .followup_contract import validate_reference
    validate_reference(args.reference,args.prepared)
    validate_reference(args.candidate,args.prepared)
    args.output.mkdir(parents=True,exist_ok=False)
    compared=[];errors=[]
    json_maximum=[0.]
    def compare(a,b,label,tolerance=5e-5):
        if isinstance(a,dict):
            if not isinstance(b,dict) or a.keys()!=b.keys():errors.append(label+': keys');return
            for k in a:compare(a[k],b[k],label+'/'+k,tolerance)
        elif isinstance(a,list):
            if not isinstance(b,list) or len(a)!=len(b):errors.append(label+': length');return
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,label+f'/{i}',tolerance)
        elif isinstance(a,(int,float)) and not isinstance(a,bool):
            if isinstance(b,(int,float)) and np.isfinite([a,b]).all():json_maximum[0]=max(json_maximum[0],abs(a-b))
            if not isinstance(b,(int,float)) or not np.isfinite([a,b]).all():errors.append(label)
            elif any(k in label.split('/')[-1] for k in ('probability','logit','p_','drop')):
                if abs(a-b)>1e-5:errors.append(label)
            elif round(a,4)!=round(b,4):errors.append(label)
        elif a!=b:errors.append(label)
    paths=[p for p in args.reference.rglob('*') if p.suffix in ('.json','.npz','.csv') and p.name not in ('provenance.json','config.json') and not p.name.startswith('config_seed_')]
    for p in paths:
        q=args.candidate/p.relative_to(args.reference);label=p.relative_to(args.reference).as_posix()
        if not q.exists():errors.append(label+': missing');continue
        maximum=0.
        if p.suffix=='.npz':
            with np.load(p,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
                if set(a.files)!=set(b.files):errors.append(label+': arrays');continue
                for key in a.files:
                    if a[key].shape!=b[key].shape:errors.append(label+'/'+key+': shape');continue
                    delta=np.abs(a[key]-b[key]);maximum=max(maximum,float(delta.max(initial=0)))
                    if not np.isfinite(delta).all() or maximum>1e-5:errors.append(label+'/'+key)
        elif p.suffix=='.json':
            json_maximum[0]=0.
            compare(json.loads(p.read_text()),json.loads(q.read_text()),label)
            maximum=json_maximum[0]
        else:
            a=list(csv.DictReader(p.open()));b=list(csv.DictReader(q.open()))
            if len(a)!=len(b):errors.append(label+': rows');continue
            for i,(x,y) in enumerate(zip(a,b)):
                if x.keys()!=y.keys():errors.append(label+': columns');break
                for k in x:
                    try:
                        delta=abs(float(x[k])-float(y[k]));maximum=max(maximum,delta)
                        if not np.isfinite(delta) or (round(float(x[k]),4)!=round(float(y[k]),4) if p.name in ('summary.csv','seed_summary.csv','per_permutation.csv','per_seed.csv') else delta>1e-5):errors.append(f'{label}/{i}/{k}')
                    except (ValueError,TypeError):
                        if x[k]!=y[k]:errors.append(f'{label}/{i}/{k}')
        compared.append({'path':label,'maximum_absolute_error':maximum})
    provenance=json.loads((args.reference/'provenance.json').read_text())
    candidate=json.loads((args.candidate/'provenance.json').read_text())
    if provenance['git']['git_commit_hash']!=candidate['git']['git_commit_hash']:errors.append('Different code commits')
    if not paths:errors.append('Empty reference')
    record={'passed':not errors,'commit':provenance['git']['git_commit_hash'],'compared':compared,'errors':errors,'candidate_environment':candidate['environment'],
        'reference_path':str(args.reference.resolve()),'candidate_path':str(args.candidate.resolve()),
        'candidate_inputs':{k:candidate[k] for k in ('manifest_sha256','protocol_sha256','permutations_sha256','inputs')}}
    write_json(args.output/'reference_check.json',record)
    if errors:raise ValueError('Reference differs; see reference_check.json')


def package(args):
    required=['task1','task2','task3','task4','reference_check.json','execution.log']
    source=args.candidate
    if source is None:raise ValueError('Supply --candidate handoff root')
    if any(not (source/k).exists() for k in required):raise ValueError('Incomplete handoff root')
    if not json.loads((source/'reference_check.json').read_text()).get('passed'):raise ValueError('Reference check has not passed')
    from .followup_contract import validate_task
    provenances=[]
    for task in required[:4]:
        validate_task(source/task,task,args.prepared)
        provenances.append(json.loads((source/task/'provenance.json').read_text()))
    check=json.loads((source/'reference_check.json').read_text())
    for provenance in provenances:
        if check['commit']!=provenance['git']['git_commit_hash']:raise ValueError('Mixed code commits in handoff')
        if provenance['permutations_sha256']!=sha(args.permutations):raise ValueError('Wrong permutation archive')
        for key in ('manifest_sha256','protocol_sha256','permutations_sha256','inputs'):
            if provenance[key]!=check['candidate_inputs'][key]:raise ValueError('Mixed reference/task inputs')
    if args.output.exists():raise FileExistsError(args.output)
    files=[p for p in source.rglob('*') if p.is_file() and p.suffix not in ('.pt','.pth') and 'weights' not in p.relative_to(source).parts]
    with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        sums=[]
        for p in sorted(files):
            rel=p.relative_to(source).as_posix();z.write(p,rel);sums.append(f'{sha(p)}  {rel}')
        z.write(args.permutations,'permutations.npz');sums.append(f'{sha(args.permutations)}  permutations.npz')
        z.writestr('SHA256SUMS','\n'.join(sums)+'\n')
