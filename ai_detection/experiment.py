"""Frozen linear probes with validation-only threshold selection."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

from animal_training.backbone import load_backbone
from animal_training.trainer import seed_everything
from .manifest import ANIMALS, inspect
from .conditions import configured_conditions, describe_conditions, condition_rows, task_directory


def write_json(path, value):
    import os
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def threshold(y, p):
    """Exact Macro-F1 threshold search in O(N log N), including both boundaries."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError('Threshold selection requires matching nonempty label/score vectors')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid binary validation labels/probabilities')
    order = np.argsort(p, kind='stable')
    sorted_p, sorted_y = p[order], y[order]
    candidates = np.unique(np.r_[0., p, np.nextafter(p.max(), np.inf), .5])
    below = np.searchsorted(sorted_p, candidates, side='left')
    prefix = np.r_[0, sorted_y.cumsum()]
    fn = prefix[below]
    tn = below - fn
    tp = y.sum() - fn
    fp = len(y) - y.sum() - tn
    pos_denom, neg_denom = 2*tp + fp + fn, 2*tn + fp + fn
    pos = np.divide(2*tp, pos_denom, out=np.zeros(len(candidates)), where=pos_denom > 0)
    neg = np.divide(2*tn, neg_denom, out=np.zeros(len(candidates)), where=neg_denom > 0)
    scores = (pos + neg) / 2
    best = max(range(len(candidates)), key=lambda i: (scores[i], -abs(candidates[i]-.5), -candidates[i]))
    return float(candidates[best])


def metrics(y, p, t):
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= t
    return {'n': len(y), 'real_n': int(sum(y == 0)), 'ai_n': int(sum(y == 1)),
            'ai_fraction': float(np.mean(y == 1)),
            'real_to_ai_ratio': float(sum(y == 0) / sum(y == 1)) if sum(y == 1) else None,
            'auroc': float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
            'ap': float(average_precision_score(y, p)) if len(set(y)) == 2 else None,
            'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
            'real_as_ai': float(pred[y == 0].mean()) if sum(y == 0) else None,
            'ai_as_real': float((~pred[y == 1]).mean()) if sum(y == 1) else None}


class Images(Dataset):
    def __init__(self, rows, root, spec, task, training=False, seed=42):
        self.rows, self.root, self.task, self.seed, self.epoch = rows, root, task, seed, 0
        self.transform = transforms.Compose(([
            transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if training else []) + [
            transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Separate RNG per image/occurrence: model execution cannot change augmentation.
        key = f'{self.seed}:{self.epoch}:{index}:{row["image_id"]}'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
            with Image.open(self.root / row['path']) as image:
                if image.size != (224, 224):
                    raise ValueError('Run prepare first; canonical images must be 224x224')
                x = self.transform(image.convert('RGB'))
        label = int(row['source'] != 'real') if self.task == 'detection' else ANIMALS.index(row['animal'])
        return x, label


class Probe(nn.Module):
    def __init__(self, backbone, classes):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = nn.Linear(backbone.feature_dim, classes)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        return self.head(self.backbone(x))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.extend(model(x.to(device)).softmax(1).cpu().tolist())
        ys.extend(y.tolist())
    if not ys:
        raise ValueError('Empty evaluation split')
    return np.array(ys), np.array(ps)


def run(config_path, output):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    manifest = Path(config['manifest']).resolve()
    rows, _ = inspect(manifest)
    protocol = json.loads((manifest.parent / 'protocol.json').read_text(encoding='utf-8'))
    validate_protocol(manifest, rows, protocol)
    import re
    if not config.get('models') or any(not re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in config['models']):
        raise ValueError('Model names must be simple directory identifiers')
    if config.get('epochs', 30) < 1 or not config.get('seeds', [42,43,44,45,46]):
        raise ValueError('Epochs and seeds must be nonempty')
    conditions = configured_conditions(config)
    condition_protocols = describe_conditions(rows, protocol, conditions)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    write_json(output / 'conditions.json', condition_protocols)
    (output / 'protocol.json').write_bytes((manifest.parent / 'protocol.json').read_bytes())
    (output / 'manifest.csv').write_bytes(manifest.read_bytes())
    from collections import Counter
    write_json(output / 'data_summary.json', {
        'classes': list(ANIMALS), 'detection_labels': {'real': 0, 'AI': 1},
        'splits': {split: {'unique_images': sum(r['split'] == split for r in rows),
            'by_animal': dict(Counter(r['animal'] for r in rows if r['split'] == split)),
            'by_source': dict(Counter(r['source'] for r in rows if r['split'] == split))}
            for split in ('train', 'val', 'test')},
        'train_unique_real': sum(r['split'] == 'train' and r['source'] == 'real' for r in rows),
        'train_exposure_counts': dict(Counter(protocol['train_exposures']))})
    import platform
    from animal_training.reporting import environment_metadata, git_metadata
    metadata = {'python': platform.python_version(), 'torch': torch.__version__,
                'git': git_metadata(), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                'protocol_sha256': hashlib.sha256((manifest.parent / 'protocol.json').read_bytes()).hexdigest()}
    metadata['conditions_sha256'] = hashlib.sha256((output/'conditions.json').read_bytes()).hexdigest()
    write_json(output / 'provenance.json', metadata)
    device = torch.device(config.get('device', 'cuda'))
    metadata['environment'] = environment_metadata(device)
    write_json(output / 'provenance.json', metadata)
    backbone_hashes = {}
    for name, spec in config['models'].items():
        for seed in config.get('seeds', [42, 43, 44, 45, 46]):
            jobs = [('detection', c) for c in conditions] + [('animal', 'real_only')]
            for task, condition in jobs:
                seed_everything(seed)
                backbone = load_backbone(spec['factory'], **spec.get('kwargs', {}))
                if 'checkpoint' in spec:
                    payload = torch.load(spec['checkpoint'], map_location='cpu', weights_only=True)
                    state = payload.get('model_state', payload)
                    state = {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}
                    backbone.load_state_dict(state, strict=True)
                if tuple(backbone.preprocessing.input_size) != (224, 224):
                    raise ValueError('This experiment requires a native 224-input backbone')
                state_hash = hashlib.sha256()
                for key, value in sorted(backbone.state_dict().items()):
                    state_hash.update(key.encode())
                    state_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
                actual_hash = state_hash.hexdigest()
                if name in backbone_hashes and backbone_hashes[name] != actual_hash:
                    raise ValueError(f'Backbone weights changed across tasks/seeds: {name}')
                backbone_hashes[name] = actual_hash
                backbone_provenance = {**getattr(backbone, 'provenance', {}),
                    'state_sha256': state_hash.hexdigest(), 'feature_dim': backbone.feature_dim,
                    'factory': spec, 'preprocessing': vars(backbone.preprocessing),
                    'effective_geometry': protocol.get('geometry'), 'detection_labels': {'real': 0, 'AI': 1},
                    'animal_labels': {animal: i for i, animal in enumerate(ANIMALS)},
                    'probe_training_condition': condition}
                model = Probe(backbone, 2 if task == 'detection' else 8).to(device)
                train = [r for r in rows if r['split'] == 'train']
                if task == 'detection':
                    lookup = {r['image_id']: r for r in train}
                    train = [lookup[i] for i in condition_protocols[condition]['train_exposures']]
                else:
                    train = [r for r in train if r['source'] == 'real']
                split_rows = {'train': train, **{s: [r for r in rows if r['split'] == s] for s in ('val', 'test')}}
                if task == 'detection':
                    split_rows['val'] = condition_rows(rows, condition, 'val')
                datasets = {s: Images(rr, manifest.parent, backbone.preprocessing, task, s == 'train', seed) for s, rr in split_rows.items()}
                loaders = {s: DataLoader(ds, batch_size=config.get('batch_size', 32), shuffle=s == 'train',
                             generator=torch.Generator().manual_seed(seed)) for s, ds in datasets.items()}
                dest = output / name / f'seed_{seed}' / task_directory(task, condition)
                dest.mkdir(parents=True)
                write_json(dest / 'backbone.json', backbone_provenance)
                if task == 'detection':
                    write_json(dest / 'condition.json', condition_protocols[condition])
                optimizer = torch.optim.Adam(model.head.parameters(), lr=config.get('learning_rate', .001))
                best, history = -1., []
                for epoch in range(config.get('epochs', 30)):
                    datasets['train'].epoch = epoch
                    model.train()
                    for x, y in loaders['train']:
                        optimizer.zero_grad()
                        loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Non-finite training loss')
                        loss.backward()
                        optimizer.step()
                    y, p = predict(model, loaders['val'], device)
                    t = threshold(y, p[:, 1]) if task == 'detection' else None
                    score = f1_score(y, p[:, 1] >= t if t is not None else p.argmax(1),
                                     labels=list(range(p.shape[1])), average='macro', zero_division=0)
                    history.append({'epoch': epoch+1, 'val_macro_f1': float(score), 'threshold': t})
                    if score > best:
                        best = score
                        temporary = dest / 'best.pt.tmp'
                        torch.save({'model_state': model.state_dict(), 'threshold': t, 'epoch': epoch+1,
                                    'factory': spec, 'task': task, 'seed': seed, 'training_condition': condition}, temporary)
                        temporary.replace(dest / 'best.pt')
                    write_json(dest / 'history.json', history)
                saved = torch.load(dest / 'best.pt', map_location=device, weights_only=True)
                model.load_state_dict(saved['model_state'])
                write_evaluation(model, loaders['test'], split_rows['test'], device, saved, dest, name, seed, task)
                print(f'{name} seed={seed} task={task} condition={condition} complete', flush=True)


def write_evaluation(model, loader, test_rows, device, saved, dest, name, seed, task):
    y, p = predict(model, loader, device)
    records = []
    for row, label, probs in zip(test_rows, y, p):
        records.append({**row, 'model': name, 'seed': seed, 'task': task,
                        'training_condition': saved.get('training_condition', 'mixed' if task == 'detection' else 'real_only'),
                        'truth': int(label), 'prediction': int(probs[1] >= saved['threshold']) if task == 'detection' else int(probs.argmax()),
                        'threshold': saved['threshold'], **{f'p_{i}': float(v) for i, v in enumerate(probs)}})
    if task == 'detection':
        for row in records:
            row['outcome'] = detection_outcome(row['truth'], row['prediction'])
    with (dest / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    result = {}
    groups = {'all': np.ones(len(y), dtype=bool)}
    groups.update({a: np.array([r['animal'] == a for r in test_rows]) for a in ANIMALS})
    groups.update({s: np.array([(r['source'] in {'real', s} if task == 'detection' else r['source'] == s) for r in test_rows]) for s in ('sd14', 'sdxl', 'flux')})
    groups['real'] = np.array([r['source'] == 'real' for r in test_rows])
    for group, mask in groups.items():
        if mask.any():
            result[group] = metrics(y[mask], p[mask, 1], saved['threshold']) if task == 'detection' else {'n': int(mask.sum()), 'accuracy': float(accuracy_score(y[mask], p[mask].argmax(1)))}
    write_json(dest / 'metrics.json', result)


def restore(saved, device):
    import importlib
    import inspect as inspect_module
    seed_everything(saved['seed'])
    spec = saved['factory']
    module, factory = spec['factory'].split(':')
    kwargs = dict(spec.get('kwargs', {}))
    if 'pretrained' in inspect_module.signature(getattr(importlib.import_module(module), factory)).parameters:
        kwargs['pretrained'] = False
    backbone = load_backbone(spec['factory'], **kwargs)
    model = Probe(backbone, 2 if saved['task'] == 'detection' else 8).to(device)
    model.load_state_dict(saved['model_state'], strict=True)
    return model.eval()


def evaluate_run(config_path, run_dir, output):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    manifest = Path(config['manifest']).resolve()
    rows, _ = inspect(manifest)
    protocol = json.loads((manifest.parent/'protocol.json').read_text(encoding='utf-8'))
    validate_protocol(manifest, rows, protocol)
    test = [r for r in rows if r['split'] == 'test']
    device = torch.device(config.get('device', 'cuda'))
    output = Path(output)
    verify_run_inputs(run_dir, manifest)
    paths = sorted(Path(run_dir).glob('*/seed_*/*/best.pt'))
    if not paths: raise ValueError('No trained checkpoints')
    output.mkdir(parents=True, exist_ok=False)
    for path in paths:
        saved = torch.load(path,map_location=device,weights_only=True)
        model = restore(saved,device)
        dataset = Images(test,manifest.parent,model.backbone.preprocessing,saved['task'])
        loader = DataLoader(dataset,batch_size=config.get('batch_size',32))
        dest=output/path.relative_to(run_dir).parent;dest.mkdir(parents=True)
        name=path.parts[-4]
        write_evaluation(model,loader,test,device,saved,dest,name,saved['seed'],saved['task'])


def validate_protocol(manifest, rows, protocol, representation='canonical'):
    if representation not in {'canonical', 'original'}:
        raise ValueError('Unknown data representation')
    expected = protocol.get('canonical_manifest_sha256' if representation == 'canonical' else 'manifest_sha256')
    if expected and expected != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('Manifest does not match the frozen protocol')
    expected_assets = protocol.get('assets_sha256' if representation == 'canonical' else 'original_assets_sha256', {})
    for row in rows:
        if expected_assets and expected_assets.get(row['image_id']) != hashlib.sha256((manifest.parent / row['path']).read_bytes()).hexdigest():
            raise ValueError(f"Prepared image has changed: {row['image_id']}")
    train = {r['image_id']:r for r in rows if r['split']=='train'}
    exposures=protocol['train_exposures']
    if not exposures or any(i not in train for i in exposures):
        raise ValueError('Training exposures must reference train images only')
    real=sum(train[i]['source']=='real' for i in exposures)
    if real != 3*(len(exposures)-real):
        raise ValueError('Training exposure ratio must be 3:1')
    ai=[i for i in exposures if train[i]['source']!='real']
    if len(set(ai)) != len(ai) or set(ai) != {i for i,r in train.items() if r['source']!='real'}:
        raise ValueError('All training AI images must occur exactly once')
    selected=protocol['sample_image_ids']
    test={r['image_id'] for r in rows if r['split']=='test'}
    if len(set(selected))!=len(selected) or not set(selected)<=test:
        raise ValueError('Explanation sample must be unique test IDs')

    if 'sample_pair_ids' in protocol:
        from collections import Counter
        chosen_pairs = protocol['sample_pair_ids']
        sample_rows = [r for r in rows if r['image_id'] in selected]
        if len(chosen_pairs) != 24 or len(set(chosen_pairs)) != 24 or len(selected) != 96:
            raise ValueError('Common sample must contain 24 unique pairs / 96 images')
        paired = {pair: [r for r in rows if r['pair_id'] == pair] for pair in chosen_pairs}
        if {r['image_id'] for group in paired.values() for r in group} != set(selected):
            raise ValueError('Common sample IDs do not match selected pairs')
        for group in paired.values():
            if len(group) != 4 or {r['source'] for r in group} != {'real','sd14','sdxl','flux'}:
                raise ValueError('Common sample must use complete four-image pairs')
        counts = Counter(r['animal'] for r in sample_rows)
        if counts != Counter({a: 12 for a in ANIMALS}):
            raise ValueError('Common sample must contain three pairs per animal')


def verify_run_inputs(run_dir, manifest):
    provenance = json.loads((Path(run_dir) / 'provenance.json').read_text(encoding='utf-8'))
    if 'conditions_sha256' in provenance and provenance['conditions_sha256'] != hashlib.sha256((Path(run_dir)/'conditions.json').read_bytes()).hexdigest():
        raise ValueError('Frozen training input has changed: conditions.json')
    for key, path in [('manifest_sha256', manifest), ('protocol_sha256', manifest.parent / 'protocol.json')]:
        if provenance[key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Frozen training input has changed: {path.name}')


def detection_outcome(truth, prediction):
    return {(0,0): 'real_correct', (1,1): 'ai_correct',
            (0,1): 'real_as_ai', (1,0): 'ai_as_real'}[(int(truth), int(prediction))]
