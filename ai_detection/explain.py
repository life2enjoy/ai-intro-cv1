"""Model-independent occlusion and explicitly configured Grad-CAM."""
import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur
from scipy.stats import spearmanr


def probability(model, x, target):
    return model(x).softmax(1)[:, target]


def target_score(model,x,target,score='probability'):
    if score=='probability':return probability(model,x,target)
    if score=='logit':
        from .followup_core import scores
        return scores(model(x),target)['logit']
    raise ValueError('Unknown explanation score')


@torch.no_grad()
def occlusion(model, x, target, blur=False, score='probability'):
    if x.shape != (1, 3, 224, 224):
        raise ValueError('Expected one normalized 224x224 RGB input')
    model.eval()
    base = target_score(model, x, target, score).item()
    fill = gaussian_blur(x, [31, 31], [8., 8.]) if blur else x.mean((-2, -1), keepdim=True).expand_as(x)
    total = torch.zeros((224, 224), device=x.device)
    count = torch.zeros_like(total)
    patches = []
    for top in range(0, 193, 16):
        for left in range(0, 193, 16):
            masked = x.clone()
            masked[:, :, top:top+32, left:left+32] = fill[:, :, top:top+32, left:left+32]
            drop = base - target_score(model, masked, target, score).item()
            total[top:top+32, left:left+32] += drop
            count[top:top+32, left:left+32] += 1
            patches.append((top, left, drop))
    return (total/count).cpu().numpy(), np.array(patches)


def gradcam(model, x, target, layer, layout='nchw', score='probability'):
    activation = []
    handle = layer.register_forward_hook(lambda m, a, out: activation.append(out))
    try:
        with torch.enable_grad():
            model.eval()
            if score == 'probability':
                value = probability(model, x.detach().requires_grad_(True), target)
            elif score == 'logit':
                from .followup_core import scores
                value = scores(model(x.detach().requires_grad_(True)), target)['logit']
            else:
                raise ValueError('Unknown Grad-CAM score')
            a = activation[0]
            g, = torch.autograd.grad(value.sum(), a)
            if layout == 'tokens':
                a, g = a[:, 1:], g[:, 1:]
                n = int(a.shape[1] ** .5)
                a, g = (v.transpose(1, 2).reshape(1, -1, n, n) for v in (a, g))
            elif layout == 'sequence':
                a, g = (v.transpose(0, 1)[:, 1:] for v in (a, g))
                n = int(a.shape[1] ** .5)
                a, g = (v.transpose(1, 2).reshape(1, -1, n, n) for v in (a, g))
            elif layout == 'nhwc':
                a, g = (v.permute(0, 3, 1, 2) for v in (a, g))
            elif layout != 'nchw':
                raise ValueError('Unknown CAM layout')
            heat = (g.mean((-2, -1), keepdim=True) * a).sum(1, keepdim=True).relu()
            heat = torch.nn.functional.interpolate(heat, (224, 224), mode='bilinear', align_corners=False)
            return heat[0, 0].detach().cpu().numpy()
    finally:
        handle.remove()


def top_mask(a):
    a = np.asarray(a)
    if not np.isfinite(a).all():
        raise ValueError('Contribution map must contain finite values')
    if np.ptp(a) == 0:
        return None
    flat = a.ravel()
    positive = np.flatnonzero(flat > 0)
    n = int(np.ceil(.2 * flat.size))
    if len(positive) < n:
        return None
    selected = positive[np.argsort(flat[positive], kind='stable')[-n:]]
    mask = np.zeros(flat.size, dtype=bool); mask[selected] = True
    return mask.reshape(a.shape)


def compare_maps(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('Maps must have the same nonempty shape')
    ma, mb = top_mask(a), top_mask(b)
    constant = np.ptp(a) == 0 or np.ptp(b) == 0
    return {'spearman': None if constant else float(spearmanr(a.ravel(), b.ravel()).statistic),
            'iou': None if ma is None or mb is None else float((ma & mb).sum() / (ma | mb).sum()),
            'spearman_reason': 'constant_map' if constant else None,
            'iou_reason': 'constant_map' if constant else ('insufficient_positive_pixels' if ma is None or mb is None else None)}


@torch.no_grad()
def deletion(model, x, target, heat, repeats=100, score='probability'):
    model.eval()
    mask = top_mask(heat)
    if mask is None:
        return {'reason': 'constant_map' if np.ptp(heat) == 0 else 'insufficient_positive_pixels'}
    base = target_score(model, x, target, score).item()
    fill = x.mean((-2, -1), keepdim=True).expand_as(x)
    def drop(m):
        m = torch.as_tensor(m, device=x.device)[None, None]
        return base - target_score(model, torch.where(m, fill, x), target, score).item()
    rng = np.random.default_rng(42)
    random_drops = []
    for _ in range(repeats):
        m = np.zeros(mask.size, dtype=bool)
        m[rng.choice(mask.size, int(mask.sum()), replace=False)] = True
        random_drops.append(drop(m.reshape(mask.shape)))
    return {'top_drop': drop(mask), 'random_drops': random_drops, 'random_mean': float(np.mean(random_drops))}


def export_run(config_path, run_dir, output, score='probability'):
    """Explain representative seed, saving numeric maps and comparison figures."""
    if score=='logit':score='both'
    if score not in ('probability','both'):raise ValueError('Choose probability or both; probability names are preserved')
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .experiment import Images, write_json, restore, validate_protocol, verify_run_inputs, detection_outcome
    from .manifest import inspect
    from .conditions import configured_conditions, task_directory, variant_name
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    manifest = Path(config['manifest']).resolve()
    rows, _ = inspect(manifest)
    verify_run_inputs(run_dir, manifest)
    protocol = json.loads((manifest.parent / 'protocol.json').read_text(encoding='utf-8'))
    validate_protocol(manifest, rows, protocol)
    selected = set(protocol['sample_image_ids'])
    rows = [r for r in rows if r['image_id'] in selected]
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    import hashlib
    write_json(output / 'provenance.json', {
        'training_inputs': json.loads((Path(run_dir) / 'provenance.json').read_text(encoding='utf-8')),
        'run_config_sha256': hashlib.sha256((Path(run_dir)/'config.json').read_bytes()).hexdigest(),
        'sample_image_ids': protocol['sample_image_ids'], 'representative_seed': 42,
        **({'score_mode':score} if score!='probability' else {})})
    index, all_stats = [], []
    import html
    device = torch.device(config.get('device', 'cuda'))
    jobs = [(name, spec, condition) for name, spec in config['models'].items() for condition in configured_conditions(config)]
    for name, spec, condition in jobs:
        label = variant_name(name, condition)
        models, checkpoints = {}, {}
        for task in ('detection', 'animal'):
            checkpoint = torch.load(Path(run_dir) / name / 'seed_42' / task_directory(task, condition) / 'best.pt', map_location=device, weights_only=True)
            if task == 'detection' and checkpoint.get('training_condition', 'mixed') != condition:
                raise ValueError('Explanation condition differs from trained checkpoint')
            model = restore(checkpoint, device)
            if checkpoint['factory'] != spec:
                raise ValueError('Explanation model config differs from trained checkpoint')
            models[task], checkpoints[task] = model.eval(), checkpoint
        # D requires exactly the same fixed backbone for both heads.
        for key, value in models['detection'].backbone.state_dict().items():
            if not torch.equal(value, models['animal'].backbone.state_dict()[key]):
                raise ValueError('C/D backbone weights differ')
        dataset = Images(rows, manifest.parent, models['detection'].backbone.preprocessing, 'animal')
        dest = output / label; dest.mkdir()
        for i, row in enumerate(rows):
            x, animal = dataset[i]; x = x[None].to(device)
            with torch.no_grad():
                p = probability(models['detection'], x, 1).item()
            target = int(p >= checkpoints['detection']['threshold'])
            heat, patches = occlusion(models['detection'], x, target)
            blurred, _ = occlusion(models['detection'], x, target, blur=True)
            animal_heat, _ = occlusion(models['animal'], x, animal)
            arrays = {'occlusion': heat, 'blur_occlusion': blurred, 'animal_occlusion': animal_heat, 'patches': patches}
            stats = {'image_id': row['image_id'], 'model': label, 'backbone': name, 'training_condition': condition, 'source': row['source'],
                     'ai_probability': p, 'prediction': target, 'pair_id': row['pair_id'], 'animal': row['animal'],
                     'outcome': detection_outcome(row['source'] != 'real', target),
                     'correct': target == int(row['source'] != 'real'),
                     'target_label': 'AI' if target else 'real', 'animal_target': row['animal'],
                     'task_comparison': compare_maps(heat, animal_heat),
                     'occlusion_fill_comparison': compare_maps(heat, blurred),
                     'deletion': deletion(models['detection'], x, target, heat)}
            panels = [('Occlusion (mean)', heat), ('Occlusion (blur)', blurred), (f'Animal: {row["animal"]} (true class)', animal_heat)]
            if spec.get('cam_layer'):
                cam = gradcam(models['detection'], x, target, models['detection'].get_submodule(spec['cam_layer']), spec.get('cam_layout', 'nchw'))
                arrays['gradcam'] = cam
                stats['method_comparison'] = compare_maps(heat, cam)
                panels.append(('Grad-CAM', cam))
            else:
                stats['gradcam_unavailable'] = 'cam_layer not configured'
            if score=='both':
                extra=[]
                for key,task_name,t,blur_fill in [('occlusion','detection',target,False),('blur_occlusion','detection',target,True),('animal_occlusion','animal',animal,False)]:
                    value,positions=occlusion(models[task_name],x,t,blur=blur_fill,score='logit')
                    arrays[key+'_logit']=value;extra.append((key+' (logit)',value))
                    if key=='occlusion':arrays['patches_logit']=positions
                if spec.get('cam_layer'):
                    value=gradcam(models['detection'],x,target,models['detection'].get_submodule(spec['cam_layer']),spec.get('cam_layout','nchw'),score='logit')
                    arrays['gradcam_logit']=value;extra.append(('Grad-CAM (logit)',value))
                stats['task_comparison_logit']=compare_maps(arrays['occlusion_logit'],arrays['animal_occlusion_logit'])
                stats['occlusion_fill_comparison_logit']=compare_maps(arrays['occlusion_logit'],arrays['blur_occlusion_logit'])
                stats['deletion_logit']=deletion(models['detection'],x,target,arrays['occlusion_logit'],score='logit')
                if 'gradcam_logit' in arrays:stats['method_comparison_logit']=compare_maps(arrays['occlusion_logit'],arrays['gradcam_logit'])
                panels.extend(extra)
            from PIL import Image
            with Image.open(manifest.parent / row['path']) as image:
                rgb = np.asarray(image.convert('RGB'))
            if score=='both':
                half=len(panels)//2
                fig,grid=plt.subplots(2,half+1,figsize=(4*(half+1),8),squeeze=False)
                axes=[grid[0,0],*grid[0,1:],*grid[1,1:]]
                grid[1,0].imshow(rgb);grid[1,0].axis('off')
            else:
                fig, axes = plt.subplots(1, len(panels)+1, figsize=(4*(len(panels)+1), 4))
            axes[0].imshow(rgb); axes[0].set_title(f'{row["image_id"]} ({row["source"]})\nP(AI)={p:.3f}, predicted={"AI" if target else "real"}')
            for ax, (title, data) in zip(axes[1:], panels):
                ax.imshow(rgb)
                positive = np.maximum(data, 0)
                if positive.max() > 0:
                    ax.imshow(positive, cmap='inferno', alpha=.6, vmin=0, vmax=positive.max())
                ax.set_title(title)
            for ax in axes: ax.axis('off')
            stem = f'{i:03d}'
            fig.tight_layout(); fig.savefig(dest / f'{stem}.png', dpi=160); plt.close(fig)
            np.savez_compressed(dest / f'{stem}.npz', **arrays)
            write_json(dest / f'{stem}.json', stats)
            index.append(f'<p>{html.escape(label)}: {html.escape(row["image_id"])} ({stats["outcome"]})</p><img loading="lazy" width="100%" src="{label}/{stem}.png">')
            all_stats.append(stats)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>A–D explanations</title>'+''.join(index), encoding='utf-8')
    write_json(output / 'statistics.json', all_stats)
