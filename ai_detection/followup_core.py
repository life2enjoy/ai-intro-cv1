"""Fixed numerical definitions for the November 2026 follow-up protocol."""
import hashlib
import itertools
import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur
from .explain import compare_maps

SCORES = ('probability', 'logit')
TILES = (112, 56, 32, 16, 8, 4)
SIGMAS = (.5, 1., 1.5, 2., 3., 4.)
REMOVAL_SEEDS = None


def keyed_seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def scores(z, target):
    targets = torch.as_tensor(target, device=z.device).expand(z.shape[0])
    chosen = z.gather(1, targets[:, None]).squeeze(1)
    others = z.clone().scatter(1, targets[:, None], -torch.inf)
    return {'probability': z.softmax(1).gather(1, targets[:, None]).squeeze(1),
            'logit': chosen - others.logsumexp(1)}


def permutations(pair, tile=None, offset=0):
    rng = np.random.default_rng(keyed_seed(f'{pair}|pixel' if tile is None else f'{pair}|tile|{tile}|{offset}'))
    if tile is None:
        return np.array([rng.permutation(224*224) for _ in range(5)], dtype=np.uint16)
    n = (224//tile)**2
    if n == 4:
        choices = [p for p in itertools.permutations(range(4)) if all(i != p[i] for i in range(4))]
        return np.array([choices[i] for i in rng.choice(9, 5, replace=False)], dtype=np.uint16)
    result = []
    while len(result) < 5:
        p = rng.permutation(n)
        if np.any(p == np.arange(n)) or any(np.array_equal(p, q) for q in result):
            continue
        result.append(p)
    return np.asarray(result, dtype=np.uint16)


def tiles(x, tile, offset):
    g = 224//tile
    y = torch.roll(x, (-offset, -offset), (-2, -1))
    return y.reshape(3, g, tile, g, tile).permute(1, 3, 0, 2, 4).reshape(g*g, 3, tile, tile)


def untile(y, tile, offset):
    g = 224//tile
    x = y.reshape(g, g, 3, tile, tile).permute(2, 0, 3, 1, 4).reshape(3, 224, 224)
    return torch.roll(x, (offset, offset), (-2, -1))


def shuffle(x, p, tile=None, offset=0):
    if tile is None:
        return x.reshape(3, -1)[:, np.asarray(p, dtype=np.int64)].reshape_as(x)
    return untile(tiles(x, tile, offset)[np.asarray(p, dtype=np.int64)], tile, offset)


def boundary_blur(x, tile, offset):
    blurred = gaussian_blur(x, [7, 7], [1., 1.])
    mask = torch.zeros((224, 224), dtype=torch.bool, device=x.device)
    for line in range(offset if offset else tile, 224, tile):
        mask[max(0,line-2):min(224,line+2), :] = True
        mask[:, max(0,line-2):min(224,line+2)] = True
    return torch.where(mask[None], blurred, x)


def conditions():
    yield ('original', 0, 0, -1, 0.)
    for tile in TILES:
        for offset in (0, tile//2):
            for p in range(5):
                yield ('tile', tile, offset, p, 0.)
    for p in range(5):
        yield ('pixel', 0, 0, p, 0.)
    for tile in (32, 8):
        for offset in (0, tile//2):
            yield ('boundary', tile, offset, -1, 0.)
            for p in range(5):
                yield ('tile_boundary', tile, offset, p, 0.)


def transform(x, condition, bank, pair):
    kind, tile, offset, p, sigma = condition
    if kind in ('tile', 'tile_boundary', 'pixel'):
        key = f'{pair}|pixel' if kind == 'pixel' else f'{pair}|tile|{tile}|{offset}'
        x = shuffle(x, bank[key][p], None if kind == 'pixel' else tile, offset)
    if kind in ('boundary', 'tile_boundary'):
        x = boundary_blur(x, tile, offset)
    if kind == 'gaussian':
        k = 2*int(np.ceil(3*sigma))+1
        x = gaussian_blur(x, [k,k], [sigma,sigma])
    return x


def concentration(a):
    a = np.maximum(np.asarray(a), 0).ravel()
    return float(np.sort(a)[-int(np.ceil(.2*a.size)):].sum()/a.sum()) if a.sum() > 0 else None


def sliding_masks():
    for top in range(0,193,16):
        for left in range(0,193,16):
            m = torch.zeros((224,224), dtype=torch.bool)
            m[top:top+32,left:left+32] = True
            yield m


def cell_masks(tile, offset):
    n = (224//tile)**2
    for i in range(n):
        t = torch.zeros((n,3,tile,tile), dtype=torch.bool)
        t[i] = True
        yield untile(t,tile,offset)[0]


@torch.no_grad()
def drops(model, x, target, masks, blur=False):
    model.eval()
    base = scores(model(x[None]), target)
    fill = gaussian_blur(x,[31,31],[8.,8.]) if blur else x.mean((-2,-1),keepdim=True).expand_as(x)
    values = {s: [] for s in SCORES}
    # Consume generators in chunks: pixel deletion must not materialize 100 RGB images.
    iterator = iter(masks)
    while True:
        group = list(itertools.islice(iterator,32))
        if not group:
            break
        batch = torch.stack([torch.where(m.to(x.device)[None], fill, x) for m in group])
        result = scores(model(batch),target)
        for s in SCORES:
            values[s].extend((base[s]-result[s]).cpu().tolist())
    return {s: np.array(v,dtype=np.float32) for s,v in values.items()}


def sliding_maps(model,x,target,blur=False,return_patches=False):
    masks = list(sliding_masks())
    d = drops(model,x,target,masks,blur)
    count = np.stack([m.numpy() for m in masks]).sum(0,dtype=np.float32)
    maps = {s: sum(v*m.numpy().astype(np.float32) for v,m in zip(d[s],masks))/count for s in SCORES}
    if return_patches:
        positions=[(t,l) for t in range(0,193,16) for l in range(0,193,16)]
        return maps,{s:np.array([(t,l,float(v)) for (t,l),v in zip(positions,d[s])]) for s in SCORES}
    return maps


def removal(model,x,target,heat,key,masks=None,score_name=None,cell_values=None):
    from .explain import top_mask
    if masks is None:
        selected = top_mask(heat)
        if selected is None:
            return {s:{'reason': 'constant_map' if np.ptp(heat)==0 else 'insufficient_positive_pixels'} for s in ([score_name] if score_name else SCORES)}
        k = int(selected.sum()); n = selected.size
        def mask(indices):
            m = torch.zeros(n,dtype=torch.bool); m[indices] = True
            return m.reshape(224,224)
        top = torch.from_numpy(selected)
    else:
        n = len(masks)
        values = [np.asarray(heat)[m.numpy()].mean() for m in masks] if cell_values is None else cell_values
        order = np.argsort(-np.array(values),kind='stable')
        top = torch.zeros((224,224),dtype=torch.bool); k = 0
        for i in order:
            top |= masks[i]; k += 1
            if (cell_values is None and top.sum().item() > .2*224*224) or (cell_values is not None and k == int(np.ceil(.2*n))):
                break
        def mask(indices):
            return torch.stack([masks[i] for i in indices]).any(0)
    # Each score has its own prescribed random draws.
    result = {}
    for score in ([score_name] if score_name else SCORES):
        rng = np.random.default_rng(REMOVAL_SEEDS[key+'|'+score] if REMOVAL_SEEDS is not None else keyed_seed(key+'|'+score))
        generated = (mask(rng.choice(n,k,replace=False)) for _ in range(100))
        v = drops(model,x,target,itertools.chain([top],generated))[score]
        p95 = float(np.percentile(v[1:],95))
        result[score] = {'top_drop':float(v[0]),'random_drops':v[1:].tolist(),
                         'random_mean':float(v[1:].mean()),'random_p95':p95,
                         'passed':bool(v[0]>p95),'selected_count':k}
    return result
