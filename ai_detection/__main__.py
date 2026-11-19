import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .manifest import ANIMALS, SOURCES, inspect


def prepare(manifest, output):
    import random
    from PIL import Image, ImageOps
    rows, pairs = inspect(manifest)
    if {r['split'] for r in rows} != {'train', 'val', 'test'}:
        raise ValueError('Preparation requires train, val and test splits')
    chosen = []
    rng = random.Random(42)
    for animal in ANIMALS:
        candidates = sorted(k for k, group in pairs.items() if group[0]['split'] == 'test'
                            and group[0]['animal'] == animal and {r['source'] for r in group} == SOURCES)
        if len(candidates) < 3:
            raise ValueError(f'{animal}: need 3 complete test pairs, found {len(candidates)}')
        chosen.extend(rng.sample(candidates, 3))
    train = [r for r in rows if r['split'] == 'train']
    real = sorted(r['image_id'] for r in train if r['source'] == 'real')
    ai = sorted(r['image_id'] for r in train if r['source'] != 'real')
    if not real or not ai:
        raise ValueError('Training requires real and generated images')
    if len(real) > 3 * len(ai):
        raise ValueError('More unique real images than 3:1 permits; select the training pool explicitly')
    repeated = (real * ((3 * len(ai) + len(real) - 1) // len(real)))[:3 * len(ai)]
    exposures = repeated + ai
    rng.shuffle(exposures)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = []
    for index, row in enumerate(rows):
        with Image.open(Path(manifest).resolve().parent / row['path']) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            w, h = image.size
            scale = 256 / min(w, h)
            image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
            x, y = (image.width - 224) // 2, (image.height - 224) // 2
            image = image.crop((x, y, x + 224, y + 224))
            target = f'{index:08d}.png'
            image.save(output / target)
        result.append({**row, 'path': target})
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    payload = {'sample_pair_ids': chosen,
               'sample_image_ids': [r['image_id'] for r in rows if r['pair_id'] in chosen],
               'train_exposures': exposures, 'exposure_counts': dict(Counter(exposures)),
               'manifest_sha256': hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
               'seeds': [42, 43, 44, 45, 46], 'representative_seed': 42, 'epochs': 30}
    payload['original_assets_sha256'] = {r['image_id']: hashlib.sha256((Path(manifest).resolve().parent / r['path']).read_bytes()).hexdigest() for r in rows}
    payload['canonical_manifest_sha256'] = hashlib.sha256((output / 'manifest.csv').read_bytes()).hexdigest()
    payload['assets_sha256'] = {r['image_id']: hashlib.sha256((output / r['path']).read_bytes()).hexdigest() for r in result}
    payload['geometry'] = {'resize_short_edge': 256, 'crop': [224, 224], 'interpolation': 'bilinear', 'format': 'RGB PNG', 'eval_geometry': 'identity'}
    (output / 'protocol.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['inspect', 'prepare', 'train', 'explain', 'compare', 'baseline', 'export', 'weights', 'evaluate'])
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--comparison', type=Path)
    parser.add_argument('--explanations', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--training-conditions', nargs='+', choices=['mixed','sd14','sdxl','flux'], help='metadata baseline training conditions; neural probes use config JSON')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--score',choices=['probability','logit','both'],default='probability',help='explain: preserve probability outputs; optionally add logit panels')
    args = parser.parse_args()
    if args.command == 'evaluate':
        if args.config is None or args.run_dir is None or args.output is None:
            parser.error('evaluate requires --config, --run-dir and --output')
        from .experiment import evaluate_run
        evaluate_run(args.config, args.run_dir, args.output)
        return
    if args.command == 'weights':
        if args.checkpoint is None:
            parser.error('weights requires --checkpoint')
        from .backbones import digest
        print(json.dumps({'path': str(args.checkpoint), 'sha256': digest(args.checkpoint)}, indent=2))
        return
    if args.command == 'export':
        if args.run_dir is None or args.output is None:
            parser.error('export requires --run-dir and --output')
        from .report import export
        print(export(args.run_dir, args.comparison, args.explanations, args.output))
        return
    if args.command == 'baseline':
        if args.manifest is None or args.output is None:
            parser.error('baseline requires --manifest and --output')
        from .baseline import run_baseline
        run_baseline(args.manifest, args.output, protocol=args.protocol, conditions=args.training_conditions)
        return
    if args.command == 'compare':
        if args.run_dir is None or args.output is None:
            parser.error('compare requires --run-dir and --output')
        from .compare import summarize
        summarize(args.run_dir, args.output)
        return
    if args.command == 'explain':
        if args.config is None or args.run_dir is None or args.output is None:
            parser.error('explain requires --config, --run-dir and --output')
        from .explain import export_run
        export_run(args.config, args.run_dir, args.output, **({'score':args.score} if args.score!='probability' else {}))
        return
    if args.command == 'train':
        if args.config is None or args.output is None:
            parser.error('train requires --config and --output')
        from .experiment import run
        run(args.config, args.output)
        return
    if args.manifest is None:
        parser.error('inspect/prepare require --manifest')
    if args.command == 'inspect':
        rows, pairs = inspect(args.manifest)
        print(json.dumps({'images': len(rows), 'pairs': len(pairs),
                          'splits': dict(Counter(r['split'] for r in rows))}, indent=2))
    else:
        if args.output is None:
            parser.error('prepare requires --output')
        prepare(args.manifest, args.output)


if __name__ == '__main__':
    main()
