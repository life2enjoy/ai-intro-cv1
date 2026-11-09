"""Read canonical and organized-dataset manifests without modifying source files."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

ANIMALS = ('dog', 'cat', 'deer', 'fox', 'bear', 'rabbit', 'squirrel', 'wolf')
SOURCES = {'real', 'sd14', 'sdxl', 'flux'}


def read_manifest(path):
    """Normalize generator→source, valid→val and synthesize absent image IDs.

    IDs use '<source>_<pair_id>' and do not depend on row order, file paths,
    splits or resizing. Existing image IDs are preserved. Extra columns survive.
    """
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if not headers or len(set(headers)) != len(headers) or any(not h for h in headers):
            raise ValueError('Manifest headers must be nonempty and unique')
        required = {'pair_id', 'path', 'split', 'animal'}
        if not required <= set(headers):
            raise ValueError(f'Missing columns: {required - set(headers)}')
        if not {'source', 'generator'} & set(headers):
            raise ValueError('Manifest needs a source or generator column')
        rows = []
        for line, raw in enumerate(reader, start=2):
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f'Malformed CSV row at line {line}')
            row = dict(raw)
            if 'source' in raw and 'generator' in raw and raw['source'] != raw['generator']:
                raise ValueError(f'Conflicting source/generator at line {line}')
            source = raw['source'] if 'source' in raw else raw['generator']
            if source not in SOURCES:
                raise ValueError(f'Unknown source/generator at line {line}: {source!r}')
            if any(not raw[key].strip() for key in required):
                raise ValueError(f'Empty required value at line {line}')
            if 'label' in raw and raw['label'] != ('real' if source == 'real' else 'ai'):
                raise ValueError(f'Label contradicts source/generator at line {line}')
            row['source'] = source
            row['split'] = 'val' if raw['split'] == 'valid' else raw['split']
            if 'image_id' not in headers:
                row['image_id'] = f"{source}_{raw['pair_id']}"
            if not row['image_id'].strip():
                raise ValueError(f'Empty image_id at line {line}')
            rows.append(row)
    if not rows:
        raise ValueError('Empty manifest')
    return rows


def inspect(path):
    from PIL import Image, ImageOps
    path = Path(path).resolve()
    rows = read_manifest(path)
    ids, paths, hashes, pairs = set(), set(), {}, defaultdict(list)
    for row in rows:
        if not row['image_id'] or not row['pair_id'] or row['image_id'] in ids:
            raise ValueError('Empty or duplicate image/pair ID')
        ids.add(row['image_id'])
        if row['split'] not in {'train', 'val', 'test'} or row['animal'] not in ANIMALS or row['source'] not in SOURCES:
            raise ValueError(f'Invalid labels: {row}')
        image_path = (path.parent / row['path']).resolve()
        if image_path in paths:
            raise ValueError(f'Duplicate path: {image_path}')
        paths.add(image_path)
        with Image.open(image_path) as image:
            rgb = ImageOps.exif_transpose(image).convert('RGB')
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest in hashes and hashes[digest] != row['split']:
            raise ValueError('Identical pixels across splits')
        hashes[digest] = row['split']
        pairs[row['pair_id']].append(row)
    for pair_id, members in pairs.items():
        if len({r['split'] for r in members}) != 1 or len({r['animal'] for r in members}) != 1:
            raise ValueError(f'Inconsistent pair: {pair_id}')
        if len({r['source'] for r in members}) != len(members):
            raise ValueError(f'Duplicate source in pair: {pair_id}')
    return rows, pairs
