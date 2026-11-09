"""Probe training conditions, separate from a backbone's historical Seen status."""
import random
from collections import Counter

CONDITIONS = ('mixed', 'sd14', 'sdxl', 'flux')


def configured_conditions(config):
    conditions = config.get('training_conditions', ['mixed'])
    if not isinstance(conditions, list) or not conditions or len(set(conditions)) != len(conditions) or any(c not in CONDITIONS for c in conditions):
        raise ValueError(f'training_conditions must be a unique nonempty list from {CONDITIONS}')
    return conditions


def task_directory(task, condition='mixed'):
    return task if task != 'detection' or condition == 'mixed' else f'detection_{condition}'


def variant_name(model, condition):
    return model if condition == 'mixed' else f'{model}__train_{condition}'


def condition_rows(rows, condition, split):
    return [r for r in rows if r['split'] == split and
            (condition == 'mixed' or r['source'] in {'real', condition})]


def exposure_ids(rows, protocol, condition):
    if condition == 'mixed':
        return list(protocol['train_exposures'])
    train = condition_rows(rows, condition, 'train')
    real = sorted(r['image_id'] for r in train if r['source'] == 'real')
    ai = sorted(r['image_id'] for r in train if r['source'] == condition)
    if not real or not ai:
        raise ValueError(f'{condition}: training requires real and selected generator images')
    if len(real) > 3 * len(ai):
        raise ValueError(f'{condition}: cannot retain all unique reals at 3:1; select the training pool explicitly')
    repeated = (real * ((3*len(ai)+len(real)-1)//len(real)))[:3*len(ai)]
    ids = repeated + ai
    random.Random(42).shuffle(ids)
    return ids


def describe_conditions(rows, protocol, conditions):
    result = {}
    for condition in conditions:
        ids = exposure_ids(rows, protocol, condition)
        lookup = {r['image_id']: r for r in rows if r['split'] == 'train'}
        val = condition_rows(rows, condition, 'val')
        if not val or not any(r['source'] == 'real' for r in val) or not any(r['source'] != 'real' for r in val):
            raise ValueError(f'{condition}: validation requires real and included generator images')
        if condition == 'mixed':
            included = sorted({r['source'] for r in rows if r['split']=='train' and r['source']!='real'})
        else:
            included = [condition]
        result[condition] = {'train_exposures': ids, 'exposure_counts': dict(Counter(ids)),
            'unique_train_images': len(set(ids)),
            'unique_train_real': len({i for i in ids if lookup[i]['source']=='real'}),
            'unique_train_ai': len({i for i in ids if lookup[i]['source']!='real'}), 'real_exposures': sum(lookup[i]['source']=='real' for i in ids),
            'ai_exposures': sum(lookup[i]['source']!='real' for i in ids),
            'included_generators': included, 'validation_image_ids': [r['image_id'] for r in val],
            'validation_sources': dict(Counter(r['source'] for r in val))}
    return result
