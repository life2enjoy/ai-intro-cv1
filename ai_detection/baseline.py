"""Metadata-only logistic baseline; names, IDs and image pixels are never features."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from .manifest import inspect
from .conditions import configured_conditions, describe_conditions, task_directory
from .experiment import threshold, metrics, write_json, validate_protocol, detection_outcome


def features(path):
    path = Path(path)
    with Image.open(path) as image:
        tables = getattr(image, 'quantization', None)
        q = np.concatenate([np.array(v) for v in tables.values()]) if tables else np.array([])
        return [float(path.stat().st_size), float(image.width), float(image.height),
                float(q.mean()) if q.size else np.nan, float(q.std()) if q.size else np.nan,
                image.format or 'UNKNOWN']


def run_baseline(manifest, output, seeds=(42,43,44,45,46), protocol=None, conditions=None):
    manifest = Path(manifest).resolve()
    rows, _ = inspect(manifest)
    if protocol is None:
        protocol = manifest.parent / 'protocol.json'
    protocol_path = Path(protocol)
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    import hashlib
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    representation = 'original' if manifest_hash == protocol.get('manifest_sha256') else 'canonical'
    validate_protocol(manifest, rows, protocol, representation=representation)
    conditions = configured_conditions({'training_conditions': list(conditions) if conditions is not None else ['mixed']})
    condition_protocols = describe_conditions(rows, protocol, conditions)
    exposures = protocol['train_exposures']
    lookup = {r['image_id']: i for i, r in enumerate(rows) if r['split'] == 'train'}
    train = [lookup[i] for i in exposures]
    val = [i for i, r in enumerate(rows) if r['split'] == 'val']
    test = [i for i, r in enumerate(rows) if r['split'] == 'test']
    if not train or not val or not test: raise ValueError('Baseline needs all three splits')
    x = np.array([features(manifest.parent/r['path']) for r in rows], dtype=object)
    y = np.array([int(r['source'] != 'real') for r in rows])
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'provenance.json', {'manifest_sha256': manifest_hash,
        'protocol_sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        'representation': representation, 'features_only': 'file_metadata'})
    for seed in seeds:
        for condition in conditions:
            train = [lookup[i] for i in condition_protocols[condition]['train_exposures']]
            allowed_val = set(condition_protocols[condition]['validation_image_ids'])
            val = [i for i, row in enumerate(rows) if row['image_id'] in allowed_val]
            numerical = make_pipeline(SimpleImputer(strategy='constant',fill_value=0, add_indicator=True, keep_empty_features=True),StandardScaler())
            categorical = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            model = make_pipeline(ColumnTransformer([('numeric',numerical,list(range(5))),('format',categorical,[5])]),
                                  LogisticRegression(random_state=seed,max_iter=2000))
            model.fit(x[train],y[train])
            t = threshold(y[val],model.predict_proba(x[val])[:,1])
            p = model.predict_proba(x[test])[:,1]
            dest = output/f'seed_{seed}'/task_directory('detection', condition); dest.mkdir(parents=True)
            write_json(dest/'condition.json', condition_protocols[condition])
            records = [{**rows[i], 'model':output.name, 'seed':seed, 'task':'detection','training_condition':condition,'truth':int(y[i]),
                        'prediction':int(v>=t),'outcome':detection_outcome(y[i], v>=t),'threshold':t,'p_0':float(1-v),'p_1':float(v)} for i,v in zip(test,p)]
            with (dest/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            groups = {'all':np.ones(len(test),dtype=bool)}
            groups.update({s:np.array([rows[i]['source'] in {'real',s} for i in test]) for s in ('sd14','sdxl','flux')})
            groups['real'] = np.array([rows[i]['source'] == 'real' for i in test])
            from .manifest import ANIMALS
            groups.update({a:np.array([rows[i]['animal']==a for i in test]) for a in ANIMALS})
            write_json(dest/'metrics.json',{g:metrics(y[test][m],p[m],t) for g,m in groups.items() if m.any()})
            transformer=model.steps[0][1]
            write_json(dest/'baseline.json',{'threshold':t,'seed':seed,'features':['file_bytes','width','height','jpeg_q_mean','jpeg_q_std','format'],
                        'feature_names':transformer.get_feature_names_out().tolist(),
                        'coefficients':model.steps[1][1].coef_.tolist(), 'intercept':model.steps[1][1].intercept_.tolist(),
                        'train_exposures':len(train),'unique_train_images':len(set(train))})
