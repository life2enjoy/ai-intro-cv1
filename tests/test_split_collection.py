"""Handoff validation uses synthetic lightweight reports, not expensive model fits."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.collect_split_results import collect

ROOT=Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def fixture(root, role):
    root.mkdir()
    config=json.loads((ROOT/f'configs/detection/worker_{role}.json').read_text())
    config['device']='cpu'
    frozen={'manifest.csv':b'image_id\nfixture\n','protocol.json':json.dumps({'sample_image_ids':[f'i_{i}' for i in range(96)]}).encode(),'conditions.json':b'{"fixture":true}'}
    provenance={'git':{'git_commit_hash':'a'*40,'git_dirty':False},
                **{key:hashlib.sha256(frozen[file]).hexdigest() for key,file in [('manifest_sha256','manifest.csv'),('protocol_sha256','protocol.json'),('conditions_sha256','conditions.json')]}}
    write_json(root/'runs/config.json',config)
    write_json(root/'runs/provenance.json',provenance)
    for name,value in frozen.items():(root/'runs'/name).write_bytes(value)
    predictions='image_id\n'+''.join(f'test_{i}\n' for i in range(440))
    for model in config['models']:
        for seed in config['seeds']:
            for task in ('detection','detection_sd14','detection_sdxl','detection_flux','animal'):
                target=root/'runs'/model/f'seed_{seed}'/task
                write_json(target/'history.json',[{}]*30)
                write_json(target/'metrics.json',{'fixture':True})
                write_json(target/'backbone.json',{'fixture':True})
                (target/'predictions.csv').write_text(predictions)
        for condition in config['training_conditions']:
            variant=model if condition=='mixed' else f'{model}__train_{condition}'
            for i in range(96):
                path=root/'explanations'/variant/f'{i:03d}.json'
                write_json(path,{'image_id':f'i_{i}'})
                path.with_suffix('.png').write_bytes(b'fixture-image')
                path.with_suffix('.npz').write_bytes(b'fixture-numeric-map')
    write_json(root/'explanations/provenance.json',{'training_inputs':provenance,'run_config_sha256':hashlib.sha256((root/'runs/config.json').read_bytes()).hexdigest()})
    if role=='B':
        for name in ('metadata_before','metadata_after'):
            for seed in config['seeds']:
                for task in ('detection','detection_sd14','detection_sdxl','detection_flux'):
                    target=root/'runs'/name/f'seed_{seed}'/task
                    for filename in ('metrics.json','baseline.json','condition.json'):write_json(target/filename,{'fixture':True})
                    (target/'predictions.csv').write_text(predictions)
    write_json(root/'checksums.json',{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()})


class SplitCollectionTests(unittest.TestCase):
    def test_complete_reports_collect_without_fabricating_inference_provenance(self):
        all_models=json.loads((ROOT/'configs/detection/all_models.json').read_text())['models']
        a_models=json.loads((ROOT/'configs/detection/worker_A.json').read_text())['models']
        b_models=json.loads((ROOT/'configs/detection/worker_B.json').read_text())['models']
        self.assertEqual((len(a_models),len(b_models)),(6,3))
        self.assertFalse(set(a_models) & set(b_models))
        self.assertEqual({**a_models,**b_models},all_models)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture(root/'A','A');fixture(root/'B','B')
            result=collect(root/'A',root/'B',root/'combined')
            self.assertEqual(len(list(result.glob('*/seed_*/detection*/predictions.csv'))),220)
            self.assertEqual(len(list(result.glob('*/seed_*/animal/predictions.csv'))),45)
            self.assertTrue((result/'source_runs/A/config.json').is_file())
            self.assertTrue((result/'source_runs/B/config.json').is_file())
            self.assertFalse((result/'provenance.json').exists())
            self.assertFalse((result/'explanations').exists())
            with self.assertRaises(FileExistsError):collect(root/'A',root/'B',result)

    def test_mismatched_settings_and_missing_maps_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture(root/'A','A');fixture(root/'B','B')
            config_path=root/'B/runs/config.json';original=config_path.read_bytes()
            config=json.loads(original);config['epochs']=29;write_json(config_path,config)
            with self.assertRaisesRegex(ValueError,'settings differ'):collect(root/'A',root/'B',root/'bad')
            self.assertFalse((root/'bad').exists())
            config_path.write_bytes(original)
            checksums_path=root/'B/checksums.json';checksums=json.loads(checksums_path.read_text())
            target=next((root/'B/explanations').glob('*/*.png'))
            del checksums[target.relative_to(root/'B').as_posix()]
            target.unlink();write_json(checksums_path,checksums)
            with self.assertRaisesRegex(ValueError,'missing PNG/NPZ'):collect(root/'A',root/'B',root/'incomplete')
            self.assertFalse((root/'incomplete').exists())
