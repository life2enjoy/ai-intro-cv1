import unittest
import numpy as np
import torch
from torch import nn
from ai_detection.experiment import threshold, metrics, Probe
from ai_detection.explain import occlusion, gradcam, compare_maps
from animal_training.dummy import create_backbone


class DetectionTests(unittest.TestCase):
    def test_threshold_and_missing_class(self):
        y, p = [0, 0, 1, 1], [.1, .2, .3, .4]
        t = threshold(y, p)
        self.assertEqual(metrics(y, p, t)['macro_f1'], 1.)
        self.assertIsNone(metrics([0], [.2], t)['auroc'])
        self.assertEqual(metrics(y, p, t)['real_to_ai_ratio'], 1.)
        self.assertEqual(metrics(y, p, t)['ai_fraction'], .5)

    def test_threshold_matches_exhaustive_search(self):
        from sklearn.metrics import f1_score
        rng = np.random.default_rng(9)
        for count in (1, 2, 8, 30):
            for _ in range(5):
                y = rng.integers(0, 2, count)
                p = np.round(rng.random(count), 1)
                candidates = np.unique(np.r_[0., p, np.nextafter(max(p), np.inf), .5])
                expected = max(candidates, key=lambda t: (
                    f1_score(y, p >= t, labels=[0,1], average='macro', zero_division=0), -abs(t-.5), -t))
                self.assertEqual(threshold(y,p),expected)

    def test_frozen_backbone_and_cam(self):
        torch.manual_seed(42)
        backbone = create_backbone()
        model = Probe(backbone, 2)
        original = {k: v.clone() for k, v in backbone.state_dict().items()}
        model.train()
        self.assertFalse(backbone.training)
        x = torch.rand(1, 3, 224, 224)
        optimizer = torch.optim.Adam(model.head.parameters())
        model(x).sum().backward(); optimizer.step()
        for k, v in backbone.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))
        heat = gradcam(model, x, 1, backbone.encoder[0])
        self.assertEqual(heat.shape, (224, 224))
        self.assertTrue(np.isfinite(heat).all())

    def test_occlusion_fixed_target(self):
        class Signal(nn.Module):
            def forward(self, x):
                score = x[:, :, :32, :32].mean((1, 2, 3))
                return torch.stack((-score, score), 1)
        x = torch.zeros(1, 3, 224, 224); x[:, :, :32, :32] = 1
        heat, patches = occlusion(Signal(), x, 1)
        self.assertGreater(heat[0, 0], heat[-1, -1])
        self.assertEqual(len(patches), 169)
        self.assertIsNone(compare_maps(np.zeros((2, 2)), np.ones((2, 2)))['spearman'])
        result = compare_maps(np.ones((4, 4)), np.ones((4, 4)))
        self.assertIsNone(result['iou'])
        self.assertEqual(result['iou_reason'], 'constant_map')


class ArtifactTests(unittest.TestCase):
    def test_weight_digest_and_strict_mapping(self):
        import tempfile
        from pathlib import Path
        from ai_detection.backbones import digest, load_weights
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'weights.pth'
            torch.save({'state_dict':{'module._orig_mod.fc.weight':torch.ones(2, 3)}},path)
            self.assertEqual(list(load_weights(path,digest(path))), ['fc.weight'])
            with self.assertRaisesRegex(ValueError,'mismatch'):
                load_weights(path,'0'*64)

    def test_preparation_and_metadata_baseline(self):
        import tempfile, csv, json
        from pathlib import Path
        from PIL import Image
        from ai_detection.__main__ import ANIMALS, SOURCES, prepare, inspect
        from ai_detection.baseline import run_baseline
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rows=[]
            for split, count in [('train',1),('val',1),('test',3)]:
                for animal in ANIMALS:
                    for pair in range(count):
                        for source in sorted(SOURCES):
                            i=len(rows)
                            # Unique pixel content in each image, including after resizing.
                            rgb=np.random.default_rng(i).integers(0,256,(240,260,3),dtype=np.uint8)
                            Image.fromarray(rgb).save(root/f'{i}.png')
                            rows.append({'image_id':str(i),'pair_id':f'{split}_{animal}_{pair}',
                                         'path':f'{i}.png','split':split,'animal':animal,'source':source})
            manifest=root/'raw.csv'
            # User's organized dataset: no image_id/source; validation is 'valid'.
            organized = [{'pair_id': r['pair_id'], 'path': r['path'],
                'split': 'valid' if r['split']=='val' else r['split'], 'animal': r['animal'],
                'generator': r['source'], 'label': 'real' if r['source']=='real' else 'ai',
                'width': 260, 'height': 240, 'orientation': 'landscape'} for r in rows]
            with manifest.open('w', newline='', encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(organized[0]));w.writeheader();w.writerows(organized)
            before = manifest.read_bytes()
            prepare(manifest,root/'prepared')
            protocol=json.loads((root/'prepared/protocol.json').read_text())
            self.assertEqual(len(protocol['sample_image_ids']),96)
            self.assertEqual(manifest.read_bytes(), before)
            normalized, _ = inspect(manifest)
            lookup={r['image_id']:r for r in normalized}
            self.assertTrue(all(r['image_id']==f"{r['source']}_{r['pair_id']}" for r in normalized))
            labels=[lookup[i]['source']=='real' for i in protocol['train_exposures']]
            self.assertEqual(sum(labels),3*(len(labels)-sum(labels)))
            inspect(root/'prepared/manifest.csv')
            run_baseline(root/'prepared/manifest.csv',root/'metadata',seeds=[42])
            metrics=json.loads((root/'metadata/seed_42/detection/metrics.json').read_text())
            self.assertEqual(metrics['all']['n'],96)
            self.assertEqual(metrics['sd14']['n'],48)
            run_baseline(manifest, root/'metadata_original', seeds=[42], protocol=root/'prepared/protocol.json')
            from ai_detection.experiment import validate_protocol
            prepared_rows, _ = inspect(root/'prepared/manifest.csv')
            self.assertEqual({r['image_id'] for r in normalized},{r['image_id'] for r in prepared_rows})
            self.assertEqual({r['width'] for r in prepared_rows},{'260'})
            self.assertTrue(all(r['generator']==r['source'] for r in prepared_rows))
            self.assertNotIn('valid',{r['split'] for r in prepared_rows})
            broken = {**protocol, 'sample_image_ids': protocol['sample_image_ids'][:-1]}
            with self.assertRaisesRegex(ValueError, '96 images'):
                validate_protocol(root/'prepared/manifest.csv', prepared_rows, broken)
            manifest.write_text(manifest.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'Manifest does not match'):
                run_baseline(manifest, root/'wrong_baseline', seeds=[42], protocol=root/'prepared/protocol.json')
            self.assertFalse((root/'wrong_baseline').exists())

    def test_paired_comparison_and_portable_export(self):
        import tempfile,csv,json,zipfile
        from pathlib import Path
        from ai_detection.compare import summarize
        from ai_detection.report import export
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name, probabilities in [('a',[.1,.9,.2,.8]),('b',[.1,.4,.7,.8])]:
                dest=root/'runs'/name/'seed_42'/'detection';dest.mkdir(parents=True)
                rows=[{'image_id':str(i),'pair_id':str(i//2),'animal':'dog','source':'real' if i%2==0 else 'sd14',
                       'truth':i%2,'prediction':int(p>=.5),'threshold':.5,'p_1':p,'model':name,'seed':42}
                      for i,p in enumerate(probabilities)]
                with (dest/'predictions.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                (dest/'metrics.json').write_text(json.dumps({'all':{'n':4,'accuracy':1 if name=='a' else .5}}))
                (dest/'best.pt').write_bytes(b'not included')
            summarize(root/'runs',root/'comparison',repetitions=10)
            comparison=json.loads((root/'comparison/comparisons.json').read_text())[0]
            self.assertEqual(comparison['accuracy_difference_a_minus_b'],.5)
            self.assertIn('paired_accuracy_difference_ci95',comparison)
            archive=export(root/'runs',root/'comparison',None,root/'report')
            with zipfile.ZipFile(archive) as z:
                self.assertIn('performance.csv',z.namelist())
                self.assertFalse(any(n.endswith('.pt') for n in z.namelist()))
                self.assertIn('index.html',z.namelist())
            changed = root/'runs/a/seed_42/detection/predictions.csv'
            changed.write_text(changed.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'Comparison no longer matches'):
                export(root/'runs',root/'comparison',None,root/'stale_report')
            self.assertFalse((root/'stale_report').exists())

    def test_train_restore_explain_pipeline(self):
        import tempfile,csv,json
        from pathlib import Path
        from PIL import Image
        from ai_detection.experiment import run, evaluate_run
        from ai_detection.explain import export_run
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); rows=[]
            for split in ('train','val','test'):
                for label in range(2):
                    key=f'{split}_{label}'
                    rgb=np.random.default_rng(len(rows)).integers(0,256,(224,224,3),dtype=np.uint8)
                    Image.fromarray(rgb).save(root/f'{key}.png')
                    rows.append({'image_id':key,'pair_id':split,'path':f'{key}.png','split':split,'animal':'dog','source':'real' if label==0 else 'sd14'})
            with (root/'manifest.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            (root/'protocol.json').write_text(json.dumps({'train_exposures':['train_0']*3+['train_1'],'sample_image_ids':['test_0']}))
            config={'manifest':str(root/'manifest.csv'),'device':'cpu','seeds':[42],'epochs':1,'batch_size':2,
                    'models':{'dummy':{'factory':'animal_training.dummy:create_backbone','kwargs':{},'cam_layer':'backbone.encoder.0'}}}
            (root/'config.json').write_text(json.dumps(config))
            from ai_detection.experiment import Images
            from unittest.mock import patch
            dataset = Images(rows, root, create_backbone().preprocessing, 'detection', training=True)
            before = torch.get_rng_state().clone()
            with patch('torch.cuda.manual_seed_all') as cuda_seed:
                first, _ = dataset[0]
                second, _ = dataset[0]
                cuda_seed.assert_not_called()
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            run(root/'config.json',root/'runs')
            evaluate_run(root/'config.json',root/'runs',root/'evaluation')
            for task in ('detection','animal'):
                relative=Path('dummy/seed_42')/task/'predictions.csv'
                self.assertEqual((root/'runs'/relative).read_text(),(root/'evaluation'/relative).read_text())
            animal_metrics=json.loads((root/'runs/dummy/seed_42/animal/metrics.json').read_text())
            self.assertEqual(animal_metrics['sd14']['n'],1)
            self.assertEqual(animal_metrics['real']['n'],1)
            export_run(root/'config.json',root/'runs',root/'explanation')
            self.assertTrue((root/'explanation/dummy/000.png').is_file())
            self.assertTrue((root/'explanation/dummy/000.npz').is_file())
            export_run(root/'config.json',root/'runs',root/'dual_explanation',score='logit')
            with np.load(root/'explanation/dummy/000.npz') as old, np.load(root/'dual_explanation/dummy/000.npz') as dual:
                for key in old.files:np.testing.assert_array_equal(old[key],dual[key])
                self.assertIn('occlusion_logit',dual.files)
                self.assertIn('gradcam_logit',dual.files)
            result=json.loads((root/'explanation/dummy/000.json').read_text())
            self.assertEqual(result['image_id'],'test_0')
            self.assertIn('method_comparison',result)
            self.assertIn(result['outcome'], {'real_correct', 'real_as_ai'})
            # A valid but altered sample cannot replace the pre-score frozen sample.
            protocol_path = root/'protocol.json'
            protocol = json.loads(protocol_path.read_text())
            protocol['sample_image_ids'] = ['test_1']
            protocol_path.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, 'protocol.json'):
                export_run(root/'config.json',root/'runs',root/'changed_sample')
            with self.assertRaisesRegex(ValueError, 'protocol.json'):
                evaluate_run(root/'config.json',root/'runs',root/'changed_evaluation')
            self.assertFalse((root/'changed_evaluation').exists())


class GeneratorConditionTests(unittest.TestCase):
    def test_condition_validation_and_exposure_ratio(self):
        from ai_detection.conditions import configured_conditions, describe_conditions
        rows=[]
        for split in ('train','val','test'):
            for source in ('real','sd14','sdxl','flux'):
                rows.append({'image_id':f'{split}_{source}','pair_id':split,'split':split,'animal':'dog','source':source})
        protocol={'train_exposures':['train_real']*9+['train_sd14','train_sdxl','train_flux']}
        conditions=describe_conditions(rows,protocol,['mixed','sd14','sdxl','flux'])
        by_id={r['image_id']:r for r in rows}
        for name, description in conditions.items():
            self.assertEqual(description['real_exposures'],3*description['ai_exposures'])
            sources={by_id[i]['source'] for i in description['train_exposures']}
            self.assertEqual(sources,{'real','sd14','sdxl','flux'} if name=='mixed' else {'real',name})
            self.assertEqual(set(description['validation_sources']),sources)
        with self.assertRaises(ValueError):
            configured_conditions({'training_conditions':['mixed','mixed']})
        with self.assertRaises(ValueError):
            configured_conditions({'training_conditions':['unknown']})

    def test_generator_training_matrix_and_explanations(self):
        import tempfile,csv,json
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from ai_detection.experiment import run,evaluate_run
        from ai_detection.explain import export_run
        from ai_detection.compare import summarize
        from ai_detection.report import export
        from ai_detection.baseline import run_baseline
        from ai_detection.conditions import task_directory
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);rows=[]
            for split in ('train','val','test'):
                for source in ('real','sd14','sdxl','flux'):
                    key=f'{split}_{source}'
                    rgb=np.random.default_rng(len(rows)).integers(0,256,(224,224,3),dtype=np.uint8)
                    Image.fromarray(rgb).save(root/f'{key}.png')
                    rows.append({'image_id':key,'pair_id':split,'path':f'{key}.png','split':split,'animal':'dog','source':source})
            with (root/'manifest.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            protocol={'train_exposures':['train_real']*9+['train_sd14','train_sdxl','train_flux'], 'sample_image_ids':['test_real']}
            (root/'protocol.json').write_text(json.dumps(protocol))
            config={'manifest':str(root/'manifest.csv'),'device':'cpu','seeds':[42],'epochs':1,'batch_size':4,
                    'training_conditions':['mixed','sd14','sdxl','flux'],
                    'models':{'dummy':{'factory':'animal_training.dummy:create_backbone','kwargs':{},'cam_layer':'backbone.encoder.0'}}}
            (root/'config.json').write_text(json.dumps(config))
            with patch('ai_detection.experiment.threshold', wraps=threshold) as select:
                run(root/'config.json',root/'runs')
                self.assertEqual([len(call.args[0]) for call in select.call_args_list],[4,2,2,2])
            seed_dir=root/'runs/dummy/seed_42'
            self.assertEqual(len(list(seed_dir.glob('*/best.pt'))),5) # four detectors; one animal head
            for condition in config['training_conditions']:
                dest=seed_dir/task_directory('detection',condition)
                saved=torch.load(dest/'best.pt',weights_only=True)
                self.assertEqual(saved['training_condition'],condition)
                with (dest/'predictions.csv').open() as f:
                    predictions=list(csv.DictReader(f))
                self.assertEqual(len(predictions),4)
                self.assertEqual({r['source'] for r in predictions},{'real','sd14','sdxl','flux'})
                self.assertEqual({float(r['threshold']) for r in predictions},{saved['threshold']})
                self.assertEqual({r['training_condition'] for r in predictions},{condition})
            evaluate_run(root/'config.json',root/'runs',root/'evaluation')
            for condition in config['training_conditions']:
                relative=Path('dummy/seed_42')/task_directory('detection',condition)/'predictions.csv'
                self.assertEqual((root/'runs'/relative).read_text(),(root/'evaluation'/relative).read_text())
            export_run(root/'config.json',root/'runs',root/'explanations')
            self.assertEqual(len(list((root/'explanations').glob('*/000.png'))),4)
            run_baseline(root/'manifest.csv',root/'runs/metadata',seeds=[42],conditions=config['training_conditions'])
            summarize(root/'runs',root/'comparison',repetitions=5)
            matrix=json.loads((root/'comparison/generator_matrix.json').read_text())
            dummy=[r for r in matrix if r['backbone']=='dummy']
            self.assertEqual(len(dummy),12) # mixed + three individual training sources × three tests
            single=[r for r in dummy if r['training_condition']!='mixed']
            self.assertEqual(len(single),9)
            self.assertTrue(all(r['included_in_probe_training']==(r['training_condition']==r['evaluation_generator']) for r in single))
            self.assertTrue(all(r['n']==2 and r['real_n']==1 and r['ai_n']==1 for r in dummy))
            self.assertEqual({r['unique_train_ai'] for r in single},{1})
            archive=export(root/'runs',root/'comparison',root/'explanations',root/'report')
            self.assertTrue(archive.exists())
            self.assertIn('generator_matrix.csv',(root/'report/index.html').read_text())


class ManifestCompatibilityTests(unittest.TestCase):
    def test_aliases_and_id_stability(self):
        import csv, tempfile
        from pathlib import Path
        from ai_detection.manifest import read_manifest
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.csv'
            rows=[{'pair_id':'bear_001','generator':g,'path':f'images/{g}/bear/bear_001.jpg',
                   'split':'valid','animal':'bear','label':'real' if g=='real' else 'ai'}
                  for g in ('real','sd14','sdxl','flux')]
            def save(values):
                with path.open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
            save(rows)
            normalized=read_manifest(path)
            self.assertEqual({r['image_id'] for r in normalized}, {f'{g}_bear_001' for g in ('real','sd14','sdxl','flux')})
            self.assertTrue(all(r['split']=='val' for r in normalized))
            save(list(reversed(rows)))
            self.assertEqual({r['image_id'] for r in read_manifest(path)}, {r['image_id'] for r in normalized})
            canonical=[{**r,'image_id':f'custom_{i}','source':r['generator']} for i,r in enumerate(rows)]
            save(canonical)
            self.assertEqual([r['image_id'] for r in read_manifest(path)], [f'custom_{i}' for i in range(4)])
            save([{**r,'source':'flux'} for r in rows])
            with self.assertRaisesRegex(ValueError,'Conflicting source/generator'):
                read_manifest(path)
            save([{**r,'label':'ai'} for r in rows])
            with self.assertRaisesRegex(ValueError,'Label contradicts'):
                read_manifest(path)
            save([{**r,'image_id':''} for r in rows])
            with self.assertRaisesRegex(ValueError,'Empty image_id'):
                read_manifest(path)

    def test_aliases_do_not_bypass_pair_integrity(self):
        import csv, tempfile
        from pathlib import Path
        from PIL import Image
        from ai_detection.manifest import inspect
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.fromarray(np.zeros((32,32,3),dtype=np.uint8)).save(root/'a.png')
            Image.fromarray(np.ones((32,32,3),dtype=np.uint8)).save(root/'b.png')
            rows=[{'pair_id':'bear_001','generator':'real','path':'a.png','split':'train','animal':'bear'},
                  {'pair_id':'bear_001','generator':'flux','path':'b.png','split':'valid','animal':'bear'}]
            manifest=root/'manifest.csv'
            def save():
                with manifest.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            save()
            with self.assertRaisesRegex(ValueError,'Inconsistent pair'):
                inspect(manifest)
            rows[1]['split']='train'
            rows[1]['generator']='real'
            save()
            with self.assertRaisesRegex(ValueError,'duplicate image/pair ID'):
                inspect(manifest)
