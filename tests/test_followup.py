import unittest
import itertools
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ai_detection.followup_core import *
from ai_detection.explain import occlusion,gradcam

class FollowupTests(unittest.TestCase):
    def test_scores_and_extreme_logits(self):
        for n in (2,8):
            z=torch.linspace(-2,2,n).repeat(3,1)
            for target in range(n):
                s=scores(z,target);p=s['probability']
                torch.testing.assert_close(s['logit'],torch.log(p/(1-p)),atol=1e-5,rtol=1e-5)
        s=scores(torch.tensor([[1000.,-1000.]]),0)
        self.assertEqual(s['logit'].item(),2000.)
    def test_permutations_and_inverse(self):
        x=torch.arange(3*224*224).reshape(3,224,224)
        for tile in TILES:
            for offset in (0,tile//2):
                pp=permutations('pair',tile,offset)
                self.assertEqual(len({p.tobytes() for p in pp}),5)
                np.testing.assert_array_equal(pp,permutations('pair',tile,offset))
                for p in pp:
                    self.assertFalse(np.any(p==np.arange(len(p))))
                    self.assertTrue(torch.equal(x,shuffle(shuffle(x,p,tile,offset),np.argsort(p),tile,offset)))
        p=permutations('pair')[0]
        self.assertTrue(torch.equal(x,shuffle(shuffle(x,p),np.argsort(p))))
    def test_boundary_only_changes_strips(self):
        x=torch.rand(3,224,224)
        for tile in (32,8):
            for offset in (0,tile//2):
                changed=boundary_blur(x,tile,offset);mask=torch.zeros(224,224,dtype=torch.bool)
                for l in range(offset or tile,224,tile):mask[l-2:l+2,:]=True;mask[:,l-2:l+2]=True
                self.assertTrue(torch.equal(x[:,~mask],changed[:,~mask]))
    def test_legacy_occlusion_and_fixed_class(self):
        class Signal(nn.Module):
            def forward(self,x):
                z=x[:,:,:32,:32].mean((1,2,3));return torch.stack((-z,z),1)
        x=torch.zeros(3,224,224);x[:,:32,:32]=1
        a,_=occlusion(Signal(),x[None],1)
        b=sliding_maps(Signal(),x,1)
        np.testing.assert_allclose(a,b['probability'],atol=1e-5)
        self.assertTrue(np.isfinite(b['logit']).all())
    def test_restored_content_maximum(self):
        tile=56;offset=28;g=4
        raw=torch.zeros(3,224,224);content=tiles(raw,tile,offset);content[5]=1;raw=untile(content,tile,offset)
        class Content(nn.Module):
            def forward(self,x):
                z=x.sum((1,2,3))/10000;return torch.stack((z*0,z),1)
        p=permutations('pair',tile,offset)[0]
        heat=drops(Content(),shuffle(raw,p,tile,offset),1,list(cell_masks(tile,offset)))['logit']
        self.assertEqual(int(np.argmax(heat[np.argsort(p)])),5)
    def test_condition_count_and_gaussian(self):
        self.assertEqual(len(list(conditions())),90)
        self.assertIsNone(concentration(np.zeros(4)))
        self.assertEqual(concentration(np.array([1.,0,0,0])),1.)
        x=torch.rand(3,224,224)
        self.assertTrue(torch.equal(x,transform(x,('original',0,0,-1,0),{},'pair')))
    def test_gradcam_default_and_logit(self):
        model=nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(4,2))
        x=torch.rand(1,3,224,224)
        np.testing.assert_array_equal(gradcam(model,x,1,model[0]),gradcam(model,x,1,model[0],score='probability'))
        self.assertTrue(np.isfinite(gradcam(model,x,0,model[0],score='logit')).all())

    def test_unmodified_evaluation_matches_existing_model(self):
        import json,csv
        from types import SimpleNamespace
        from unittest.mock import patch
        from ai_detection.experiment import Probe
        from animal_training.dummy import create_backbone
        from ai_detection.followup import evaluate
        from torchvision.transforms.functional import to_tensor,normalize
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'result';out.mkdir()
            im=Image.fromarray(np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8));im.save(root/'x.png')
            backbone=create_backbone();det=Probe(backbone,2).eval();animal=Probe(create_backbone(),8).eval()
            row={'image_id':'real_pair','pair_id':'pair','source':'real','animal':'dog','path':'x.png','split':'test'}
            args=SimpleNamespace(command='reference',prepared=root,output=out,device='cpu')
            bank={f'pair|tile|{t}|{o}':permutations('pair',t,o) for t in TILES for o in (0,t//2)};bank['pair|pixel']=permutations('pair')
            fake=[('resnet18',{}, {'detection':det,'animal':animal},{'detection':{'threshold':.5}})]
            with patch('ai_detection.followup.models',return_value=fake):evaluate(args,[row],[],bank)
            with (out/'resnet18/seed_42/predictions.csv').open() as f:rr=list(csv.DictReader(f))
            self.assertEqual(len(rr),90)
            prep=backbone.preprocessing
            with torch.no_grad():expected=det(normalize(to_tensor(im),prep.mean,prep.std)[None]).softmax(1)[0,1].item()
            self.assertEqual(float(rr[0]['probability']),expected)

    def test_committed_bank_is_regenerable(self):
        import json
        from ai_detection.followup_core import keyed_seed
        path=Path(__file__).resolve().parents[1]/'configs/followup/permutations.npz'
        with np.load(path,allow_pickle=False) as bank:
            meta=json.loads(bank.zip.read('metadata.json'))
            self.assertTrue(all(seed==keyed_seed(key) for key,seed in meta['removal_seeds'].items()))
            for key in bank.files:
                if key=='metadata.json':continue
                parts=key.split('|')
                expected=permutations(parts[0]) if parts[1]=='pixel' else permutations(parts[0],int(parts[2]),int(parts[3]))
                np.testing.assert_array_equal(bank[key],expected)

    def test_task1_outputs_both_scores(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        from ai_detection.experiment import Probe
        from animal_training.dummy import create_backbone
        from ai_detection.followup import task1
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'result';out.mkdir()
            Image.fromarray(np.random.default_rng(7).integers(0,256,(224,224,3),dtype=np.uint8)).save(root/'x.png')
            row={'image_id':'real_pair','pair_id':'pair','source':'real','animal':'dog','path':'x.png','split':'test'}
            det=Probe(create_backbone(),2).eval();animal=Probe(create_backbone(),8).eval()
            args=SimpleNamespace(command='reference',output=out,prepared=root,device='cpu')
            spec={'cam_layer':'backbone.encoder.0'}
            with patch('ai_detection.followup.models',return_value=[('resnet18',spec,{'detection':det,'animal':animal},{'detection':{'threshold':.5}})]):
                task1(args,[row],{'sample_image_ids':['real_pair']},[])
            with np.load(out/'resnet18/000.npz') as z:
                self.assertIn('occlusion_logit',z.files);self.assertIn('patches',z.files)
            record=json.loads((out/'resnet18/000.json').read_text())
            self.assertIn('deletion',record);self.assertIn('statistics_logit',record)
            self.assertTrue((out/'index.html').exists())

    def test_reference_rejects_changed_predictions(self):
        import json
        from types import SimpleNamespace
        from ai_detection.followup_validation import compare_reference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            provenance={'git':{'git_commit_hash':'a'*40},'environment':{},'manifest_sha256':'m','protocol_sha256':'p','permutations_sha256':'s','inputs':[]}
            for path in (a,b):(path/'provenance.json').write_text(json.dumps(provenance))
            (a/'predictions.csv').write_text('image_id,probability\nx,0.25\n')
            (b/'predictions.csv').write_text('image_id,probability\nx,0.250001\n')
            from unittest.mock import patch
            args=SimpleNamespace(reference=a,candidate=b,output=root/'ok',prepared=root)
            with patch('ai_detection.followup_contract.validate_reference'):compare_reference(args)
            self.assertTrue(json.loads((args.output/'reference_check.json').read_text())['passed'])
            (b/'predictions.csv').write_text('image_id,probability\nx,0.251\n');args.output=root/'bad'
            with patch('ai_detection.followup_contract.validate_reference'):
                with self.assertRaises(ValueError):compare_reference(args)
    def test_package_rejects_incomplete_results(self):
        from types import SimpleNamespace
        from ai_detection.followup_validation import package
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):package(SimpleNamespace(candidate=Path(d),output=Path(d)/'x.zip'))


    def test_removal_unavailable_returns_each_score(self):
        class Zero(nn.Module):
            def forward(self,x):return torch.zeros(len(x),2)
        x=torch.zeros(3,224,224)
        for heat,reason in [(np.zeros((224,224)), 'constant_map'),(np.eye(224), 'insufficient_positive_pixels')]:
            for score in SCORES:
                result=removal(Zero(),x,0,heat,'test',score_name=score)
                self.assertEqual(result[score]['reason'],reason)

    def test_partial_reference_is_rejected(self):
        import json
        from types import SimpleNamespace
        from ai_detection.followup_validation import compare_reference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            for folder in (a,b):(folder/'image.json').write_text('{}')
            args=SimpleNamespace(reference=a,candidate=b,output=root/'check',prepared=Path(__file__).resolve().parents[1]/'prepared')
            with self.assertRaises(ValueError):compare_reference(args)
            self.assertFalse(args.output.exists())

    def test_json_reference_records_actual_error(self):
        import json
        from unittest.mock import patch
        from types import SimpleNamespace
        from ai_detection.followup_validation import compare_reference
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            prov={'git':{'git_commit_hash':'a'*40},'environment':{},'manifest_sha256':'m','protocol_sha256':'p','permutations_sha256':'s','inputs':[]}
            for folder in (a,b):(folder/'provenance.json').write_text(json.dumps(prov))
            (a/'image.json').write_text('{"ai_probability":0.25}')
            (b/'image.json').write_text('{"ai_probability":0.250001}')
            args=SimpleNamespace(reference=a,candidate=b,output=root/'check',prepared=root)
            with patch('ai_detection.followup_contract.validate_reference'):compare_reference(args)
            result=json.loads((args.output/'reference_check.json').read_text())
            self.assertAlmostEqual(result['compared'][0]['maximum_absolute_error'],1e-6)

    def test_occlusion_score_and_default_compatibility(self):
        class Signal(nn.Module):
            def forward(self,x):
                value=x[:,:,:32,:32].mean((1,2,3));return torch.stack((-value,value),1)
        x=torch.zeros(1,3,224,224);x[:,:,:32,:32]=1
        a,_=occlusion(Signal(),x,1);b,_=occlusion(Signal(),x,1,score='probability')
        np.testing.assert_array_equal(a,b)
        heat,_=occlusion(Signal(),x,1,score='logit')
        np.testing.assert_allclose(heat,sliding_maps(Signal(),x[0],1)['logit'],atol=1e-5)
        self.assertEqual(sliding_maps(Signal(),x[0],1)['probability'].dtype,np.float32)


    def test_contract_requires_every_image_sidecar_and_html(self):
        import json
        from ai_detection.followup_contract import validate_task
        from ai_detection.manifest import inspect
        from ai_detection.conditions import variant_name
        prepared=Path(__file__).resolve().parents[1]/'prepared'
        rows,_=inspect(prepared/'manifest.csv')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'provenance.json').write_text('{}');(root/'index.html').write_text('gallery')
            (root/'statistics.json').write_text(json.dumps([{}]*80))
            arrays={k+s:np.zeros((169,3) if k=='patches' else (224,224),dtype=np.float32)
                for k in ('occlusion','blur_occlusion','animal_occlusion','gradcam','patches') for s in ('','_logit')}
            for condition in ('mixed','sd14','sdxl','flux'):
                folder=root/variant_name('resnet18',condition);folder.mkdir()
                for i,row in enumerate(rows[:20]):
                    stem=folder/f'{i:03d}'
                    stem.with_suffix('.json').write_text(json.dumps({'model':'resnet18','image_id':row['image_id'],'training_condition':condition}))
                    stem.with_suffix('.png').write_bytes(b'figure')
                    np.savez_compressed(stem.with_suffix('.npz'),**arrays)
            validate_task(root,'task1',prepared,True)
            sidecar=root/'resnet18/000.json';content=sidecar.read_bytes();sidecar.unlink()
            with self.assertRaises(ValueError):validate_task(root,'task1',prepared,True)
            sidecar.write_bytes(content);(root/'index.html').unlink()
            with self.assertRaises(ValueError):validate_task(root,'task1',prepared,True)
