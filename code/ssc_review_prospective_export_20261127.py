"""Remote-only clean-run export and prediction-level prospective reconciliation."""
import argparse
import io
import json
import pickle
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from ssc_residual_transfer import digest
from ssc_review_controls_20261127 import Projection
from ssc_review_selection_20261127 import heads
from ssc_review_prospective_20261127 import (BITS,METHODS,Joint,encode,partition,evaluate,
                                           restore_heads,simultaneous,checkpoint_heads)
from ssc_review_cifar_inputs_20261127 import MODEL,tensor_hash,transform


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.25)
    d=torch.device('cuda:0');root=a.run/'prospective'
    r=json.loads((root/'result.json').read_text())
    identity=json.loads((a.data/'identity.json').read_text())
    assert r['complete'] and r['decisions_locked'] and identity['complete']
    runner=Path(__file__).with_name('ssc_review_prospective_20261127.py')
    if 'resume_runner_sha256' in r:
        assert r['runner_sha256']==digest(runner.with_name('ssc_review_prospective_locked_20261127.py'))
        assert r['resume_runner_sha256']==digest(runner)
    else:assert r['runner_sha256']==digest(runner)
    for split in ('train','test'):
        for name,key in [('raw','raw_feature_sha256'),('webp90','webp_feature_sha256')]:
            assert digest(a.data/f'F_{name}_{split}.npy')==identity['rows'][split][key]
        assert digest(a.data/f'y_{split}.npy')==identity['rows'][split]['labels_sha256']
        assert digest(a.data/f'rows_{split}.csv')==identity['rows'][split]['row_mapping_sha256']
    y=np.load(a.data/'y_train.npy',allow_pickle=False);vy=np.load(a.data/'y_test.npy',allow_pickle=False)
    meta=json.loads((root/'partition.json').read_text());assert meta==partition(y,vy)
    groups=meta['groups'];classes=meta['class_ids'];gallery=np.array(meta['gallery_ids'])
    raw=torch.as_tensor(np.load(a.data/'F_raw_train.npy',allow_pickle=False),device=d)
    test=torch.as_tensor(np.load(a.data/'F_raw_test.npy',allow_pickle=False),device=d)
    source=groups['source']['fit_ids'];mean=raw[source].mean(0);std=raw[source].std(0,unbiased=False).clamp_min(1e-6)
    raw=(raw-mean)/std;center=raw[source].mean(0);raw-=center;test=(test-mean)/std-center
    cal_labels={g:np.searchsorted(classes[g],y[item['calibration_ids']]) for g,item in groups.items()}
    test_labels={g:np.searchsorted(classes[g],vy[item['query_ids']]) for g,item in groups.items()}
    checks=[];decisions=[]
    for split in ('train','test'):
        rates=np.load(a.data/f'webp90_bits_{split}.npy',allow_pickle=False)
        assert float(rates.mean())==identity['rows'][split]['mean_webp_bits']
    with (a.raw/'test').open('rb') as stream:images=pickle.load(stream,encoding='latin1')['data']
    rates=np.load(a.data/'webp90_bits_test.npy',allow_pickle=False)
    codec_times=[]
    for i in range(len(images)):
        started=time.perf_counter()
        image=Image.fromarray(images[i].reshape(3,32,32).transpose(1,2,0))
        stream=io.BytesIO();image.save(stream,format='WEBP',quality=90,method=6,lossless=False)
        assert 8*len(stream.getvalue())==rates[i]
        codec_times.append(1000*(time.perf_counter()-started))
    import timm
    backbone=timm.create_model(MODEL,pretrained=True,num_classes=0,dynamic_img_size=True).to(d).eval()
    assert tensor_hash(backbone)==identity['state_sha256']
    x=transform(Image.fromarray(images[0].reshape(3,32,32).transpose(1,2,0))).to(d)[None]
    x=(x-torch.tensor([.485,.456,.406],device=d)[None,:,None,None])/torch.tensor([.229,.224,.225],device=d)[None,:,None,None]
    with torch.inference_mode():
        for _ in range(20):backbone(x)
        torch.cuda.synchronize()
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(200)]
        for start,end in events:start.record();backbone(x);end.record()
        torch.cuda.synchronize()
    component_cost={'backbone_state_bytes':sum(v.numel()*v.element_size() for v in backbone.state_dict().values()),
                    'backbone_mean_ms':float(np.mean([s.elapsed_time(e) for s,e in events])),
                    'backbone_median_ms':float(np.median([s.elapsed_time(e) for s,e in events])),
                    'WebP_encode_mean_ms':float(np.mean(codec_times)),
                    'backbone_warmup':20,'backbone_repetitions':200,'batch':1,'shared_GPU':True,
                    'WebP_encode_images':10000,'scope':'component latency; preprocessing,transport,packing and classifiers excluded from GPU times'}
    del backbone
    webp=torch.as_tensor(np.load(a.data/'F_webp90_train.npy',allow_pickle=False),device=d)
    webp_test=torch.as_tensor(np.load(a.data/'F_webp90_test.npy',allow_pickle=False),device=d)
    wm,ws=webp[source].mean(0),webp[source].std(0,unbiased=False).clamp_min(1e-6)
    webp,webp_test=(webp-wm)/ws,(webp_test-wm)/ws
    for row in r['seeds']:
        seed=row['seed'];base=root/f'seed-{seed}'
        locked=json.loads((base/'decision.json').read_text())
        assert locked['selected']==row['selected'] and locked['locked_unix']<=r['all_locked_unix']
        reference_state=torch.load(base/'reference_heads.pt',map_location=d,weights_only=True)
        reference_heads={g:restore_heads(reference_state[g],768,len(classes[g]),d) for g in ('source','proxy')}
        final=groups['final']['fit_ids'];final_y=torch.as_tensor(np.searchsorted(classes['final'],y[final]),device=d)
        reference_heads['final']=heads(raw[final],final_y,20,seed)
        with np.load(base/'reference_calibration.npz',allow_pickle=False) as z:
            reference_cal={g:z[g].copy() for g in ('source','proxy')}
        for g in ('source','proxy'):
            item=groups[g]
            replay=evaluate(raw[item['calibration_ids']],cal_labels[g],test[gallery],
                            item['gallery_labels'],reference_heads[g],False)
            np.testing.assert_allclose(replay,reference_cal[g],rtol=0,atol=2e-7)
        reference_test={g:evaluate(test[item['query_ids']],test_labels[g],test[gallery],
                                  item['gallery_labels'],reference_heads[g],False) for g,item in groups.items()}
        candidates={m:{} for m in METHODS}
        for bits in BITS:
            for method in METHODS:
                key=f'{method}-{bits}';record=row['rows'][key]
                cal_path=base/f'{key}_calibration.npz';test_path=base/f'{key}_test.npz'
                assert digest(cal_path)==record['calibration_sha256'] and digest(test_path)==record['test_sha256']
                ck=torch.load(base/f'{key}.pt',map_location=d,weights_only=True)
                for k,value in [('feature_mean',mean),('feature_std',std),('feature_center',center)]:
                    torch.testing.assert_close(ck[k],value,rtol=0,atol=0)
                if method=='ssc':model=Joint(ck['basis']).to(d)
                elif method=='llc':model=Projection(768,bits).to(d)
                elif method=='llc_split':model=Projection(768,64).to(d)
                else:model=None
                if model is not None:model.load_state_dict(ck['sender']);model.eval()
                train,train_wire=encode(raw,method,ck['basis'],model)
                code,wire=encode(test,method,ck['basis'],model)
                with np.load(cal_path,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['train_wire'],train_wire)
                    frozen_gallery=z['gallery_wire'].copy()
                    changed=int(np.unpackbits(np.bitwise_xor(wire[gallery],frozen_gallery),axis=1).sum())
                    assert changed==record['gallery_reencoding_changed_bits']
                    wire[gallery]=frozen_gallery
                    code[gallery]=torch.as_tensor(np.unpackbits(frozen_gallery,axis=1).astype('f4')*2-1,device=d)
                    candidates[method][str(bits)]={g:z[g].copy() for g in ('source','proxy')}
                    for g in ('source','proxy'):
                        np.testing.assert_allclose(z[g].mean(1),record['calibration'][g],rtol=0,atol=1e-12)
                fitted={g:restore_heads(ck['heads'][g],bits,len(classes[g]),d) for g in ('source','proxy')}
                for g in ('source','proxy'):
                    item=groups[g]
                    replay=evaluate(train[item['calibration_ids']],cal_labels[g],code[gallery],
                                    item['gallery_labels'],fitted[g],True)
                    np.testing.assert_allclose(replay,candidates[method][str(bits)][g],rtol=0,atol=2e-7)
                fitted['final']=heads(train[final],final_y,20,seed)
                replay={g:evaluate(code[item['query_ids']],test_labels[g],code[gallery],
                                   item['gallery_labels'],fitted[g],True) for g,item in groups.items()}
                with np.load(test_path,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['wire'],wire)
                    for g in groups:
                        np.testing.assert_allclose(z[g],replay[g],rtol=0,atol=2e-7)
                        np.testing.assert_allclose(z[g+'_reference'],reference_test[g],rtol=0,atol=2e-7)
                        np.testing.assert_allclose(z[g].mean(1),record['test'][g],rtol=0,atol=1e-12)
                if row['selected'][method]==bits:
                    confirmation=simultaneous({g:reference_test[g] for g in ('source','proxy')},
                                              {'selected':{g:replay[g] for g in ('source','proxy')}},
                                              {g:test_labels[g] for g in ('source','proxy')})
                    assert confirmation==record['confirmation']
                    torch.save({'head':checkpoint_heads(fitted['final']), 'method':method,'bits':bits},
                               base/f'{key}_replayed_final_heads.pt')
                checks.append({'seed':seed,'method':method,'bits':bits,
                               'calibration_sha256':record['calibration_sha256'],
                               'test_sha256':record['test_sha256'],
                               'exact_message_replay':True,'all_query_readouts_replayed':True})
                print('VERIFIED PROSPECTIVE',seed,key,flush=True)
        for method in METHODS:
            computed=simultaneous(reference_cal,candidates[method],{g:cal_labels[g] for g in ('source','proxy')})
            assert computed==row['calibration'][method]
            valid=[k for k in BITS if computed['rows'][str(k)]['upper95']<=.01]
            assert row['selected'][method]==(min(valid) if valid else None)
            decisions.append({'seed':seed,'method':method,'selected_bits':row['selected'][method],
                              'decision_sha256':digest(base/'decision.json')})
        with np.load(base/'webp90_test.npz',allow_pickle=False) as z:
            for g,item in groups.items():
                fit=item['fit_ids'];labels=torch.as_tensor(np.searchsorted(classes[g],y[fit]),device=d)
                fitted=heads(webp[fit],labels,len(classes[g]),seed)
                replay=evaluate(webp_test[item['query_ids']],test_labels[g],webp_test[gallery],
                                item['gallery_labels'],fitted,False)
                np.testing.assert_allclose(replay,z[g],rtol=0,atol=2e-7)
                np.testing.assert_allclose(replay.mean(1),row['webp90'][g]['scores'],rtol=0,atol=1e-12)
                assert float(rates[item['query_ids']].mean())==row['webp90'][g]['mean_serialized_bits']
    assert len(checks)==48 and len(decisions)==12
    exported={**r,'verified_complete':True,'checked_candidates':len(checks),'checked_method_decisions':len(decisions),
              'checks':checks,'decisions':decisions,'partition_sha256':digest(root/'partition.json'),
              'class_ids':classes,'input_identity':identity,'exporter_sha256':digest(Path(__file__)),
              'input_result_sha256':digest(root/'result.json')}
    exported['verified_serialized_image_streams']=10000
    exported['component_cost']=component_cost
    a.output.write_text(json.dumps(exported,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','data','raw','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
