"""Remote-only checkpoint/wire/readout reconciliation and complete paired scalar export."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_residual_transfer import digest
from ssc_review_prospective_20261127 import Joint
from ssc_review_paired_geometry_20261127 import encode,search,select_weight,state_hash,TIES
from ssc_review_exact_search_20261127 import search as cosine_search


def xor_check(wire,labels,query,gallery,learned,units,tie,expected):
    perm=np.random.default_rng(tie).permutation(len(gallery));g=gallery[perm]
    lut=np.unpackbits(np.arange(256,dtype='uint8')[:,None],axis=1).sum(1);gbytes=(wire.shape[1]*8-learned)//8
    for pos in np.linspace(0,len(query)-1,10,dtype=int):
        q=query[pos];delta=lut[np.bitwise_xor(wire[q],wire[g])]
        distance=4*delta[:,:gbytes].sum(1)+units*delta[:,gbytes:].sum(1)
        distance[g==q]=4*wire.shape[1]*8+units*learned+1
        ids=g[np.argsort(distance,kind='stable')];rel=(labels[ids]==labels[q])&(ids!=q)
        ap=(rel*np.cumsum(rel)/np.arange(1,len(rel)+1)).sum()/rel.sum()
        np.testing.assert_allclose(ap,expected[pos],rtol=0,atol=2e-7)


def paired_split(values):
    values=np.asarray(values,dtype='f8');rng=np.random.default_rng(20261127)
    boot=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    return {'mean':float(values.mean()),'sd':float(values.std(ddof=1)),
            'ci95':np.quantile(boot,[.025,.975]).tolist(),'positive':int((values>0).sum()),'all':values.tolist()}


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');root=a.run/'causal_pairs';r=json.loads((root/'result.json').read_text())
    assert r['complete'] and len(r['rows'])==71
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_causal_pairs_20261127.py'))
    assert r['helper_sha256']==digest(Path(__file__).with_name('ssc_review_paired_geometry_20261127.py'))
    checks=[];cache={};pred_arrays={}
    for row in r['rows']:
        dataset,seed=row['dataset'],row['seed'];base=root/Path(row['relative_artifact']).parent
        meta=json.loads((base/'partition.json').read_text());gallery=np.array(meta['gallery'])
        qids={'source':np.array(meta['source_queries']),'later':np.array(meta['later_queries'])}
        fitids={'source':np.array(meta['source_fit']),'later':np.array(meta['later_fit'])}
        classes={'source':np.array(meta['source_classes']),'later':np.array(meta['later_classes'])}
        if dataset not in cache:
            paths=list(r['inputs'][dataset])
            for p,h in r['inputs'][dataset].items():assert digest(Path(p))==h
            f,y,v,vy=[np.load(p,allow_pickle=False) for p in paths]
            cache={dataset:(torch.as_tensor(f,device=d),y,torch.as_tensor(v,device=d),vy)}
        raw,y,test_raw,vy=cache[dataset]
        stem=Path(row['relative_artifact']).stem;artifact=base/(stem+'.npz');checkpoint=base/(stem+'.pt')
        assert digest(artifact)==row['npz_sha256'] and digest(checkpoint)==row['checkpoint_sha256']
        ck=torch.load(checkpoint,map_location=d,weights_only=True)
        mean=raw[fitids['source']].mean(0);std=raw[fitids['source']].std(0,unbiased=False).clamp_min(1e-6)
        x=(raw-mean)/std;center=x[fitids['source']].mean(0);x-=center;vtest=(test_raw-mean)/std-center
        for name,value in [('mean',mean),('std',std),('center',center)]:torch.testing.assert_close(ck[name],value,rtol=0,atol=0)
        if row['method'] in ('joint','masked'):
            model=Joint(ck['basis'],ck['learned']).to(d);model.load_state_dict(ck['model']);model.eval()
            _,tw=encode(x,ck['basis'],model);_,vw=encode(vtest,ck['basis'],model)
        elif row['method']=='itq':_,tw=encode(x,ck['basis']);_,vw=encode(vtest,ck['basis'])
        else:
            weight=ck['bits_weight'].cpu().numpy()
            tw=np.concatenate([np.packbits(v.cpu().numpy().astype('f8')@weight>=0,axis=1) for v in x.split(4096)])
            vw=np.concatenate([np.packbits(v.cpu().numpy().astype('f8')@weight>=0,axis=1) for v in vtest.split(4096)])
        with np.load(artifact,allow_pickle=False) as z:
            np.testing.assert_array_equal(tw,z['train_wire']);np.testing.assert_array_equal(vw,z['test_wire'])
            train_code=torch.as_tensor(np.unpackbits(tw,axis=1).astype('f4')*2-1,device=d)
            code=torch.as_tensor(np.unpackbits(vw,axis=1).astype('f4')*2-1,device=d)
            for group in ('source','later'):
                head=ck['linear_heads'][group];model=nn.Linear(row['bits'],head['classes']).to(d);model.load_state_dict(head['model']);model.eval()
                torch.testing.assert_close(head['mean'],train_code[fitids[group]].mean(0),rtol=0,atol=0)
                torch.testing.assert_close(head['std'],train_code[fitids[group]].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
                with torch.no_grad():prediction=model((code[qids[group]]-head['mean'])/head['std']).argmax(1).cpu().numpy()
                np.testing.assert_array_equal(prediction,z[group+'_prediction'])
                label=np.searchsorted(classes[group],vy[qids[group]])
                np.testing.assert_array_equal(label,z[group+'_labels'])
                assert abs(float((prediction==label).mean())-row[group+'_linear'])<1e-12
                ap,_=search(code[qids[group]],vy[qids[group]],code[gallery],vy[gallery],ck['learned'],4,2718,qids[group],gallery)
                np.testing.assert_allclose(ap,z[group+'_ap_ties'][0],rtol=0,atol=2e-7)
                wap,_=search(code[qids[group]],vy[qids[group]],code[gallery],vy[gallery],ck['learned'],row['distance']['selected_units'],2718,qids[group],gallery)
                np.testing.assert_allclose(wap,z[group+'_weighted_ap'],rtol=0,atol=2e-7)
                assert abs(float(wap.mean())-row[group+'_weighted_map'])<1e-12
                assert row[group+'_mixed_map']==row[group+'_tie_mean_maps'][0]
                for i,tie in enumerate(TIES):
                    assert abs(float(z[group+'_ap_ties'][i].mean())-row[group+'_tie_mean_maps'][i])<1e-12
                    xor_check(vw,vy,qids[group],gallery,ck['learned'],4,tie,z[group+'_ap_ties'][i])
                xor_check(vw,vy,qids[group],gallery,ck['learned'],row['distance']['selected_units'],2718,z[group+'_weighted_ap'])
            for kind,head in ck['search_heads'].items():
                model=(nn.Linear(row['bits'],64) if kind=='linear' else nn.Sequential(nn.Linear(row['bits'],256),nn.GELU(),nn.Linear(256,64))).to(d)
                model.load_state_dict(head['model']);model.eval()
                with torch.no_grad():emb=torch.cat([model((part-head['mean'])/head['std']) for part in code.split(8192)])
                ap,_=cosine_search(emb[qids['later']],vy[qids['later']],emb[gallery],vy[gallery],False,qids['later'],gallery)
                np.testing.assert_allclose(ap,z[kind+'_search_ap'],rtol=0,atol=2e-7)
            if dataset=='CIFAR-100' and row['method'] in ('joint','masked'):
                pred_arrays[(seed,row['bits'],row['method'])]={g:{'correct':(z[g+'_prediction']==z[g+'_labels']).astype('f8'),
                                                               'direct':z[g+'_ap_ties'][0].astype('f8'),
                                                               'weighted':z[g+'_weighted_ap'].astype('f8')}
                                                               for g in ('source','later')}
            validation={g:np.array(ids) for g,ids in meta['validation'].items()}
            if dataset=='ImageNet-100':selected=select_weight(train_code,y,validation,np.array(meta['validation_gallery']),ck['learned'])
            else:
                pool=torch.cat((train_code,code[gallery]));py=np.concatenate((y,vy[gallery]));pg=np.arange(len(y),len(y)+len(gallery))
                selected=select_weight(pool,py,validation,pg,ck['learned']);del pool
            if row['method'] in ('itq','BITS'):selected['selected_units']=4
            original={k:v for k,v in row['distance'].items() if k!='locked_unix'}
            assert selected==original
            assert json.loads((base/(stem+'_distance_decision.json')).read_text())==row['distance']
        checks.append({'dataset':dataset,'seed':seed,'method':row['method'],'bits':row['bits'],
                       'learned':row['allocation_learned'],'artifact':row['relative_artifact'],
                       'npz_sha256':row['npz_sha256'],'checkpoint_sha256':row['checkpoint_sha256'],
                       'full_sender_wire_replay':True,'full_query_readout_replay':True,'independent_XOR_rankings':80})
        print('VERIFIED CAUSAL',dataset,seed,stem,flush=True)
        del train_code,code,x,vtest
    contrasts={};image=[v for v in r['rows'] if v['dataset']=='ImageNet-100'];cf=[v for v in r['rows'] if v['dataset']=='CIFAR-100']
    for dataset,rows,lengths in [('ImageNet-100',image,[(128,32),(128,64)]),('CIFAR-100',cf,[(128,64),(1024,64)])]:
        contrasts[dataset]={}
        for bits,learned in lengths:
            pairs=[]
            for seed in (range(10) if dataset=='ImageNet-100' else range(3)):
                found={v['method']:v for v in rows if v['seed']==seed and v['bits']==bits and v['allocation_learned']==learned}
                j,m=found['joint'],found['masked']
                for key in ('initial_model_and_heads_sha256','all_epoch_row_orders_sha256'):assert j['training'][key]==m['training'][key]
                pairs.append((j,m))
            metrics=('source_linear','later_linear','source_mixed_map','later_mixed_map','later_weighted_map')
            contrasts[dataset][f'{bits}-{learned}']={key:paired_split([j[key]-m[key] for j,m in pairs]) for key in metrics}
            contrasts[dataset][f'{bits}-{learned}']['tie_order_gains']=[float(np.mean([j['later_tie_mean_maps'][i]-m['later_tie_mean_maps'][i] for j,m in pairs])) for i in range(3)]
    strong=json.loads((a.run/'strong_summary.json').read_text())
    old_frontier={metric:paired_split([v['rows']['split32'][metric]-v['rows']['itq'][metric] for v in strong['rows']])
                  for metric in ('source_linear','mixed_map')}
    result={**r,'verified_complete':True,'checks':checks,'independent_XOR_rankings':len(checks)*80,
            'paired_joint_minus_masked':contrasts,'original_96plus32_minus_ITQ':old_frontier,
            'uncertainty':'paired case-bootstrap intervals;ImageNet10fixed-data class partitions,CIFAR3fits ofonefixedclass partition;pointwise,10000draws',
            'exporter_sha256':digest(Path(__file__)),'input_result_sha256':digest(root/'result.json')}
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
