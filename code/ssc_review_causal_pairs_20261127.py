"""Remote-only preregistered identical-initialization, identical-order sketch masking study."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from ssc_residual_transfer import digest
from ssc_review_selection_20261127 import itq_basis
from ssc_review_prospective_20261127 import partition,basis_for
from ssc_review_paired_geometry_20261127 import train,encode,search,select_weight,linear_readout,fit_search,TIES
from ssc_review_exact_search_20261127 import search as cosine_search,pack
import bits_official_port as BITS


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False)
    result={'complete':False,'rows':[],'runner_sha256':digest(Path(__file__)),
            'helper_sha256':digest(Path(__file__).with_name('ssc_review_paired_geometry_20261127.py')),
            'BITS_official_commit':BITS.COMMIT,'start_unix':time.time(),
            'study':'same sender/head initialization,all epoch orders,budgets and loss;only training-head sketch inputs masked',
            'encoding':'fixed256rows,zero-padded final batch;store actual wire before evaluation',
            'tied_gallery_seeds':TIES,'source_fit':'exclude100training images/class;source-only normalization and sketch',
            'search_weight_grid_units':[0,1,2,4,8,16],'sketch_weight_units':4,
            'weight_objective':'balanced validation source/later (ImageNet) or source/proxy (CIFAR) mAP',
            'receiver_steps':1000,'target_search_epochs':60,'inputs':{}}
    def save():(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    in_splits=json.loads((a.run/'strong_hybrids/result.json').read_text())['seeds']
    for dataset,seeds in [('ImageNet-100',range(10)),('CIFAR-100',range(3))]:
        if dataset=='ImageNet-100':
            paths=[a.data/f'{p}_{tag}.npy' for tag in ('train','val') for p in ('F','y')]
        else:paths=[a.public/name for name in ('F_raw_train.npy','y_train.npy','F_raw_test.npy','y_test.npy')]
        result['inputs'][dataset]={str(p):digest(p) for p in paths}
        f,y,v,vy=[np.load(p,allow_pickle=False) for p in paths]
        raw=torch.as_tensor(f,device=d);test_raw=torch.as_tensor(v,device=d)
        for seed in seeds:
            base=a.output/(dataset.replace('-','')+f'-seed-{seed}');base.mkdir()
            if dataset=='ImageNet-100':
                source=np.array(in_splits[seed]['source_classes']);later=np.array(in_splits[seed]['target_classes'])
                rng=np.random.default_rng(20261127+seed)
                cal=np.sort(np.concatenate([rng.permutation(np.flatnonzero(y==c))[:100] for c in range(100)]))
                fit=np.setdiff1d(np.arange(len(y)),cal)
                sfit=fit[np.isin(y[fit],source)];tfit=fit[np.isin(y[fit],later)]
                validation={'source':cal[np.isin(y[cal],source)],'later':cal[np.isin(y[cal],later)]}
                rng=np.random.default_rng(30300+seed)
                vg=np.concatenate([rng.permutation(fit[y[fit]==c])[:20] for c in range(100)])
                gallery=np.arange(len(vy));sq=np.flatnonzero(np.isin(vy,source));tq=np.flatnonzero(np.isin(vy,later))
                lengths=[(128,32),(128,64)]
            else:
                meta=partition(y,vy);g=meta['groups'];source=np.array(meta['class_ids']['source']);later=np.array(meta['class_ids']['final'])
                sfit=np.array(g['source']['fit_ids']);tfit=np.array(g['final']['fit_ids'])
                validation={name:np.array(g[name]['calibration_ids']) for name in ('source','proxy')}
                gallery=np.array(meta['gallery_ids']);sq=np.array(g['source']['query_ids']);tq=np.array(g['final']['query_ids'])
                vg=None;lengths=[(128,64),(1024,64)]
            mean=raw[sfit].mean(0);std=raw[sfit].std(0,unbiased=False).clamp_min(1e-6)
            x=(raw-mean)/std;center=x[sfit].mean(0);x-=center;vtest=(test_raw-mean)/std-center
            sy=torch.as_tensor(np.searchsorted(source,y[sfit]),device=d);ty=torch.as_tensor(np.searchsorted(later,y[tfit]),device=d)
            meta_record={'source_classes':source.tolist(),'later_classes':later.tolist(),'source_fit':sfit.tolist(),
                         'later_fit':tfit.tolist(),'validation':{g:v.tolist() for g,v in validation.items()},
                         'gallery':gallery.tolist(),'source_queries':sq.tolist(),'later_queries':tq.tolist(),
                         'validation_gallery':None if vg is None else vg.tolist()}
            (base/'partition.json').write_text(json.dumps(meta_record,indent=2)+'\n')
            pair_records={}
            for bits,learned in lengths:
                basis=basis_for(x[sfit],bits,seed)
                methods=['joint','masked']
                if learned==lengths[0][1] or dataset=='CIFAR-100':methods=['itq',*methods]
                if dataset=='ImageNet-100' and seed<3 and learned==32:methods+=['BITS']
                for method in methods:
                    key=f'{method}-{bits}-{learned}';profile=None;bits_weight=None
                    if method in ('joint','masked'):
                        model,profile=train(x[sfit],sy,basis,learned,len(source),seed,method=='masked')
                        pair_records[(bits,learned,method)]=profile
                        train_code,train_wire=encode(x,basis,model)
                        test_code,test_wire=encode(vtest,basis,model)
                        m=learned
                    elif method=='itq':
                        model=None;train_code,train_wire=encode(x,basis);test_code,test_wire=encode(vtest,basis);m=0
                    else:
                        model=None;cpu=x[sfit].cpu().numpy();labels=sy.cpu().numpy()
                        b=BITS.BITS(768,len(source),seed);trace=[]
                        for first in range(0,80,20):
                            mask=(labels>=first)&(labels<first+20);_,row=b.fit_chunk(cpu[mask],labels[mask]);trace.append(row)
                        if b.weight.shape!=(768,128):raise ValueError('BITS final source width is not128')
                        bits_weight=b.weight;w=[]
                        for block in x.split(4096):w.append(b.encode(block.cpu().numpy()))
                        train_wire=np.concatenate(w);w=[]
                        for block in vtest.split(4096):w.append(b.encode(block.cpu().numpy()))
                        test_wire=np.concatenate(w)
                        train_code=torch.as_tensor(np.unpackbits(train_wire,axis=1).astype('f4')*2-1,device=d)
                        test_code=torch.as_tensor(np.unpackbits(test_wire,axis=1).astype('f4')*2-1,device=d)
                        m=128;profile={'source_class_chunks':[20]*4,'trace':trace,'future_bit_extension':False}
                    if dataset=='ImageNet-100':selection=select_weight(train_code,y,validation,vg,m)
                    else:
                        pool=torch.cat((train_code,test_code[gallery]));py=np.concatenate((y,vy[gallery]));pg=np.arange(len(y),len(y)+len(gallery))
                        selection=select_weight(pool,py,validation,pg,m);del pool
                    if method in ('itq','BITS'):selection['selected_units']=4
                    selection['locked_unix']=time.time()
                    (base/f'{key}_distance_decision.json').write_text(json.dumps(selection,indent=2)+'\n')
                    sp,sh=linear_readout(train_code[sfit],sy,test_code[sq],len(source),seed)
                    tp,th=linear_readout(train_code[tfit],ty,test_code[tq],len(later),seed)
                    arrays={'train_wire':train_wire,'test_wire':test_wire,'source_prediction':sp,'later_prediction':tp,
                            'source_labels':np.searchsorted(source,vy[sq]),'later_labels':np.searchsorted(later,vy[tq])}
                    maps={}
                    for group,query in [('source',sq),('later',tq)]:
                        aps=[]
                        for tie in TIES:
                            ap,rc=search(test_code[query],vy[query],test_code[gallery],vy[gallery],m,4,tie,query,gallery)
                            aps.append(ap)
                        wap,_=search(test_code[query],vy[query],test_code[gallery],vy[gallery],m,selection['selected_units'],2718,query,gallery)
                        arrays[group+'_ap_ties']=np.stack(aps);arrays[group+'_weighted_ap']=wap
                        maps[group+'_mixed_map']=float(aps[0].mean());maps[group+'_weighted_map']=float(wap.mean())
                        maps[group+'_tie_mean_maps']=[float(v.mean()) for v in aps]
                    search_state={}
                    if seed<3:
                        for kind in ('linear','MLP'):
                            embedding,record=fit_search(train_code[tfit],ty,test_code,len(later),seed,kind.lower())
                            ap,_=cosine_search(embedding[tq],vy[tq],embedding[gallery],vy[gallery],False,tq,gallery)
                            arrays[kind+'_search_ap']=ap;maps[kind+'_search_map']=float(ap.mean());search_state[kind]=record
                    ck=base/f'{key}.pt'
                    torch.save({'model':None if model is None else model.state_dict(),'bits_weight':None if bits_weight is None else torch.from_numpy(bits_weight),
                                'basis':basis,'mean':mean,'std':std,'center':center,'method':method,'bits':bits,'learned':m,
                                'linear_heads':{'source':sh,'later':th},'search_heads':search_state},ck)
                    artifact=base/f'{key}.npz';np.savez_compressed(artifact,**arrays)
                    row={'dataset':dataset,'seed':seed,'bits':bits,'allocation_learned':m,'method':method,
                         'source_linear':float((sp==arrays['source_labels']).mean()),'later_linear':float((tp==arrays['later_labels']).mean()),
                         **maps,'training':profile,'distance':selection,'npz_sha256':digest(artifact),'checkpoint_sha256':digest(ck),
                         'relative_artifact':str(artifact.relative_to(a.output)),'source_fit_images':len(sfit),'later_fit_images':len(tfit)}
                    result['rows'].append(row);save();print('CAUSAL',dataset,seed,key,row['source_linear'],row['later_mixed_map'],row['later_weighted_map'],flush=True)
                    del train_code,test_code
                for name in ('initial_model_and_heads_sha256','all_epoch_row_orders_sha256'):
                    if pair_records[(bits,learned,'joint')][name]!=pair_records[(bits,learned,'masked')][name]:
                        raise ValueError('Paired training identity mismatch: '+name)
            del x,vtest
        del raw,test_raw
    result['complete']=True;result['end_unix']=time.time();save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','public','run','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
