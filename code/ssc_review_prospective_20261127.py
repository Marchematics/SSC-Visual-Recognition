"""Remote-only predeclared CIFAR source/proxy/final-class coding study."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_residual_transfer import binary, digest
from ssc_review_controls_20261127 import Projection, fit_llc
from ssc_review_selection_20261127 import heads, itq_basis
from ssc_review_exact_search_20261127 import search, pack

BITS=(128,256,512,1024)
METHODS=('ssc','itq','llc','llc_split')
METRICS=('linear','MLP','mAP','Recall1')


class Joint(nn.Module):
    def __init__(self,basis,learned=64):
        super().__init__()
        self.register_buffer('basis',basis)
        self.learned=learned
        self.project=nn.Sequential(nn.Linear(768,1024),nn.GELU(),nn.Linear(1024,learned))

    def forward(self,x):
        z=self.project(x)
        signs=binary(z)+(z-z.detach())
        return torch.cat((binary(x@self.basis[:,:self.basis.shape[1]-self.learned]),signs),1),z


def fit_joint(x,y,basis,classes,seed):
    torch.manual_seed(seed)
    model=Joint(basis).to(x.device)
    bits=basis.shape[1]
    linear=nn.Linear(bits,classes).to(x.device)
    mlp=nn.Sequential(nn.Linear(bits,256),nn.GELU(),nn.Linear(256,classes)).to(x.device)
    proto=nn.Linear(bits,classes,bias=False).to(x.device)
    opt=torch.optim.AdamW([*model.parameters(),*linear.parameters(),*mlp.parameters(),*proto.parameters()],
                          lr=.003,weight_decay=.0001)
    generator=torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(60):
        for ids in torch.randperm(len(y),device=x.device,generator=generator).split(4096):
            q,z=model(x[ids])
            cosine=16*F.linear(F.normalize(q),F.normalize(proto.weight))
            loss=(F.cross_entropy(linear(q),y[ids])+F.cross_entropy(mlp(q),y[ids])+
                  F.cross_entropy(cosine,y[ids]))/3
            centered=z-z.mean(0);cov=centered.T@centered/len(z)
            loss+=.1*z.mean(0).square().mean()
            loss+=(cov-torch.diag_embed(cov.diag())).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval()


@torch.no_grad()
def encode(x,method,basis,model):
    values=[]
    for batch in x.split(8192):
        if method=='itq':q=binary(batch@basis)
        elif method=='ssc':q=model(batch)[0]
        elif method=='llc':q=binary(model(batch))
        else:q=torch.cat((binary(batch@basis[:,:basis.shape[1]-64]),binary(model(batch))),1)
        values.append(q)
    signs=torch.cat(values)
    return signs,pack(signs)


def checkpoint_heads(fitted):
    return {'heads':{key:model.state_dict() for key,model in fitted[0].items()},
            'mean':fitted[1],'scale':fitted[2]}


def restore_heads(record,bits,classes,device):
    models={'linear':nn.Linear(bits,classes).to(device),
            'mlp':nn.Sequential(nn.Linear(bits,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,classes)).to(device)}
    for key,model in models.items():model.load_state_dict(record['heads'][key]);model.eval()
    return models,record['mean'],record['scale']


@torch.no_grad()
def evaluate(query,labels,gallery,gallery_labels,fitted,signs):
    models,mean,scale=fitted
    correct={key:np.concatenate([model((batch-mean)/scale).argmax(1).cpu().numpy()
                                 for batch in query.split(8192)])==labels for key,model in models.items()}
    ap,recall=search(query,labels,gallery,gallery_labels,signs)
    return np.stack([correct['linear'],correct['mlp'],ap,recall[:,0]])


def simultaneous(reference,candidates,labels,resamples=10000):
    keys=list(candidates)
    means=[];ses=[];deltas={};strata={}
    for group in reference:
        delta=np.stack([np.asarray(reference[group],dtype='f8')-candidates[key][group] for key in keys])
        groups=[np.flatnonzero(labels[group]==c) for c in np.unique(labels[group])]
        variance=sum((len(ids)/delta.shape[2])**2*delta[:,:,ids].var(2,ddof=1)/len(ids)
                     for ids in groups)
        means.append(delta.mean(2));ses.append(np.sqrt(variance));deltas[group]=delta;strata[group]=groups
    mean=np.concatenate(means,axis=1);se=np.concatenate(ses,axis=1)
    rng=np.random.default_rng(20261127);errors=[]
    for _ in range(resamples//20):
        pieces=[]
        for i,group in enumerate(reference):
            ids=np.concatenate([rng.choice(rows,size=(20,len(rows)),replace=True)
                                for rows in strata[group]],axis=1)
            boot=deltas[group][:,:,ids].mean(3)
            denominator=np.where(ses[i]>1e-12,ses[i],1)
            pieces.append((means[i][:,:,None]-boot)/denominator[:,:,None])
        errors.extend(np.maximum(0,np.concatenate(pieces,axis=1).max(axis=(0,1))))
    critical=float(np.quantile(errors,.95))
    names=[group+'/'+name for group in reference for name in METRICS]
    rows={}
    for i,key in enumerate(keys):
        upper=mean[i]+critical*se[i]
        rows[key]={'signed_losses':mean[i].tolist(),'standard_errors':se[i].tolist(),
                   'max_loss':max(0.,float(mean[i].max())),
                   'upper95':max(0.,float(upper.max())),
                   'limiting_receiver':names[int(upper.argmax())]}
    return {'rows':rows,'critical95':critical,'receivers':names,'resamples':resamples,
            'scope':'fixed objective; simultaneous across candidate lengths and specified receivers',
            'bootstrap':'stratified shared-index standardized max-error, fixed estimated stratum SE',
            'conditional_on':'fixed fitted models and disjoint fixed gallery'}


def partition(y,vy):
    classes=np.random.default_rng(77127).permutation(100)
    groups={'source':np.sort(classes[:64]),'proxy':np.sort(classes[64:80]),'final':np.sort(classes[80:])}
    rng=np.random.default_rng(20261127)
    cal=np.sort(np.concatenate([rng.permutation(np.flatnonzero(y==c))[:100] for c in range(100)]))
    fit=np.setdiff1d(np.arange(len(y)),cal)
    rng=np.random.default_rng(88127)
    gallery=np.sort(np.concatenate([rng.permutation(np.flatnonzero(vy==c))[:20] for c in range(100)]))
    query=np.setdiff1d(np.arange(len(vy)),gallery)
    record={'class_ids':{g:v.tolist() for g,v in groups.items()},'gallery_ids':gallery.tolist(),
            'groups':{},'calibration_seed':20261127,'class_seed':77127,'gallery_seed':88127}
    for group,ids in groups.items():
        fit_ids=fit[np.isin(y[fit],ids)]
        cal_ids=cal[np.isin(y[cal],ids)]
        query_ids=query[np.isin(vy[query],ids)]
        gl=np.searchsorted(ids,vy[gallery]);valid=np.isin(vy[gallery],ids);gl[~valid]=-1
        record['groups'][group]={'fit_ids':fit_ids.tolist(),'calibration_ids':cal_ids.tolist(),
                                'query_ids':query_ids.tolist(),'gallery_labels':gl.tolist()}
    return record


def basis_for(x,bits,seed):
    if bits<=768:return itq_basis(x,bits,seed)
    return torch.cat((itq_basis(x,768,seed),itq_basis(x,bits-768,seed+1000)),1)


@torch.no_grad()
def component_cost(model,basis,x):
    for _ in range(20):model(x)
    torch.cuda.synchronize()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(200)]
    for start,end in events:start.record();model(x);end.record()
    torch.cuda.synchronize()
    latency=np.array([start.elapsed_time(end) for start,end in events])
    return {'projection_and_sketch_state_bytes':sum(t.numel()*t.element_size() for t in model.state_dict().values()),
            'encoder_mean_ms':float(latency.mean()),'encoder_median_ms':float(np.median(latency)),
            'batch':1,'warmup':20,'repetitions':200,'shared_GPU':True,
            'scope':'standardized feature to sign vector; backbone,packing,transport and receiver excluded'}


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.25)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=a.resume)
    identity=json.loads((a.data/'identity.json').read_text())
    if not identity['complete']:raise ValueError('Incomplete public inputs')
    y=np.load(a.data/'y_train.npy',allow_pickle=False)
    vy=np.load(a.data/'y_test.npy',allow_pickle=False)
    meta=partition(y,vy)
    (a.output/'partition.json').write_text(json.dumps(meta,indent=2)+'\n')
    groups=meta['groups'];classes=meta['class_ids'];gallery_ids=np.array(meta['gallery_ids'])
    raw=torch.as_tensor(np.load(a.data/'F_raw_train.npy',allow_pickle=False),device=d)
    test_cache=np.load(a.data/'F_raw_test.npy',mmap_mode='r',allow_pickle=False)
    source_fit=groups['source']['fit_ids']
    mean=raw[source_fit].mean(0);std=raw[source_fit].std(0,unbiased=False).clamp_min(1e-6)
    raw=(raw-mean)/std;center=raw[source_fit].mean(0);raw-=center
    gallery=(torch.as_tensor(np.array(test_cache[gallery_ids]),device=d)-mean)/std-center
    source_y=torch.as_tensor(np.searchsorted(classes['source'],y[source_fit]),device=d)
    result={'complete':False,'bits':BITS,'methods':METHODS,'seeds':[],
            'decisions_locked':False,'tolerance':.01,'input_identity':identity,
            'runner_sha256':digest(Path(__file__)),'seeds_predeclared':[0,1,2],
            'primary_seed':0,'gallery_images':len(gallery_ids)}
    def save():(a.output/'result.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    if a.resume:
        result=json.loads((a.output/'result.json').read_text())
        assert result['decisions_locked'] and len(result['seeds'])==3
        result['resume_runner_sha256']=digest(Path(__file__))
        result['resume_reason']='Read actual frozen gallery bytes, preserving every calibration decision and stored message; log FP32 batch-shape sensitivity.'
        for row in result['seeds']:
            locked=json.loads((a.output/f'seed-{row["seed"]}'/'decision.json').read_text())
            assert row['selected']==locked['selected'] and row['calibration']==locked['calibration']
    for seed in (() if a.resume else (0,1,2)):
        base=a.output/f'seed-{seed}';base.mkdir()
        refs={};reference_cal={};cal_labels={};reference_state={}
        for group in ('source','proxy'):
            item=groups[group];ids=item['fit_ids'];cal=item['calibration_ids']
            labels=torch.as_tensor(np.searchsorted(classes[group],y[ids]),device=d)
            ref=heads(raw[ids],labels,len(classes[group]),seed)
            refs[group]=ref;reference_state[group]=checkpoint_heads(ref)
            cal_labels[group]=np.searchsorted(classes[group],y[cal])
            reference_cal[group]=evaluate(raw[cal],cal_labels[group],gallery,item['gallery_labels'],ref,False)
        torch.save(reference_state,base/'reference_heads.pt')
        llc64,_=fit_llc(raw[source_fit],source_y,64,64,seed,60)
        torch.save(llc64.state_dict(),base/'independent_llc64.pt')
        row={'seed':seed,'rows':{},'selected':{},'calibration':{},'selection_locked':False}
        all_cal={method:{} for method in METHODS}
        for bits in BITS:
            basis=basis_for(raw[source_fit],bits,seed)
            for method in METHODS:
                if method=='ssc':model=fit_joint(raw[source_fit],source_y,basis,64,seed)
                elif method=='llc':model,_=fit_llc(raw[source_fit],source_y,64,bits,seed,60)
                elif method=='llc_split':model=llc64
                else:model=None
                key=f'{method}-{bits}'
                train,train_wire=encode(raw,method,basis,model)
                coded_gallery,gallery_wire=encode(gallery,method,basis,model)
                fitted={};scores={}
                for group in ('source','proxy'):
                    item=groups[group];ids=item['fit_ids'];cal=item['calibration_ids']
                    labels=torch.as_tensor(np.searchsorted(classes[group],y[ids]),device=d)
                    fitted[group]=heads(train[ids],labels,len(classes[group]),seed)
                    scores[group]=evaluate(train[cal],cal_labels[group],coded_gallery,
                                           item['gallery_labels'],fitted[group],True)
                all_cal[method][str(bits)]=scores
                artifact=base/f'{key}_calibration.npz'
                np.savez_compressed(artifact,train_wire=train_wire,gallery_wire=gallery_wire,
                                    **{g:s for g,s in scores.items()})
                torch.save({'sender':None if model is None else model.state_dict(),
                            'method':method,'bits':bits,'basis':basis,'feature_mean':mean,
                            'feature_std':std,'feature_center':center,
                            'heads':{g:checkpoint_heads(v) for g,v in fitted.items()}},base/f'{key}.pt')
                row['rows'][key]={'calibration':{g:s.mean(1).tolist() for g,s in scores.items()},
                                  'calibration_sha256':digest(artifact)}
                print('PROSPECTIVE CAL',seed,key,row['rows'][key],flush=True)
        for method in METHODS:
            limits=simultaneous(reference_cal,all_cal[method],cal_labels)
            row['calibration'][method]=limits
            valid=[bits for bits in BITS if limits['rows'][str(bits)]['upper95']<=.01]
            row['selected'][method]=min(valid) if valid else None
        row['selection_locked']=True;row['locked_unix']=time.time()
        (base/'decision.json').write_text(json.dumps(row,indent=2)+'\n')
        np.savez_compressed(base/'reference_calibration.npz',**reference_cal)
        result['seeds'].append(row);save()
        print('PROSPECTIVE DECISION',seed,row['selected'],flush=True)
    if not a.resume:
        result['decisions_locked']=True;result['all_locked_unix']=time.time();save()
    # All objectives/seeds/length decisions are now immutable. Only now are
    # remaining official queries and final-class training labels used for scoring.
    test=(torch.as_tensor(np.array(test_cache),device=d)-mean)/std-center
    test_labels={g:np.searchsorted(classes[g],vy[item['query_ids']]) for g,item in groups.items()}
    for row in result['seeds']:
        seed=row['seed'];base=a.output/f'seed-{seed}'
        reference_state=torch.load(base/'reference_heads.pt',map_location=d,weights_only=True)
        reference_heads={g:restore_heads(reference_state[g],768,len(classes[g]),d) for g in ('source','proxy')}
        final_fit=groups['final']['fit_ids']
        final_y=torch.as_tensor(np.searchsorted(classes['final'],y[final_fit]),device=d)
        reference_heads['final']=heads(raw[final_fit],final_y,20,seed)
        reference_test={g:evaluate(test[item['query_ids']],test_labels[g],gallery,item['gallery_labels'],
                                   reference_heads[g],False) for g,item in groups.items()}
        row['reference_test']={g:s.mean(1).tolist() for g,s in reference_test.items()}
        for bits in BITS:
            for method in METHODS:
                key=f'{method}-{bits}'
                ck=torch.load(base/f'{key}.pt',map_location=d,weights_only=True)
                if method=='ssc':model=Joint(ck['basis']).to(d)
                elif method=='llc':model=Projection(768,bits).to(d)
                elif method=='llc_split':model=Projection(768,64).to(d)
                else:model=None
                if model is not None:model.load_state_dict(ck['sender']);model.eval()
                code,wire=encode(test,method,ck['basis'],model)
                with np.load(base/f'{key}_calibration.npz',allow_pickle=False) as saved:
                    train=torch.as_tensor(np.unpackbits(saved['train_wire'],axis=1).astype('f4')*2-1,device=d)
                    frozen_gallery=saved['gallery_wire'].copy()
                    changed=int(np.unpackbits(np.bitwise_xor(wire[gallery_ids],frozen_gallery),axis=1).sum())
                    row['rows'][key]['gallery_reencoding_changed_bits']=changed
                    # Gallery images were encoded before calibration. Search reads
                    # those stored messages; later query batches never replace them.
                    wire[gallery_ids]=frozen_gallery
                    code[gallery_ids]=torch.as_tensor(np.unpackbits(frozen_gallery,axis=1).astype('f4')*2-1,device=d)
                fitted={g:restore_heads(ck['heads'][g],bits,len(classes[g]),d) for g in ('source','proxy')}
                fitted['final']=heads(train[final_fit],final_y,20,seed)
                scores={g:evaluate(code[item['query_ids']],test_labels[g],code[gallery_ids],
                                    item['gallery_labels'],fitted[g],True) for g,item in groups.items()}
                row['rows'][key]['test']={g:s.mean(1).tolist() for g,s in scores.items()}
                if seed==0 and method=='ssc':
                    row['rows'][key]['component_cost']=component_cost(model,ck['basis'],test[:1])
                if row['selected'][method]==bits:
                    ref={g:reference_test[g] for g in ('source','proxy')}
                    observed={g:scores[g] for g in ('source','proxy')}
                    labels={g:test_labels[g] for g in ('source','proxy')}
                    row['rows'][key]['confirmation']=simultaneous(ref,{'selected':observed},labels)
                    row['rows'][key]['final_family']=simultaneous({'final':reference_test['final']},
                                                                 {'selected':{'final':scores['final']}},
                                                                 {'final':test_labels['final']})
                path=base/f'{key}_test.npz'
                np.savez_compressed(path,wire=wire,**scores,
                                    **{g+'_reference':s for g,s in reference_test.items()})
                row['rows'][key]['test_sha256']=digest(path)
                print('PROSPECTIVE TEST',seed,key,row['rows'][key],flush=True)
                save()
        # A single fixed quality90 image stream gets identical fitted receivers.
        webp=torch.as_tensor(np.load(a.data/'F_webp90_train.npy',allow_pickle=False),device=d)
        webp_test=torch.as_tensor(np.load(a.data/'F_webp90_test.npy',allow_pickle=False),device=d)
        wm,ws=webp[source_fit].mean(0),webp[source_fit].std(0,unbiased=False).clamp_min(1e-6)
        webp,webp_test=(webp-wm)/ws,(webp_test-wm)/ws
        image_scores={}
        rates=np.load(a.data/'webp90_bits_test.npy',allow_pickle=False)
        for group,item in groups.items():
            fit=item['fit_ids'];labels=torch.as_tensor(np.searchsorted(classes[group],y[fit]),device=d)
            fitted=heads(webp[fit],labels,len(classes[group]),seed)
            scores=evaluate(webp_test[item['query_ids']],test_labels[group],webp_test[gallery_ids],
                            item['gallery_labels'],fitted,False)
            image_scores[group]=scores
        row['webp90']={g:{'scores':s.mean(1).tolist(),
                          'mean_serialized_bits':float(rates[groups[g]['query_ids']].mean())}
                       for g,s in image_scores.items()}
        np.savez_compressed(base/'webp90_test.npz',**image_scores)
        save()
    result['complete']=True;result['end_unix']=time.time();save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
