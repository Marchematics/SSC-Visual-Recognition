"""Remote-only locked allocation confirmation on new CIFAR80/20 class partitions."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ssc_residual_transfer import digest
from ssc_review_prospective_20261127 import basis_for,Joint
from ssc_review_paired_geometry_20261127 import train,encode,linear_readout,fit_search,search
from ssc_review_controls_20261127 import fit_llc,Projection
from ssc_review_allocation_controls_20261127 import encode as hybrid_encode
from ssc_review_exact_search_20261127 import search as cosine_search
import bits_official_port as BITS

PLAN={'class_seeds':[38101,38102,38103],'sender_seed':31,'source_classes':80,'later_classes':20,
      'bits':128,'learned':32,'source_epochs':60,'llc_epochs':120,'readout_steps':1000,'search_epochs':60,
      'later_label_budgets':[400,20],'few_row_seed':61327,'source_accuracy_tolerance_pp':2,
      'selection':'96+32 chosen from ImageNet allocation exploration;locked here before any new partition score;no CIFARretuning',
      'methods':['opq'],'OPQ':'full768-dimensionalOPQ,16x8bits,identityinitialization,4rotationstages,10fullsourceLloydsteps/stage',
      'service':'pointwise sourceclassification within2ppofsamepartitionfloat;reportallsource/latermetrics andPareto;separatefromoriginalonepointfamily screen'}

def pq_indices(z,books):
    return torch.stack([(z[:,i*(z.shape[1]//16):(i+1)*(z.shape[1]//16)].square().sum(1)[:,None]+b.square().sum(1)[None,:]-2*z[:,i*(z.shape[1]//16):(i+1)*(z.shape[1]//16)]@b.T).argmin(1) for i,b in enumerate(books)],1)

def pq_decode(ids,books):return torch.cat([b[ids[:,i].long()] for i,b in enumerate(books)],1)

def fit_opq(x,basis):
    z=x@basis;rot=torch.eye(basis.shape[1],device=x.device);g=torch.Generator(device=x.device).manual_seed(31)
    books=[z[torch.randperm(len(z),device=x.device,generator=g)[:256],i*(basis.shape[1]//16):(i+1)*(basis.shape[1]//16)].clone() for i in range(16)]
    for outer in range(4):
        v=z@rot
        for _ in range(10):
            ids=pq_indices(v,books)
            for i,b in enumerate(books):
                assignment=F.one_hot(ids[:,i],256).to(x.dtype);count=assignment.sum(0)
                books[i]=torch.where((count>0)[:,None],assignment.T@v[:,i*(basis.shape[1]//16):(i+1)*(basis.shape[1]//16)]/count.clamp_min(1)[:,None],b)
        if outer<3:
            decoded=pq_decode(pq_indices(v,books),books);u,_,vh=torch.linalg.svd(z.T@decoded,full_matrices=False);rot=u@vh
    return rot,books

def representation(x,state):
    name=state['method'];basis=state['basis']
    if name=='float':return x,None
    if name in ('joint','masked'):
        model=Joint(basis,32).to(x.device);model.load_state_dict(state['model']);model.eval();return encode(x,basis,model)
    if name=='itq':return encode(x,basis)
    if name=='llc':
        model=Projection(768,32).to(x.device);model.load_state_dict(state['model']);model.eval();return hybrid_encode(x,basis,model)
    if name=='BITS':
        w=state['bits_weight'].cpu().numpy();wire=np.concatenate([np.packbits(p.cpu().numpy().astype('f8')@w>=0,axis=1) for p in x.split(4096)])
        return torch.as_tensor(np.unpackbits(wire,axis=1).astype('f4')*2-1,device=x.device),wire
    rot,books=state['rotation'],state['books'];parts=[];wires=[]
    for p in x.split(2048):
        ids=pq_indices((p@basis)@rot,books);parts.append(pq_decode(ids,books)@rot.T@basis.T);wires.append(ids.to(torch.uint8).cpu().numpy())
    return torch.cat(parts),np.concatenate(wires)

def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False);(a.output/'plan.json').write_text(json.dumps(PLAN,indent=2)+'\n')
    paths=[a.data/n for n in ('F_raw_train.npy','y_train.npy','F_raw_test.npy','y_test.npy')]
    raw,y,val,vy=[np.load(p,allow_pickle=False) for p in paths];raw,val=torch.as_tensor(raw,device=d),torch.as_tensor(val,device=d)
    r={'complete':False,'rows':[],'plan':PLAN,'plan_sha256':digest(a.output/'plan.json'),'plan_locked_unix':time.time(),
       'inputs':{str(p):digest(p) for p in paths},'runner_sha256':digest(Path(__file__)),'partitions':[]}
    def save():
        temp=a.output/'result.partial';temp.write_text(json.dumps(r,indent=2)+'\n');temp.replace(a.output/'result.json')
    rng=np.random.default_rng(20261127);cal=np.sort(np.concatenate([rng.permutation(np.flatnonzero(y==c))[:100] for c in range(100)]));fit=np.setdiff1d(np.arange(len(y)),cal)
    rng=np.random.default_rng(88127);gallery=np.sort(np.concatenate([rng.permutation(np.flatnonzero(vy==c))[:20] for c in range(100)]));queries=np.setdiff1d(np.arange(len(vy)),gallery)
    for split,class_seed in enumerate(PLAN['class_seeds']):
        if time.time()>1795735020:break
        order=np.random.default_rng(class_seed).permutation(100);source,later=np.sort(order[:80]),np.sort(order[80:]);sf=fit[np.isin(y[fit],source)];tf=fit[np.isin(y[fit],later)]
        sq=queries[np.isin(vy[queries],source)];tq=queries[np.isin(vy[queries],later)]
        rng=np.random.default_rng(61327);few=np.sort(np.concatenate([rng.permutation(tf[y[tf]==c])[:20] for c in later]))
        mean=raw[sf].mean(0);std=raw[sf].std(0,unbiased=False).clamp_min(1e-6);x=(raw-mean)/std;center=x[sf].mean(0);x-=center;v=(val-mean)/std-center
        basis=torch.eye(768,device=d);sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d)
        meta={'source_classes':source.tolist(),'later_classes':later.tolist(),'source_fit':sf.tolist(),'later_fit':tf.tolist(),'few_fit':few.tolist(),'source_queries':sq.tolist(),'later_queries':tq.tolist(),'gallery':gallery.tolist()}
        (a.output/f'partition-{split}.json').write_text(json.dumps(meta)+'\n')
        for method in PLAN['methods']:
            state={'method':method,'basis':basis,'mean':mean,'std':std,'center':center};profile=None
            if method in ('joint','masked'):
                model,profile=train(x[sf],sy,basis,32,80,31,method=='masked');state['model']=model.state_dict()
            elif method=='llc':state['model']=fit_llc(x[sf],sy,80,32,31,60)[0].state_dict()
            elif method=='opq':state['rotation'],state['books']=fit_opq(x[sf],basis)
            elif method=='BITS':
                b=BITS.BITS(768,80,31);xx=x[sf].cpu().numpy();yy=sy.cpu().numpy()
                for first in range(0,80,20):mask=(yy>=first)&(yy<first+20);b.fit_chunk(xx[mask],yy[mask])
                assert b.weight.shape==(768,128);state['bits_weight']=torch.from_numpy(b.weight)
            tr,tw=representation(x,state);code,vw=representation(v,state);arrays={};scores={};heads={}
            if tw is not None:arrays.update(train_wire=tw,test_wire=vw)
            for group,ids,q,classes in [('source',sf,sq,source),('later',tf,tq,later),('few',few,tq,later)]:
                labels=torch.as_tensor(np.searchsorted(classes,y[ids]),device=d);pred,head=linear_readout(tr[ids],labels,code[q],len(classes),31)
                arrays[group+'_prediction']=pred;arrays[group+'_labels']=np.searchsorted(classes,vy[q]);heads[group]=head;scores[group+'_accuracy']=float((pred==arrays[group+'_labels']).mean())
            for group,q in [('source',sq),('later',tq)]:
                ap,_=(cosine_search(code[q],vy[q],code[gallery],vy[gallery],False,q,gallery) if method in ('float','opq') else search(code[q],vy[q],code[gallery],vy[gallery],0,4,2718,q,gallery))
                arrays[group+'_ap']=ap;scores[group+'_mAP']=float(ap.mean())
            search_heads={}
            for group,ids in [('later',tf),('few',few)]:
                labels=torch.as_tensor(np.searchsorted(later,y[ids]),device=d);emb,head=fit_search(tr[ids],labels,code,20,31,'mlp')
                ap,_=cosine_search(emb[tq],vy[tq],emb[gallery],vy[gallery],False,tq,gallery);arrays[group+'_neural_ap']=ap;search_heads[group]=head;scores[group+'_neural_mAP']=float(ap.mean())
            state['heads']=heads;state['search_heads']=search_heads;prefix=a.output/f'{split}-{method}';torch.save(state,str(prefix)+'.pt');np.savez_compressed(str(prefix)+'.npz',**arrays)
            r['rows'].append({'split':split,'class_seed':class_seed,'method':method,'bits':24576 if method=='float' else 128,'training':profile,**scores,
                              'npz_sha256':digest(Path(str(prefix)+'.npz')),'checkpoint_sha256':digest(Path(str(prefix)+'.pt'))});save();print('LOCKED CONFIRMATION',split,method,scores,flush=True)
        r['partitions'].append(split);save()
    r['complete']=True;r['deadline_truncated']=len(r['partitions'])<3;r['end_unix']=time.time();save()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
