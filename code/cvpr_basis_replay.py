"""Source-basis correction on full public feature splits; remote CPU-only runner."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import ssc_struct_train as S

def dump(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def basis(x,y,mode,k,seed):
    if not 1 <= k <= x.shape[1]:raise ValueError('bits must be in [1, feature dimension]')
    rng=np.random.RandomState(seed)
    if mode in ('prefix','prefix_centered'):ids=np.arange(min(20000,len(x)))
    elif mode=='balanced':ids=np.concatenate([rng.permutation(np.flatnonzero(y==c))[:200] for c in np.unique(y)])
    else:ids=np.arange(len(x))
    calibration=x[ids].astype(np.float64);center=calibration.mean(0);calibration-=center
    covariance=calibration.T@calibration/max(1,len(calibration)-1)
    eig,w=np.linalg.eigh(covariance);w=w[:,np.argsort(eig)[::-1][:k]].astype(np.float32)
    return w,center.astype(np.float32),ids,{'fit_rows':len(ids),'fit_classes':len(np.unique(y[ids])),
              'center_applied':mode!='prefix',
              'fit_indices_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()}
def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def encode(x,w,center):return np.where((x-center)@w>=0,1.,-1.).astype(np.float32)
def normalize_probe_features(train, test):
    """Standardize active columns using train statistics; suppress constant columns."""
    train, test = np.asarray(train), np.asarray(test)
    if (train.ndim != 2 or test.ndim != 2 or not train.shape[0] or not test.shape[0]
            or not train.shape[1] or train.shape[1] != test.shape[1]):
        raise ValueError('train and test must be nonempty matrices with matching columns')
    for x in (train, test):
        if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError('features must be finite and real')
    active = np.any(train != train[:1], axis=0)
    # Preserve the original expression and dtype for every active column.
    mu = train.mean(0); sd = train.std(0) + 1e-8
    sd[~active] = 1
    a = ((train - mu) / sd).astype(np.float32)
    t = ((test - mu) / sd).astype(np.float32)
    a[:, ~active] = 0; t[:, ~active] = 0
    if not np.isfinite(a).all() or not np.isfinite(t).all():
        raise ValueError('normalized features must be finite')
    return a, t, active

def evaluate(train,ytrain,test,ytest,seed,steps,nclass,out):
    a,t,active=normalize_probe_features(train,test)
    ytrain,ytest=np.asarray(ytrain),np.asarray(ytest)
    if (ytrain.ndim!=1 or ytest.ndim!=1 or len(ytrain)!=len(a) or len(ytest)!=len(t)
            or not np.issubdtype(ytrain.dtype,np.integer) or not np.issubdtype(ytest.dtype,np.integer)
            or not isinstance(nclass,(int,np.integer)) or isinstance(nclass,(bool,np.bool_)) or nclass<1
            or ytrain.min()<0 or ytest.min()<0 or ytrain.max()>=nclass or ytest.max()>=nclass):
        raise ValueError('labels must be integer vectors in [0,nclass) matching features')
    a=torch.from_numpy(a);t=torch.from_numpy(t);y=torch.from_numpy(ytrain.astype(np.int64,copy=False))
    torch.manual_seed(seed);head=torch.nn.Linear(a.shape[1],nclass)
    head=S._train_probe_mb(head,a,y,steps=steps,bs=4096,lr=.003,wd=.0001,seed=seed)
    assert not head.training
    with torch.no_grad():pred=head(t).argmax(1).numpy()
    np.savez_compressed(out,pred=pred,y=ytest)
    return {'top1':float(np.mean(pred==ytest)),'n_train':len(ytrain),'n_eval':len(ytest),'readout':'linear',
            'steps':steps,'lr':.003,'wd':.0001,'seed':seed,'predictions':out.name,
            'predictions_sha256':file_hash(out),'eval_mode':True,
            'active_columns':int(active.sum()),'constant_columns':int((~active).sum()),
            'normalization':'train_mean_std_plus_1e-8_constant_columns_zeroed'}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--bits',type=int,default=128);ap.add_argument('--steps',type=int,default=1000)
    args=ap.parse_args();assert not os.environ.get('CUDA_VISIBLE_DEVICES',''), 'This runner is CPU-only.'
    if args.threads<1 or args.steps<1:raise ValueError('threads and steps must be positive')
    torch.set_num_threads(args.threads);p=Path(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    result_path=out/'result.json';r=json.loads(result_path.read_text()) if result_path.exists() else {'meta':{'phase':'source_basis_replay','bits':args.bits,'seed':args.seed,'device':'cpu','threads':args.threads,'no_target_encoder_fitting':True,'started_at':time.time(),'gpu_limit_after_0740':2},'rows':[],'bases':{}}
    expected={'bits':args.bits,'seed':args.seed,'steps':args.steps,'script_sha256':file_hash(Path(__file__)),'probe_sha256':file_hash(Path(S.__file__))}
    for key,value in expected.items():
        if key in r['meta'] and r['meta'][key]!=value:raise ValueError('incompatible resume: '+key)
    r['meta'].update(expected,status='running',normalization='source_train_zscore',bit_order='little',sign_zero=1)
    f=np.load(p/'F_train.npy').astype(np.float32);y=np.load(p/'y_train.npy').astype(np.int64);mu=f.mean(0);sd=f.std(0)+1e-8;x=(f-mu)/sd
    np.savez_compressed(out/'source_normalizer.npz',mean=mu,std=sd)
    r['meta']['prefix_classes']=int(len(np.unique(y[:20000])));r['meta']['source_classes']=int(len(np.unique(y)));dump(result_path,r)
    targets=[('in100','F_train.npy','y_train.npy','F_val.npy','y_val.npy'),('cifar','F_cifar_train.npy','y_cifar_train.npy','F_cifar_test.npy','y_cifar_test.npy'),('flowers','F_flowers_train.npy','y_flowers_train.npy','F_flowers_test.npy','y_flowers_test.npy'),('awa2','F_awa2_train.npy','y_awa2_train.npy','F_awa2_test.npy','y_awa2_test.npy')]
    if 'data_files' not in r['meta']:
        r['meta']['data_files']={name:{'sha256':file_hash(p/name),'bytes':(p/name).stat().st_size}
                                for name in sorted({name for target,*names in targets for name in names})};dump(result_path,r)
    for method in ['clean','prefix','prefix_centered','balanced','all']:
        w=None;center=None
        if method!='clean':
            cache=out/f'basis_{method}.npz'
            if cache.exists():
                with np.load(cache) as z:w=z['basis'];center=z['center']
            else:
                w,center,ids,info=basis(x,y,method,args.bits,args.seed)
                if method=='prefix':center=np.zeros_like(center)
                np.savez_compressed(cache,basis=w,center=center,fit_indices=ids);r['bases'][method]=info;dump(result_path,r)
        for target,ft,yt,fe,ye in targets:
            key=f'{method}:{target}'
            if any(row['key']==key for row in r['rows']):continue
            st=time.time();print('START',key,flush=True)
            tr=(np.load(p/ft).astype(np.float32)-mu)/sd;te=(np.load(p/fe).astype(np.float32)-mu)/sd
            ytr=np.load(p/yt).astype(np.int64);yte=np.load(p/ye).astype(np.int64)
            if w is not None:
                tr=encode(tr,w,center);te=encode(te,w,center)
                np.savez_compressed(out/f'{method}_{target}_codes.npz',train=np.packbits(tr>0,axis=1,bitorder='little'),test=np.packbits(te>0,axis=1,bitorder='little'),bits=args.bits)
            nclass=int(ytr.max())+1
            if ytr.min()<0 or yte.min()<0 or yte.max()>=nclass:raise ValueError('invalid label mapping')
            row=evaluate(tr,ytr,te,yte,args.seed,args.steps,nclass,out/f'{method}_{target}_preds.npz');row.update(key=key,method=method,dataset=target,seconds=time.time()-st,payload_bits=args.bits if w is not None else None,bpp=args.bits/(32**2 if target=='cifar' else 224**2) if w is not None else None);r['rows'].append(row);dump(result_path,r);print('DONE',key,row['top1'],row['seconds'],flush=True)
            del tr,te
    r['meta']['finished_at']=time.time();r['meta']['status']='complete';dump(result_path,r)
if __name__=='__main__':main()
