"""Remote-only fixed full-dimensional OPQ reference on the original ten archive pairs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_review_locked_full_opq_20261127 import fit_opq,representation
from ssc_review_paired_geometry_20261127 import linear_readout,fit_search
from ssc_review_exact_search_20261127 import search


def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
    a.output.mkdir(parents=True,exist_ok=False);d=torch.device('cuda:0')
    raw=torch.as_tensor(np.load(a.data/'F_train.npy'),device=d);test_raw=torch.as_tensor(np.load(a.data/'F_val.npy'),device=d)
    y=np.load(a.data/'y_train.npy');vy=np.load(a.data/'y_val.npy')
    result={'complete':False,'first':a.first,'last':a.last,'rows':[],
      'protocol':{'bits':128,'dimensions':768,'subquantizers':16,'centroids':256,'rotation_stages':4,'lloyd_steps_per_stage':10,'receiver_steps':1000,'search_epochs':60,'tuned_on_official_queries':False}}
    for seed in range(a.first,a.last):
        base=a.original/f'causal_pairs/ImageNet100-seed-{seed}';meta=json.loads((base/'partition.json').read_text())
        old=torch.load(base/'joint-128-32.pt',map_location=d,weights_only=True)
        x=(raw-old['mean'])/old['std']-old['center'];test=(test_raw-old['mean'])/old['std']-old['center']
        sf=np.array(meta['source_fit']);pf=np.array(meta['later_fit']);sq=np.array(meta['source_queries']);pq=np.array(meta['later_queries']);gallery=np.array(meta['gallery'])
        source=np.array(meta['source_classes']);later=np.array(meta['later_classes'])
        sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d);py=torch.as_tensor(np.searchsorted(later,y[pf]),device=d)
        state={'method':'opq','basis':torch.eye(768,device=d),'mean':old['mean'],'std':old['std'],'center':old['center']}
        state['rotation'],state['books']=fit_opq(x[sf],state['basis'])
        tc,tw=representation(x,state);vc,vw=representation(test,state)
        assert tw.dtype==vw.dtype==np.uint8 and tw.shape[1]==vw.shape[1]==16
        pred,head=linear_readout(tc[sf],sy,vc[sq],80,seed)
        sap,_=search(vc[sq],vy[sq],vc[gallery],vy[gallery],False,sq,gallery)
        tap,_=search(vc[pq],vy[pq],vc[gallery],vy[gallery],False,pq,gallery)
        emb,receiver=fit_search(tc[pf],py,vc,20,seed,'mlp')
        nap,_=search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
        row={'seed':seed,'method':'opq','source_linear':float((pred==np.searchsorted(source,vy[sq])).mean()),
             'source_mixed_map':float(sap.mean()),'later_mixed_map':float(tap.mean()),'MLP_search_map':float(nap.mean())}
        state.update(source_head=head,receiver=receiver);torch.save(state,a.output/f'opq-{seed}.pt')
        np.savez_compressed(a.output/f'opq-{seed}.npz',train_wire=tw,test_wire=vw,source_prediction=pred,source_ap=sap,later_ap=tap,neural_ap=nap)
        del tc,vc,emb;torch.cuda.empty_cache()
        restored=torch.load(a.output/f'opq-{seed}.pt',map_location=d,weights_only=True)
        tc,rtw=representation(x,restored);vc,rvw=representation(test,restored)
        assert np.array_equal(tw,rtw) and np.array_equal(vw,rvw)
        replay=nn.Linear(768,80).to(d);replay.load_state_dict(restored['source_head']['model']);replay.eval()
        with torch.no_grad():rp=replay((vc[sq]-head['mean'])/head['std']).argmax(1).cpu().numpy()
        assert np.array_equal(pred,rp)
        for ids,expected in ((sq,sap),(pq,tap)):
            ap,_=search(vc[ids],vy[ids],vc[gallery],vy[gallery],False,ids,gallery);np.testing.assert_allclose(ap,expected,atol=2e-7,rtol=0)
        net=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Linear(256,64)).to(d);net.load_state_dict(restored['receiver']['model']);net.eval()
        with torch.no_grad():emb=net((vc-receiver['mean'])/receiver['std'])
        ap,_=search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery);np.testing.assert_allclose(ap,nap,atol=2e-7,rtol=0)
        row['checkpoint_wire_and_scores_replayed']=True;result['rows'].append(row)
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('OPQ ARCHIVE',row,flush=True)
        del x,test,tc,vc,emb,state,restored,net,replay,old;torch.cuda.empty_cache()
    result['complete']=len(result['rows'])==a.last-a.first
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','original','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--first',type=int,required=True);p.add_argument('--last',type=int,required=True);main(p.parse_args())
