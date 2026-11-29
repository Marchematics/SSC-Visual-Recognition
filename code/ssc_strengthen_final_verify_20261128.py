"""Remote-only saved-byte and checkpoint confirmation; no local datasets."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from train_full_ssc import Hash,codes
from ssc_struct_train import preprocess_pair

def main(a):
    r=json.loads((a.run/'confirmation.json').read_text())
    expected={(b,s) for b in (16,32,64,128) for s in (0,1,2)}
    assert r['complete'] and {(v['bits'],v['seed']) for v in r['rows']}==expected
    assert len(r['rows'])==len(expected)
    for row in r['rows']:
        assert all(np.isfinite(v) and 0<=v<=1 for v in row['scores'].values())
    assert r['decision']['official_test_opened'] is False
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15)
    raw=[np.load(a.data/f'F_{s}.npy').astype('f4') for s in ('train','val')]
    x,v=preprocess_pair(*raw);del raw
    tensors=[torch.as_tensor(z,device='cuda:0') for z in (x,v)]
    checks=[]
    for bits,seed in sorted(expected):
        model=Hash(768,bits,hidden=2048).cuda().eval()
        model.load_state_dict(torch.load(a.run/f'encoder-{bits}-{seed}.pt',weights_only=True))
        with np.load(a.run/f'wire-{bits}-{seed}.npz',allow_pickle=False) as data:
            for name,t in zip(('train_wire','eval_wire'),tensors):
                wire=data[name];assert wire.dtype==np.uint8 and wire.shape==(len(t),bits//8)
                assert np.array_equal(np.packbits(codes(model,t)>0,axis=1),wire)
        checks.append({'bits':bits,'seed':seed,'saved_bytes_and_checkpoint_match':True})
        del model;torch.cuda.empty_cache()
    retrieval_rows=[]
    from ssc_receiver_replay import retrieval
    vy=np.load(a.data/'y_val.npy')
    for seed in (0,1,2):
        with np.load(a.run/f'wire-128-{seed}.npz',allow_pickle=False) as data:
            signs=np.unpackbits(data['eval_wire'],axis=1).astype('f4')*2-1
        ap,recall=retrieval(torch.as_tensor(signs,device='cuda:0'),vy)
        retrieval_rows.append({'seed':seed,'map':float(ap.mean()),'recall':recall.mean(0).tolist()})
    out={'retrieval':retrieval_rows,'complete':True,'verified_at':time.time(),'rows':checks,'confirmation_complete':True,'all_scores_finite':True}
    (a.run/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print('VERIFIED',len(checks),'complete saved-byte/checkpoint rows',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    main(p.parse_args())
