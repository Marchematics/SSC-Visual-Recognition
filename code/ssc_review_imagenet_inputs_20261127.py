"""Remote-only public-shard identity audit and portable ImageNet-100 extraction."""
import argparse
import io
import json
import urllib.request
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import torch
import timm
from safetensors.torch import load_file
from timm.models.vision_transformer import checkpoint_filter_fn
from ssc_residual_transfer import digest
from ssc_review_cifar_inputs_20261127 import MODEL,tensor_hash,transform


def run(a):
    pa.set_cpu_count(2);pa.set_io_thread_count(2)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.25)
    a.output.mkdir(exist_ok=False)
    repo='clane9/imagenet-100'
    def get(url):
        with urllib.request.urlopen(url,timeout=30) as f:return json.load(f)
    if a.metadata is not None:
        metadata=json.loads(a.metadata.read_text())
        assert metadata['repository']==repo
        revision=metadata['revision'];public=metadata['files']
    else:
        revision=get('https://huggingface.co/api/datasets/'+repo)['sha']
        public=get('https://huggingface.co/api/datasets/'+repo+'/tree/'+revision+'/data?expand=false')
    public={Path(item['path']).name:item for item in public}
    groups={'train':[a.raw/f'train-{i:05d}-of-00017.parquet' for i in range(17)],
            'val':[a.raw/'imagenet100_val.parquet']}
    records={};labels={}
    for split,paths in groups.items():
        rows=[];ys=[];offset=0
        for i,path in enumerate(paths):
            public_name=path.name if split=='train' else 'validation-00000-of-00001.parquet'
            item=public[public_name];h=digest(path)
            assert h==item['lfs']['oid'] and path.stat().st_size==item['size']
            y=pq.read_table(path,columns=['label'])['label'].to_numpy().astype('i8')
            rows.append({'public_file':'data/'+public_name,'local_file':path.name,'sha256':h,
                         'bytes':path.stat().st_size,'rows':len(y),'first_global_row':offset})
            ys.append(y);offset+=len(y)
        labels[split]=np.concatenate(ys);records[split]=rows
        if a.features is not None:
            np.testing.assert_array_equal(labels[split],np.load(a.features/f'y_{split}.npy',allow_pickle=False))
    assert len(labels['train'])==126689 and len(labels['val'])==5000
    if digest(a.weights)!='55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b':
        raise ValueError('Wrong pinned checkpoint')
    model=timm.create_model(MODEL,pretrained=False,num_classes=0,img_size=224)
    state=checkpoint_filter_fn(load_file(str(a.weights)),model)
    model.load_state_dict(state,strict=True);model=model.cuda().eval()
    result={'complete':False,'repository':repo,'revision':revision,'shards':records,
            'weights_sha256':digest(a.weights),'model_state_sha256':tensor_hash(model),
            'transform':'public160px-short-side PNG ->RGB->bicubic256x256->center224->FP32/255->ImageNetmeanSD',
            'row_identity':'repository@revision:public_file#row; global rows concatenate train shard indices0..16, original parquet row order',
            'runner_sha256':digest(Path(__file__)),'mode':a.mode,'checks':[]}
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    for split,paths in groups.items():
        output=(np.lib.format.open_memmap(a.output/f'F_{split}.npy',mode='w+',dtype='f4',shape=(len(labels[split]),768))
                if a.mode=='extract' else None)
        offset=0
        for path,identity in zip(paths,records[split]):
            if a.mode=='audit':
                count=64 if split=='val' else 1
                ids=np.linspace(0,identity['rows']-1,count,dtype=int)
            else:ids=np.arange(identity['rows'])
            # The image is identified by its immutable public shard and row.
            images=pq.read_table(path,columns=['image'])['image']
            values=[]
            for start in range(0,len(ids),a.batch):
                batch_ids=ids[start:start+a.batch]
                tensors=[]
                for i in batch_ids:
                    value=images[int(i)].as_py();blob=value['bytes'] if isinstance(value,dict) else value
                    tensors.append(transform(Image.open(io.BytesIO(blob))))
                x=torch.stack(tensors).cuda()
                with torch.inference_mode():f=model((x-mean)/std).float().cpu().numpy()
                if output is not None:output[offset+batch_ids]=f
                if a.mode=='audit':values.append(f)
            if a.mode=='audit':
                f=np.concatenate(values)
                expected=np.load(a.features/f'F_{split}.npy',mmap_mode='r',allow_pickle=False)[offset+ids]
                error=float(np.max(np.abs(f-expected)))
                result['checks'].append({'split':split,'public_file':identity['public_file'],
                                         'rows_checked':ids.tolist(),'max_absolute_feature_error':error,
                                         'reference_feature_sha256':digest(a.features/f'F_{split}.npy')})
                print('IMAGE INPUT AUDIT',split,path.name,len(ids),error,flush=True)
            offset+=identity['rows'];del images
        if output is not None:
            output.flush();np.save(a.output/f'y_{split}.npy',labels[split])
    result['complete']=True
    if a.mode=='audit':
        result['preregistered_tolerance']=.001
        result['feature_pipeline_compatible']=all(c['max_absolute_feature_error']<=.001 for c in result['checks'])
    (a.output/'identity.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','weights','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--features',type=Path)
    p.add_argument('--metadata',type=Path,help='Pinned public HF shard metadata; avoids mutable-main and network access')
    p.add_argument('--mode',choices=['audit','extract'],required=True)
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    if a.mode=='audit' and a.features is None:p.error('--audit requires --features')
    run(a)
