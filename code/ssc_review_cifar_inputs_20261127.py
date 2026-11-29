"""Remote-only, reproducible official CIFAR extraction and serialized WebP reference."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, features
import timm
import torch

MODEL = 'vit_base_patch14_dinov2.lvd142m'
MD5 = {'train':'16019d7e3df5f24257cddd939b257f8d',
       'test':'f0ef6b0ae62326f3e7ffdfab6717acfc',
       'meta':'7973b15100ade9c7d40fb424638fde48'}


def file_hash(path, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def tensor_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def transform(image):
    image=image.convert('RGB').resize((256,256),Image.Resampling.BICUBIC).crop((16,16,240,240))
    return torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.25)
    a.output.mkdir(exist_ok=False)
    for name,expected in MD5.items():
        if file_hash(a.raw/name,'md5')!=expected:raise ValueError('Official CIFAR checksum mismatch')
    model=timm.create_model(MODEL,pretrained=a.weights is None,num_classes=0,
                            dynamic_img_size=True).cuda().eval()
    if a.weights is not None:
        if a.weights.suffix=='.safetensors':
            from safetensors.torch import load_file
            state=load_file(str(a.weights))
        else:state=torch.load(a.weights,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
    identity={'complete':False,'model':MODEL,'state_sha256':tensor_hash(model),
              'pretrained_cfg':model.pretrained_cfg,'official_pickle_md5':MD5,
              'versions':{k:importlib.metadata.version(k) for k in ('torch','torchvision','timm','Pillow','numpy')},
              'webp_version':features.version('webp'),'webp_quality':90,'webp_method':6,
              'transform':'PIL RGB,bicubic resize256x256,center crop224,FP32 /255,ImageNet mean/SD',
              'feature_token':'CLS','dynamic_img_size':True,'TF32':False,'rows':{},
              'row_ID':'official pickle filename at its original row index'}
    try:
        from huggingface_hub import try_to_load_from_cache
        cached=try_to_load_from_cache('timm/'+MODEL,'model.safetensors')
        if isinstance(cached,str):
            parts=Path(cached).parts
            identity['checkpoint_revision']=parts[parts.index('snapshots')+1]
            identity['checkpoint_sha256']=file_hash(Path(cached))
            identity['checkpoint_repo']='timm/'+MODEL
    except (ValueError,OSError):pass
    mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
    for split,n in [('train',50000),('test',10000)]:
        with (a.raw/split).open('rb') as f:record=pickle.load(f,encoding='latin1')
        images=record['data'].reshape(-1,3,32,32).transpose(0,2,3,1)
        labels=np.asarray(record['fine_labels'],dtype='i8')
        if len(labels)!=n:raise ValueError('Wrong official split size')
        outputs={name:np.lib.format.open_memmap(a.output/f'F_{name}_{split}.npy',mode='w+',dtype='f4',shape=(n,768))
                 for name in ('raw','webp90')}
        rates=np.zeros(n,dtype='i8')
        with (a.output/f'rows_{split}.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['row','official_filename','class_id'])
            writer.writerows(zip(range(n),record['filenames'],labels.tolist()))
        for start in range(0,n,a.batch):
            raw_batch,webp_batch=[],[]
            for i in range(start,min(start+a.batch,n)):
                image=Image.fromarray(images[i])
                raw_batch.append(transform(image))
                stream=io.BytesIO();image.save(stream,format='WEBP',quality=90,method=6,lossless=False)
                data=stream.getvalue();rates[i]=8*len(data)
                webp_batch.append(transform(Image.open(io.BytesIO(data))))
            with torch.inference_mode():
                for name,values in [('raw',raw_batch),('webp90',webp_batch)]:
                    batch=torch.stack(values).cuda()
                    result=model((batch-mean)/std).float().cpu().numpy()
                    if result.shape!=(len(values),768) or not np.isfinite(result).all():
                        raise ValueError('Invalid backbone features')
                    outputs[name][start:start+len(values)]=result
            if start%4096==0:print('EXTRACT',split,start,n,flush=True)
        for value in outputs.values():value.flush()
        np.save(a.output/f'y_{split}.npy',labels)
        np.save(a.output/f'webp90_bits_{split}.npy',rates)
        identity['rows'][split]={'rows':n,'mean_webp_bits':float(rates.mean()),
                                'row_mapping_sha256':file_hash(a.output/f'rows_{split}.csv'),
                                'raw_feature_sha256':file_hash(a.output/f'F_raw_{split}.npy'),
                                'webp_feature_sha256':file_hash(a.output/f'F_webp90_{split}.npy'),
                                'labels_sha256':file_hash(a.output/f'y_{split}.npy')}
        (a.output/'identity.json').write_text(json.dumps(identity,indent=2,default=str)+'\n')
    identity['complete']=True
    (a.output/'identity.json').write_text(json.dumps(identity,indent=2,default=str)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--batch',type=int,default=32)
    run(p.parse_args())
