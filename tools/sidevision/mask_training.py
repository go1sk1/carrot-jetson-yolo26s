"""Incremental YOLOP segmentation-head training with route-separated holdout."""
import hashlib
import json
from pathlib import Path
import time

from .core import sha256
from .learning_events import write_json


def original_frame(source,frame):
    import cv2
    if source.is_dir():
        from .runner import IMAGE_EXT
        paths=sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file())
        result=cv2.imread(str(paths[frame['index']]))
    else:
        cap=cv2.VideoCapture(str(source));result=None
        try:
            # Match the original sequential decode, including TS/VFR indexing.
            for _ in range(frame['index']+1):ok,result=cap.read()
            if not ok:result=None
        finally:cap.release()
    if result is None or result.shape[:2]!=(frame['height'],frame['width']):raise ValueError('Original frame unavailable')
    return result


def collect(review,library):
    import numpy as np
    library=Path(library);library.mkdir(parents=True,exist_ok=True)
    records=[]
    for metadata in sorted((Path(review)/'mask-labels').glob('*.json')):
        item=json.loads(metadata.read_text(encoding='utf-8'));labels=metadata.with_suffix('.npz');image=Path(item['image'])
        if item.get('origin')!='human_pixels' or item.get('split') not in ('train','val','test'):raise ValueError('Invalid label provenance')
        if sha256(image)!=item['image_sha256'] or sha256(labels)!=item['labels_sha256']:raise ValueError('Road label checksum mismatch')
        with np.load(labels,allow_pickle=False) as z:array=z['labels']
        if array.ndim!=3 or array.shape[0]!=2 or not np.isin(array,[0,1,255]).all():raise ValueError('Invalid road labels')
        if not (array!=255).any():continue
        digest=hashlib.sha256((item['image_sha256']+item['labels_sha256']).encode()).hexdigest()
        target=library/digest
        if target.exists():
            previous=json.loads((target/'sample.json').read_text(encoding='utf-8'))
            if previous['split']!=item['split'] or previous['route_id']!=item['route_id']:
                raise ValueError('같은 이미지·정답을 다른 주행/분할에 다시 넣을 수 없습니다.')
        if not target.exists():
            target.mkdir();(target/'image.bin').write_bytes(image.read_bytes());(target/'labels.npz').write_bytes(labels.read_bytes())
            write_json(target/'sample.json',{**item,'id':digest})
        records.append(digest)
    return records


def samples(library):
    result=[]
    for p in Path(library).glob('*/sample.json'):
        row=json.loads(p.read_text(encoding='utf-8'));row['directory']=str(p.parent)
        if sha256(p.parent/'image.bin')!=row['image_sha256'] or sha256(p.parent/'labels.npz')!=row['labels_sha256']:raise ValueError('Road library checksum mismatch')
        result.append(row)
    # Keep the latest correction of each frame. A frame/route never changes splits.
    routes={};images={};latest={}
    for row in result:
        route=row['route_id'];image=row['image_sha256'];split=row['split']
        if routes.setdefault(route,split)!=split or images.setdefault(image,split)!=split:raise ValueError('같은 주행/이미지가 학습과 검증에 섞였습니다.')
        if image not in latest or row['changed_utc_s']>latest[image]['changed_utc_s']:latest[image]=row
    return list(latest.values())


def tensor_sample(row, shape=(416,640)):
    import cv2
    import numpy as np
    import torch
    from .road import prepare
    directory=Path(row['directory']);image=cv2.imdecode(np.frombuffer((directory/'image.bin').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    with np.load(directory/'labels.npz',allow_pickle=False) as z:labels=z['labels']
    if image is None or labels.shape!=(2,*image.shape[:2]):raise ValueError('Label/image geometry mismatch')
    pixels,t=prepare(image,'yolop',shape)
    target=np.full((2,*shape),255,np.uint8)
    for c in range(2):target[c,t.top:t.top+t.resized_height,t.left:t.left+t.resized_width]=cv2.resize(labels[c],(t.resized_width,t.resized_height),interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(pixels),torch.from_numpy(target[None])


def masked_loss(outputs, labels):
    import torch
    import torch.nn.functional as F
    terms=[]
    for c,pred in enumerate(outputs):
        valid=labels[:,c]!=255
        if not valid.any():continue
        truth=labels[:,c].clamp(0,1).long()
        target=F.one_hot(truth,2).permute(0,3,1,2).float()
        loss=F.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),target,reduction='none').mean(1)
        # Balance classes only among explicitly reviewed pixels.
        for cls in (0,1):
            mask=valid & (truth==cls)
            if mask.any():terms.append(loss[mask].mean())
    if not terms:raise ValueError('No reviewed pixels')
    return torch.stack(terms).mean()


def evaluate(model, rows):
    import numpy as np
    import torch
    confusion=np.zeros((2,2,2),dtype=np.int64)
    with torch.inference_mode():
        for row in rows:
            x,y=tensor_sample(row);outputs=model(x)
            for c,pred in enumerate(outputs):
                truth=y[0,c].numpy();guess=pred[0].argmax(0).numpy();valid=truth!=255
                for a in (0,1):
                    for b in (0,1):confusion[c,a,b]+=int(((truth==a)&(guess==b)&valid).sum())
    scores=[]
    for matrix in confusion:
        # Positive and negative examples are mandatory for a usable gate.
        if min(matrix.sum(1))<1024:raise ValueError('검증자료에 도로/차선의 정답·배경 픽셀이 각각 1024개 이상 필요합니다.')
        scores.append(float(matrix[1,1]/max(1,matrix[1,1]+matrix[1,0]+matrix[0,1])))
    return {'road_iou':scores[0],'lane_iou':scores[1],'confusion':confusion.tolist()}


def train(library, base_weights, output, epochs=3):
    from .runtime import configure_runtime
    configure_runtime()
    import torch
    from .vendor.yolop.model import SegmentationYOLOP
    library,output=Path(library),Path(output)
    if not 1<=epochs<=20:raise ValueError('epochs must be 1..20')
    rows=samples(library);state_path=library/'accepted.json'
    state=json.loads(state_path.read_text()) if state_path.is_file() else {}
    known=set(state.get('trained_ids',[]));training=[r for r in rows if r['split']=='train' and r['id'] not in known]
    validation=[r for r in rows if r['split']=='val']
    if len(training)<2 or len(validation)<2:raise ValueError('도로·차선: 새 학습 2장과 다른 주행의 검증 2장 이상을 먼저 수정/확인하세요.')
    model=SegmentationYOLOP();weights=Path(state.get('weights',base_weights))
    if state and sha256(weights)!=state['sha256']:raise ValueError('Accepted model checksum mismatch')
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    torch.set_num_threads(2);torch.manual_seed(7);model.eval()
    for name,param in model.named_parameters():param.requires_grad_(int(name.split('.')[1])>=25)
    output.mkdir(parents=True,exist_ok=False)
    baseline=evaluate(model,validation)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-5)
    history=[]
    for epoch in range(epochs):
        losses=[]
        for row in training:
            if (output/'cancel.request').exists():raise RuntimeError('사용자가 학습을 중단했습니다. 기존 모델을 유지합니다.')
            x,y=tensor_sample(row);optimizer.zero_grad();loss=masked_loss(model(x),y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
        history.append({'epoch':epoch+1,'loss':sum(losses)/len(losses)})
        write_json(output/'status.json',{'state':'training','history':history})
    metrics=evaluate(model,validation)
    accepted=all(metrics[k]>=baseline[k] for k in ('road_iou','lane_iou'))
    candidate=output/'candidate.pt';torch.save({'state_dict':model.state_dict()},candidate)
    result={'baseline':baseline,'candidate':metrics,'accepted_for_offline':accepted,'control_enabled':False,
            'vehicle_adoption_allowed':False,'weights':str(candidate),'sha256':sha256(candidate),'parent_sha256':sha256(weights),
            'new_training_ids':[r['id'] for r in training],'validation_ids':[r['id'] for r in validation],
            'history':history,'note':'New corrections only; segmentation heads trained, backbone/BatchNorm frozen. Not a driving-policy model.'}
    if accepted:
        write_json(state_path,{'weights':str(candidate),'sha256':result['sha256'],
                   'trained_ids':sorted(known|{r['id'] for r in training}),'validation_ids':result['validation_ids']})
    write_json(output/'result.json',result);write_json(output/'status.json',{'state':'complete','accepted':accepted})
    return result
