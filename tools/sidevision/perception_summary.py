"""Compact original-output features for reproducible research recording, no inference."""
import numpy as np
SCHEMA='sidevision-frozen-perception-164-v1'
CLASSES=(0,1,2,3,5,7)

def summarize(boxes,road,lane):
    boxes=np.asarray(boxes,dtype=np.float32)
    if boxes.ndim!=3 or boxes.shape[0]!=1 or boxes.shape[2]!=6 or not np.isfinite(boxes).all():
        raise ValueError('Invalid original object output')
    xy=boxes[:,:,:4]/np.float32(640.)
    shape=np.concatenate(((xy[:,:,:2]+xy[:,:,2:])/2,xy[:,:,2:]-xy[:,:,:2]),2)
    confidence=boxes[:,:,4];parts=[]
    for category in CLASSES:
        valid=((boxes[:,:,5]==category)&(confidence>=.25)).astype(np.float32)
        weight=confidence*valid;count=valid.sum(1,keepdims=True)
        means=(shape*weight[:,:,None]).sum(1)/np.maximum(weight.sum(1,keepdims=True),.0001)
        parts.extend((count/10.,means,weight.sum(1,keepdims=True)/np.maximum(count,1.)))
    for value in (road,lane):
        value=np.asarray(value,dtype=np.float32)
        if value.shape!=(1,2,416,640) or not np.isfinite(value).all():raise ValueError('Invalid original segmentation output')
        contrast=value[:,1]-value[:,0]
        parts.append(contrast.reshape(1,8,52,8,80).mean((2,4)).reshape(1,64))
    result=np.concatenate(parts,1)[0]
    if result.shape!=(164,) or not np.isfinite(result).all():raise ValueError('Invalid feature summary')
    return dict(schema=SCHEMA,available=True,values=result.tolist(),
                source='original_model_outputs_before_decode_or_profile_filter',vehicle_control_enabled=False)
