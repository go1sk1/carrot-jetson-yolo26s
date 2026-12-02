"""YOLOP segmentation-only forward, adapted from the official MIT model.
Upstream: hustvl/YOLOP @ 8d8f68df318c71f01d6f813c024df646c7d1978f.
Retains all state-dict keys; omits detector execution and training initialization.
Copyright (c) 2021 Hust Visual Learning Team. See LICENSE.
"""
import torch
from torch import nn
from torch.nn import Upsample
from .common import Focus, Conv, BottleneckCSP, SPP, Concat, Detect

YOLOP = [
[24, 33, 42],   #Det_out_idx, Da_Segout_idx, LL_Segout_idx
[ -1, Focus, [3, 32, 3]],   #0
[ -1, Conv, [32, 64, 3, 2]],    #1
[ -1, BottleneckCSP, [64, 64, 1]],  #2
[ -1, Conv, [64, 128, 3, 2]],   #3
[ -1, BottleneckCSP, [128, 128, 3]],    #4
[ -1, Conv, [128, 256, 3, 2]],  #5
[ -1, BottleneckCSP, [256, 256, 3]],    #6
[ -1, Conv, [256, 512, 3, 2]],  #7
[ -1, SPP, [512, 512, [5, 9, 13]]],     #8
[ -1, BottleneckCSP, [512, 512, 1, False]],     #9
[ -1, Conv,[512, 256, 1, 1]],   #10
[ -1, Upsample, [None, 2, 'nearest']],  #11
[ [-1, 6], Concat, [1]],    #12
[ -1, BottleneckCSP, [512, 256, 1, False]], #13
[ -1, Conv, [256, 128, 1, 1]],  #14
[ -1, Upsample, [None, 2, 'nearest']],  #15
[ [-1,4], Concat, [1]],     #16         #Encoder

[ -1, BottleneckCSP, [256, 128, 1, False]],     #17
[ -1, Conv, [128, 128, 3, 2]],      #18
[ [-1, 14], Concat, [1]],       #19
[ -1, BottleneckCSP, [256, 256, 1, False]],     #20
[ -1, Conv, [256, 256, 3, 2]],      #21
[ [-1, 10], Concat, [1]],   #22
[ -1, BottleneckCSP, [512, 512, 1, False]],     #23
[ [17, 20, 23], Detect,  [1, [[3,9,5,11,4,20], [7,18,6,39,12,31], [19,50,38,81,68,157]], [128, 256, 512]]], #Detection head 24

[ 16, Conv, [256, 128, 3, 1]],   #25
[ -1, Upsample, [None, 2, 'nearest']],  #26
[ -1, BottleneckCSP, [128, 64, 1, False]],  #27
[ -1, Conv, [64, 32, 3, 1]],    #28
[ -1, Upsample, [None, 2, 'nearest']],  #29
[ -1, Conv, [32, 16, 3, 1]],    #30
[ -1, BottleneckCSP, [16, 8, 1, False]],    #31
[ -1, Upsample, [None, 2, 'nearest']],  #32
[ -1, Conv, [8, 2, 3, 1]], #33 Driving area segmentation head

[ 16, Conv, [256, 128, 3, 1]],   #34
[ -1, Upsample, [None, 2, 'nearest']],  #35
[ -1, BottleneckCSP, [128, 64, 1, False]],  #36
[ -1, Conv, [64, 32, 3, 1]],    #37
[ -1, Upsample, [None, 2, 'nearest']],  #38
[ -1, Conv, [32, 16, 3, 1]],    #39
[ -1, BottleneckCSP, [16, 8, 1, False]],    #40
[ -1, Upsample, [None, 2, 'nearest']],  #41
[ -1, Conv, [8, 2, 3, 1]] #42 Lane line segmentation head
]



class SegmentationYOLOP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList()
        self.from_indices = []
        for origin, block, args in YOLOP[1:]:
            self.model.append(block(*args))
            self.from_indices.append(origin)
        # These non-state-dict settings are part of official initialize_weights.
        # Omitting the BatchNorm epsilon changes inference despite strict loading.
        for layer in self.modules():
            if type(layer) is nn.BatchNorm2d:
                layer.eps = 1e-3
                layer.momentum = .03
            elif type(layer) in (nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6):
                layer.inplace = True

    def forward(self, x):
        cache = []
        out = []
        for index, block in enumerate(self.model):
            # Both segmentation heads branch from layer 16.
            if 17 <= index <= 24:
                cache.append(None)
                continue
            origin = self.from_indices[index]
            if origin != -1:
                x = cache[origin] if isinstance(origin, int) else [
                    x if j == -1 else cache[j] for j in origin]
            x = block(x)
            cache.append(x)
            if index in (33, 42):
                out.append(x.sigmoid())
        return out[0], out[1]
