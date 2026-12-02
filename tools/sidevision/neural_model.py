"""Trainable late-fusion network; comma, YOLO26s and YOLOP trunks stay frozen."""
import torch
from torch import nn
from .neural_features import CONTEXT_SIZE, HISTORY, OBJECT_FEATURES, RESIDUAL_SCALE, TIMES


class FusionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.objects = nn.Sequential(nn.Linear(OBJECT_FEATURES, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU())
        self.road = nn.Sequential(nn.Conv2d(2, 8, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(12*6*10, 32), nn.ReLU())
        self.context = nn.Sequential(nn.Linear(CONTEXT_SIZE, 48), nn.ReLU())
        self.temporal = nn.Sequential(nn.Linear(HISTORY*(24+32+48), 96), nn.ReLU(), nn.Linear(96, 99))
        # Start from exactly the comma plan, not random steering/speed changes.
        nn.init.zeros_(self.temporal[-1].weight)
        nn.init.zeros_(self.temporal[-1].bias)
        self.register_buffer('scales', torch.tensor(RESIDUAL_SCALE))
        self.register_buffer('ramp', torch.tensor(TIMES / (TIMES + .5)).view(1, 33, 1))

    def forward(self, objects, masks, context, base_plan):
        b = objects.shape[0]
        valid = (objects[..., 4:5] > 0).to(objects.dtype)
        obj = (self.objects(objects) * valid).sum(dim=2) / valid.sum(dim=2).clamp(min=1)
        road = self.road(masks.reshape(b*HISTORY, 2, 24, 40)).reshape(b, HISTORY, 32)
        ctx = self.context(context)
        hidden = torch.cat([obj, road, ctx], dim=-1).reshape(b, -1)
        delta = torch.tanh(self.temporal(hidden).reshape(b, 33, 3)) * self.scales * self.ramp
        # base_plan is part of the exported contract, with a meaningful output.
        return base_plan + delta, delta
