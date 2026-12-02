"""Export official YOLOP / YOLOPv2 segmentation heads for the separate trial."""
import argparse
import json
from pathlib import Path

from .runtime import configure_runtime
configure_runtime()

import cv2
import numpy as np
import torch
from torch import nn
from .core import sha256
from .road import prepare, decode


class SegmentationV2(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        result = self.model(images)
        return result[1], result[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['yolop', 'yolopv2'], required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.evidence.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.model == 'yolop':
        from .vendor.yolop.model import SegmentationYOLOP
        model = SegmentationYOLOP()
        state = torch.load(args.weights, map_location='cpu', weights_only=True)
        model.load_state_dict(state['state_dict'], strict=True)
        model.eval()
    else:
        original = torch.jit.load(str(args.weights), map_location='cpu').float().eval()
        model = torch.jit.script(SegmentationV2(original)).eval()
    cap = cv2.VideoCapture(str(args.video))
    references = {}
    try:
        for index in (200, 600, 1000):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Reference frame unavailable')
            value, transform = prepare(frame, args.model)
            with torch.inference_mode():
                road, lane = model(torch.from_numpy(value))
            road, lane = road.numpy(), lane.numpy()
            masks = decode(road, lane, transform, args.model)
            references[f'input_{index}'] = value
            references[f'road_{index}'] = road
            references[f'lane_{index}'] = lane
            references[f'masks_{index}'] = masks
            print(f'{args.model} reference {index}: road={road.shape}, lane={lane.shape}', flush=True)
        np.savez_compressed(args.evidence/(args.model+'-reference.npz'), **references)
        with torch.inference_mode():
            torch.onnx.export(model, torch.from_numpy(value), str(args.output),
                              input_names=['images'], output_names=['road', 'lane'],
                              opset_version=17, dynamo=False, do_constant_folding=True)
        import onnx
        graph = onnx.load(str(args.output))
        onnx.checker.check_model(graph)
        if [o.name for o in graph.graph.output] != ['road', 'lane']:
            raise ValueError('Unexpected exported outputs')
        meta = {'model': args.model, 'source_weights': str(args.weights),
                'weights_sha256': sha256(args.weights), 'onnx_sha256': sha256(args.output),
                'reference_video': str(args.video), 'video_sha256': sha256(args.video),
                'input_shape': [1, 3, 416, 640], 'aspect_ratio': 'preserved; letterbox padding removed before resizing masks',
                'normalization': 'ImageNet RGB mean/std' if args.model == 'yolop' else 'RGB / 255',
                'outputs': {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in graph.graph.output},
                'torch': torch.__version__, 'onnx': onnx.__version__, 'control_enabled': False}
        args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta), flush=True)
    finally:
        cap.release()


if __name__ == '__main__':
    main()
