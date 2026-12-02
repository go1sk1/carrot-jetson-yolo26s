"""PC annotation drafts from the latest validated YOLOP weights."""
import json
from pathlib import Path
from .core import sha256


class Predictor:
    def __init__(self):
        import torch
        from .vendor.yolop.model import SegmentationYOLOP
        repo=Path(__file__).resolve().parents[2]
        state_path=repo/'sidevision-data/learning-library/road/accepted.json'
        self.path=repo/'sidevision-data/road-models/yolop/End-to-end.pth'
        if state_path.is_file():
            state=json.loads(state_path.read_text());self.path=Path(state['weights'])
            if sha256(self.path)!=state['sha256']:raise ValueError('YOLOP accepted weights hash mismatch')
        self.model=SegmentationYOLOP()
        self.model.load_state_dict(torch.load(self.path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
        self.model.eval();torch.set_num_threads(2)
        self.metadata={'weights':str(self.path),'sha256':sha256(self.path),'human_truth':False}

    def predict(self,image):
        import torch
        from .road import prepare,decode
        x,t=prepare(image,'yolop')
        with torch.inference_mode():road,lane=self.model(torch.from_numpy(x))
        return decode(road.numpy(),lane.numpy(),t,'yolop')
