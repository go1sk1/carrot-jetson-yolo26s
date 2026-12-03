"""CPU training/export of the single-frame parallel-decision research model."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .neural_train import _torch, metric, combine
from .neural_data import load_dataset, write_json
from .neural_features import TIMES
from .shadow_model import SCHEMA, BASIS, INTEGRAL, ACCEL_SCALE, LAYERS, ShadowModel


def train(dataset, output, epochs=12):
    torch = _torch()
    manifest, segments = load_dataset(dataset)
    training, validation = combine(segments['train']), combine(segments['val'])
    for data in (training, validation):
        for key in ('objects', 'masks', 'context'):
            data[key] = np.array(data[key][:, -1], copy=True)
        base = data['base_plan']
        heading = np.arctan2(np.gradient(base[:, :, 1], TIMES, axis=1),
                             np.gradient(base[:, :, 0], TIMES, axis=1))
        data['heading'] = heading.astype(np.float32)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, (out, inp) in LAYERS.items():
                setattr(self, name, torch.nn.Linear(inp, out))
            torch.nn.init.zeros_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)
            self.register_buffer('basis', torch.tensor(BASIS))
            self.register_buffer('integral', torch.tensor(INTEGRAL))
            self.register_buffer('scales', torch.tensor(ACCEL_SCALE))

        def forward(self, objects, masks, context, base, heading):
            f = torch.cat([self.objects(objects).relu().mean(1), self.road(masks.flatten(1)).relu(),
                           self.context(context).relu()], dim=-1)
            c = self.head(self.fusion(f).relu()).tanh()
            a = c*self.scales
            dv = (a[:, :4] @ self.basis.T) @ self.integral.T
            speed = (base[:, :, 2]+dv).clamp_min(0)
            dx = (speed-base[:, :, 2]) @ self.integral.T
            dy = ((a[:, 4:] @ self.basis.T) @ self.integral.T) @ self.integral.T
            x = base[:, :, 0] + dx*heading.cos() - dy*heading.sin()
            y = base[:, :, 1] + dx*heading.sin() + dy*heading.cos()
            return torch.stack([x, y, speed], -1), c

    keys = ('objects', 'masks', 'context', 'base_plan', 'heading')
    def inputs(data, index, ablation=None):
        result = [torch.from_numpy(np.array(data[k][index], copy=True)) for k in keys]
        if ablation == 'objects':result[0].zero_()
        if ablation == 'road':result[1].zero_()
        return result
    model = Network()
    def predict(ablation=None):
        result = []
        with torch.no_grad():
            for i in range(0, len(validation['targets']), 64):
                result.append(model(*inputs(validation, slice(i,i+64), ablation))[0].numpy())
        return np.concatenate(result)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.001)
    best, score, history = None, float('inf'), []
    begin = time.monotonic()
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(training['targets'])).numpy()
        for start in range(0,len(indices),64):
            idx = indices[start:start+64]
            pred, c = model(*inputs(training,idx))
            target = torch.from_numpy(training['targets'][idx])
            scale = torch.tensor([10.,3.,5.])
            loss = torch.nn.functional.smooth_l1_loss(pred/scale, target/scale) + .0001*c.square().mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite_training_loss')
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval(); metrics = metric(predict(), validation['targets'])
        history.append({'epoch':epoch+1,**metrics})
        if metrics['normalized_mse'] < score:
            best, score = copy.deepcopy(model.state_dict()), metrics['normalized_mse']
    model.load_state_dict(best); model.eval()
    prediction = predict()
    baseline, candidate = metric(validation['base_plan'], validation['targets']), metric(prediction, validation['targets'])
    passed = all(candidate[k] <= baseline[k] for k in ('path_xy_rmse_m','lateral_mae_m','speed_mae_mps')) and candidate['normalized_mse'] < baseline['normalized_mse']*.98
    metadata = {'schema':SCHEMA, 'vehicle_control_enabled':False, 'accuracy_approved':False,
                'validation_passed':bool(passed), 'history_frames':1,
                'training_provenance':manifest['provenance'], 'target_origin':manifest['target_origin'],
                'scope':'Recorded-motion imitation. Parallel one-step comparison only; no actuation or closed-loop validation.'}
    weights = {k:v.detach().numpy() for k,v in best.items() if k.endswith(('.weight','.bias'))}
    path = output/'shadow-model.npz'
    np.savez_compressed(path, schema=SCHEMA, metadata=json.dumps(metadata), **weights)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    runtime = ShadowModel(path,digest)
    indices = np.linspace(0,len(prediction)-1,40).astype(int)
    parity = max(float(np.max(np.abs(runtime.predict({k:validation[k][i] for k in keys[:-1]})[0]-prediction[i]))) for i in indices)
    if parity > .0001:raise ValueError('torch_numpy_parity_failed')
    np.savez_compressed(output/'validation-predictions.npz', plan=prediction, base=validation['base_plan'], targets=validation['targets'])
    np.savez_compressed(output/'runtime-reference.npz', **{k:validation[k][indices] for k in keys[:-1]}, plan=prediction[indices])
    result = {**metadata, 'sha256':digest, 'baseline':baseline, 'candidate':candidate,
              'without_objects':metric(predict('objects'),validation['targets']),
              'without_road':metric(predict('road'),validation['targets']),
              'train_samples':len(training['targets']), 'validation_samples':len(validation['targets']),
              'train_routes':manifest['train_routes'], 'validation_routes':manifest['validation_routes'],
              'dataset_manifest_sha256':hashlib.sha256((Path(dataset)/'manifest.json').read_bytes()).hexdigest(),
              'torch_numpy_max_abs_error':parity, 'history':history,
              'elapsed_s':time.monotonic()-begin,'parameters':sum(p.numel() for p in model.parameters()),
              'independent_final_test':False, 'vehicle_adoption_allowed':False}
    write_json(output/'result.json',result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args(); print(json.dumps(train(a.dataset,a.output),indent=2))
