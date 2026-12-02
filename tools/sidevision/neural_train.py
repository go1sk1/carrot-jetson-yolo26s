"""Offline observational imitation training and ablation; never vehicle adoption."""
import copy
import html
import json
from pathlib import Path
import time
import numpy as np
from .core import sha256
from .neural_data import load_dataset, write_json
from .neural_features import SCHEMA, INPUT_SHAPES, PLAN_SCALE, TIMES


def _torch():
    from .runtime import configure_runtime
    configure_runtime()
    import torch
    torch.set_num_threads(2)
    return torch


def metric(prediction, target):
    error = prediction-target
    return {'path_xy_rmse_m': float(np.sqrt(np.mean(error[..., :2]**2))),
            'lateral_mae_m': float(np.abs(error[..., 1]).mean()),
            'speed_mae_mps': float(np.abs(error[..., 2]).mean()),
            'normalized_mse': float(np.mean((error/PLAN_SCALE)**2))}


def tensor_inputs(torch, data, indices):
    return [torch.from_numpy(np.array(data[k][indices], copy=True, order='C')) for k in INPUT_SHAPES]


def predict(model, data, torch, ablation=None):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(data['targets']), 64):
            args = tensor_inputs(torch, data, slice(start, start+64))
            if ablation == 'objects':
                args[0].zero_()
            if ablation == 'road':
                args[1].zero_()
            outputs.append(model(*args)[0].numpy())
    return np.concatenate(outputs)


def evaluate(model, data, torch):
    prediction = predict(model, data, torch)
    return metric(prediction, data['targets']), prediction


def combine(segments):
    return {k: np.concatenate([s[k] for s in segments]) for k in (*INPUT_SHAPES, 'targets')}


def report(output, result):
    rows = ''
    for label, value in [('기존 콤마 경로·속도', result['baseline']), ('통합 신경망', result['candidate']),
                         ('객체 입력 제거', result['without_objects']), ('도로·차선 입력 제거', result['without_road'])]:
        rows += '<tr><th>'+label+'</th>'+''.join(f'<td>{value[k]:.4f}</td>' for k in
                      ('path_xy_rmse_m', 'lateral_mae_m', 'speed_mae_mps'))+'</tr>'
    result_link = html.escape(Path(output/'result.json').resolve().as_uri(), quote=True)
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Sidevision 통합 신경망</title>
<style>body{max-width:1000px;margin:35px auto;background:#111923;color:#e6edf5;font:16px system-ui;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #455567;text-align:left}a{color:#8ed1ff}.note{padding:15px;background:#253245}</style>
<h1>YOLO26s + YOLOP + 콤마 통합 신경망</h1>
<p class="note">녹화자료 연구 모델입니다. 차량 제어에 적용되지 않습니다. 아래 평가는 rlog의 추정 움직임 재현 오차이며, 독립적인 주행 정답이나 안전성 평가가 아닙니다.</p>
<p>세 입력의 과거 4프레임(10 Hz)을 함께 받아 앞으로 10초의 경로·속도 보정안을 출력합니다. 기존 신경망 세 개의 가중치는 고정하고, 결합 신경망을 학습했습니다.</p>
<table><tr><th>입력 구성</th><th>경로 XY RMSE (m)</th><th>횡방향 MAE (m)</th><th>속도 MAE (m/s)</th></tr>'''+rows+'''</table>
<p>입력 제거 비교는 이미 학습된 모델에 객체 또는 마스크를 0으로 넣은 진단입니다. 해당 입력의 일반적 효용을 입증하는 재학습 비교는 아닙니다.</p>
<p>학습 '''+str(result['train_samples'])+'장 / 별도 주행 검증 '+str(result['validation_samples'])+'''장. 독립 최종 시험은 아직 없습니다.</p>
<p>현재 검증 판정: <strong>'''+('기존 출력 대비 오차 기준 통과 — 차량 적용 승인 아님' if result['validation_passed'] else '기존 출력 대비 오차 기준 미통과 — 연구 후보 보존')+'''</strong></p>
<p>오탐 수정: 시험도구의 정답 수정 → 상자 삭제·종류/크기 수정 → 수정 완료로 누적학습합니다. 객체 모델이 바뀌면 새 인식 결과로 통합 자료를 다시 만들고 검증해야 합니다.</p>
<p><a href="'''+result_link+'">상세 수치·모델 이력</a></p></html>'
    (output/'report.html').write_text(page, encoding='utf-8')


def train(config):
    torch = _torch()
    from .neural_model import FusionNetwork
    epochs = config.get('epochs', 8)
    if type(epochs) is not int or not 1 <= epochs <= 200:
        raise ValueError('epochs는 1~200 정수입니다.')
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError('기존 신경망 실험을 덮어쓰지 않습니다.')
    manifest, segments = load_dataset(config['dataset'])
    training, validation = combine(segments['train']), combine(segments['val'])
    output.mkdir(parents=True)
    torch.manual_seed(7)
    model = FusionNetwork()
    parent = None
    if config.get('parent'):
        parent = Path(config['parent'])
        checkpoint = torch.load(parent, map_location='cpu', weights_only=True)
        if checkpoint['schema'] != SCHEMA or checkpoint['perception_fingerprint'] != manifest['perception_fingerprint']:
            raise ValueError('이전 모델의 인식 버전이 다릅니다. 새 학습과 검증이 필요합니다.')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.001)
    scales = torch.tensor([10., 3., 5.])
    baseline = metric(validation['base_plan'], validation['targets'])
    best, best_score, history = None, float('inf'), []
    begin = time.time()
    for epoch in range(epochs):
        if (output/'cancel.request').exists():
            write_json(output/'status.json', {'state': 'cancelled', 'control_enabled': False})
            return {'cancelled': True}
        model.train()
        indices = torch.randperm(len(training['targets'])).numpy()
        losses = []
        for start in range(0, len(indices), 64):
            batch = indices[start:start+64]
            pred, delta = model(*tensor_inputs(torch, training, batch))
            target = torch.from_numpy(training['targets'][batch])
            fit = torch.nn.functional.smooth_l1_loss(pred/scales, target/scales)
            # Penalize high-frequency residual changes, not the original comma trajectory.
            smooth = ((delta[:, 2:]-2*delta[:, 1:-1]+delta[:, :-2])/scales).square().mean()
            loss = fit + .03*smooth + .003*(delta/scales).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('학습 손실이 유한하지 않습니다.')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        metrics, _ = evaluate(model, validation, torch)
        record = {'epoch': epoch+1, 'loss': float(np.mean(losses)), 'validation': metrics}
        history.append(record)
        if metrics['normalized_mse'] < best_score:
            best, best_score = copy.deepcopy(model.state_dict()), metrics['normalized_mse']
        write_json(output/'status.json', {'state': 'training', **record, 'epochs': epochs})
        print(json.dumps(record), flush=True)
    model.load_state_dict(best)
    model.eval()
    candidate, predictions = evaluate(model, validation, torch)
    without_objects = metric(predict(model, validation, torch, 'objects'), validation['targets'])
    without_road = metric(predict(model, validation, torch, 'road'), validation['targets'])
    passed = (all(candidate[k] <= baseline[k] for k in ('lateral_mae_m', 'speed_mae_mps', 'path_xy_rmse_m'))
              and candidate['normalized_mse'] < baseline['normalized_mse']*.98)
    checkpoint = {'schema': SCHEMA, 'state_dict': best, 'perception_fingerprint': manifest['perception_fingerprint'],
                  'control_enabled': False, 'target_origin': manifest['target_origin']}
    torch.save(checkpoint, output/'candidate.pt')
    np.savez_compressed(output/'validation-predictions.npz', plan=predictions, targets=validation['targets'], base=validation['base_plan'])
    result = {'schema': SCHEMA, 'control_enabled': False, 'vehicle_adoption_allowed': False,
              'model': str((output/'candidate.pt').resolve()), 'sha256': sha256(output/'candidate.pt'),
              'perception_fingerprint': manifest['perception_fingerprint'], 'provenance': manifest['provenance'],
              'parent_sha256': sha256(parent) if parent else None, 'epochs': epochs, 'history': history,
              'train_samples': len(training['targets']), 'validation_samples': len(validation['targets']),
              'parameters': sum(p.numel() for p in model.parameters()), 'baseline': baseline, 'candidate': candidate,
              'without_objects': without_objects, 'without_road': without_road, 'validation_passed': bool(passed),
              'train_routes': manifest['train_routes'], 'validation_routes': manifest['validation_routes'],
              'dataset_manifest_sha256': sha256(Path(config['dataset'])/'manifest.json'),
              'target_origin': manifest['target_origin'], 'independent_final_test': False,
              'elapsed_s': time.time()-begin, 'pc_time_is_not_jetson_benchmark': True,
              'note': 'Observational imitation, not a driving benefit or safety claim. No direct modelV2/CAN writer.'}
    write_json(output/'result.json', result)
    report(output, result)
    write_json(output/'status.json', {'state': 'complete', 'validation_passed': bool(passed), 'control_enabled': False})
    return result


def export(config):
    torch = _torch()
    from .neural_model import FusionNetwork
    model_path, output = Path(config['model']), Path(config['output'])
    if output.exists():
        raise FileExistsError('새 엔진 변환 폴더를 지정하세요.')
    manifest, segments = load_dataset(config['dataset'])
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    if checkpoint['schema'] != SCHEMA or checkpoint['perception_fingerprint'] != manifest['perception_fingerprint']:
        raise ValueError('Model/input perception versions differ')
    model = FusionNetwork().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    validation = combine(segments['val'])
    sample_indices = np.linspace(0, len(validation['targets'])-1, 32).astype(int)
    samples = {k: validation[k][sample_indices].copy() for k in INPUT_SHAPES}
    with torch.no_grad():
        plans, deltas = model(*[torch.from_numpy(samples[k]) for k in INPUT_SHAPES])
    output.mkdir(parents=True)
    torch.onnx.export(model, tuple(torch.from_numpy(samples[k][:1]) for k in INPUT_SHAPES), output/'fusion.onnx',
                      input_names=list(INPUT_SHAPES), output_names=['plan', 'delta'], opset_version=17,
                      dynamo=False, do_constant_folding=True)
    import onnx
    onnx.checker.check_model(onnx.load(str(output/'fusion.onnx')))
    np.savez_compressed(output/'reference.npz', **samples, plan=plans.numpy(), delta=deltas.numpy())
    write_json(output/'manifest.json', {'schema': SCHEMA, 'control_enabled': False, 'model_sha256': sha256(model_path),
        'onnx_sha256': sha256(output/'fusion.onnx'), 'reference_sha256': sha256(output/'reference.npz'),
        'perception_fingerprint': manifest['perception_fingerprint'], 'provenance': manifest['provenance'],
        'input_shapes': INPUT_SHAPES, 'time_s': TIMES.tolist(), 'target_origin': manifest['target_origin']})
    return str(output)
