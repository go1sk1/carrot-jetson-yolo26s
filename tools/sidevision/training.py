"""Fine tuning, validation and local next-analysis model selection; no vehicle deployment."""
import json
import shutil
import time
from pathlib import Path

from .core import sha256
from .dataset import CLASSES, validate_annotations, yolo_labels


class TrainingCancelled(Exception):
    pass


def training_class_map(names):
    """Preserve the pretrained head and align editor labels to its actual names."""
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if set(names) != set(range(len(names))) or len(set(names.values())) != len(names):
        raise ValueError('모델의 물체 종류 매핑이 잘못되었습니다.')
    reverse = {name: index for index, name in names.items()}
    if not {name for key,name in CLASSES.items() if key != 80} <= set(reverse):
        raise ValueError('모델이 편집기의 6종 물체를 모두 지원하지 않습니다.')
    return names, {i: reverse[name] for i, name in enumerate(CLASSES.values()) if name in reverse}


def ensure_etc_class(model):
    """Append a suppressed etc row without reinitializing pretrained class rows."""
    names, _ = training_class_map(model.names)
    if 'etc' in names.values(): return False
    import torch
    head = model.model.model[-1]
    count = len(names)
    branches = [head.cv3]
    if getattr(head, 'end2end', False): branches.append(head.one2one_cv3)
    for group in branches:
        for branch in group:
            old = branch[-1]
            if not isinstance(old, torch.nn.Conv2d) or old.out_channels != count or old.groups != 1 or old.bias is None:
                raise ValueError('etc 확장을 지원하지 않는 분류 헤드입니다.')
    for group in branches:
        for branch in group:
            old = branch[-1]
            new = torch.nn.Conv2d(old.in_channels, count+1, old.kernel_size, old.stride,
                                 old.padding, old.dilation, bias=True, device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight[:count].copy_(old.weight); new.bias[:count].copy_(old.bias)
                new.weight[count].zero_(); new.bias[count].fill_(-12.)
            new.train(old.training)
            branch[-1] = new
    head.nc = count+1; head.no = head.nc + head.reg_max*4
    model.model.yaml = {**model.model.yaml, 'nc':count+1}
    model.model.names = {**names, count:'etc'}
    return True


def dataset_has_etc(dataset):
    return any(any(line.split()[0] == '6' for line in label.read_text(encoding='utf-8').splitlines() if line.strip())
               for _,label in dataset['pairs'])


def remap_labels(text, mapping):
    lines = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 5 or int(fields[0]) not in mapping:
            raise ValueError('학습 라벨의 물체 종류가 잘못되었습니다.')
        lines.append(str(mapping[int(fields[0])])+' '+' '.join(fields[1:]))
    return '\n'.join(lines)+ ('\n' if lines else '')


def inspect_dataset(directory, expected_split, allow_empty_labels=False):
    directory = Path(directory).resolve(strict=True)
    status = json.loads((directory / 'export-status.json').read_text(encoding='utf-8'))
    if status.get('state') != 'complete' or status.get('split') != expected_split:
        raise ValueError(f'{expected_split} 용도로 생성 완료된 학습 자료 폴더를 선택하세요.')
    doc = json.loads((directory / 'annotations.json').read_text(encoding='utf-8'))
    frames = validate_annotations(doc)
    if not allow_empty_labels and not any(frame['boxes'] for frame in frames):
        raise ValueError('물체 정답이 하나도 없는 자료만으로는 학습/검증할 수 없습니다. 정상 물체 장면도 포함하세요.')
    mapping = json.loads((directory / 'classes.json').read_text(encoding='utf-8'))
    allowed = [{'names': list(CLASSES.values())[:n], 'original_coco_ids': list(CLASSES)[:n]} for n in (6,7)]
    if mapping not in allowed or any(b['class_id'] not in mapping['original_coco_ids'] for f in frames for b in f['boxes']):
        raise ValueError('학습 자료의 종류 매핑이 다릅니다.')
    if status.get('frames') != len(frames):
        raise ValueError('학습 자료의 프레임 수가 일치하지 않습니다.')
    pairs = []
    for frame in frames:
        name = f"{doc['source_identity'][:16]}_{frame['index']:08d}"
        image, label = directory/'images'/expected_split/(name+'.png'), directory/'labels'/expected_split/(name+'.txt')
        if not image.is_file() or not label.is_file() or label.read_text(encoding='utf-8') != yolo_labels(frame):
            raise ValueError(f'원본 정답 JSON과 이미지/라벨 파일이 일치하지 않습니다: {name}')
        pairs.append((image, label))
    return {'directory': directory, 'document': doc, 'pairs': pairs,
            'source_hashes': {item['sha256'] for item in doc['inputs']},
            'route_ids': {doc['route_id']} if doc.get('route_id') else set()}


def check_separation(train, val):
    if train.get('route_ids',set()) & val.get('route_ids',set()):
        raise ValueError('학습과 검증에 같은 주행의 다른 구간이 들어 있습니다.')
    if train['source_hashes'] & val['source_hashes']:
        raise ValueError('학습과 검증에 같은 원본이 들어 있습니다. 별도 주행 자료를 선택하세요.')
    training_images = {sha256(image) for image, _ in train['pairs']}
    if any(sha256(image) in training_images for image, _ in val['pairs']):
        raise ValueError('학습과 검증에 동일 이미지가 들어 있습니다.')


def validate_settings(config):
    for key in ('epochs', 'imgsz', 'batch'):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'{key}는 양의 정수여야 합니다.')
    if config['imgsz'] < 64 or config['imgsz'] % 32:
        raise ValueError('학습 해상도는 64 이상, 32의 배수여야 합니다.')
    if str(config.get('device')) not in ('cpu', '0'):
        raise ValueError('실행 장치는 cpu 또는 0을 지정하세요.')
    if config.get('separate_drive_confirmed') is not True:
        raise ValueError('검증 자료가 별도 주행이며 정답을 확인했는지 설정에서 체크하세요.')


def train_model(config):
    from .correction_store import program_data_lease
    with program_data_lease():
        return _train_model(config)


def _train_model(config):
    validate_settings(config)
    cumulative = config.get('cumulative', True)
    train = inspect_dataset(config['train_dataset'], 'train', allow_empty_labels=cumulative) if config.get('train_dataset') else None
    if train is None and not cumulative:
        raise ValueError('누적학습을 끄면 학습 자료를 지정해야 합니다.')
    val = inspect_dataset(config['validation_dataset'], 'val')
    if train is not None: check_separation(train, val)
    base_model = Path(config['model']).resolve(strict=True)
    output = Path(config['output']).resolve()
    if output.exists():
        raise FileExistsError('기존 학습 결과는 덮어쓰지 않습니다. 새 출력 폴더를 지정하세요.')
    output.mkdir(parents=True)
    state_path = output/'training-status.json'
    def state(name, **extra):
        payload = {'state': name, 'updated': time.time(), **extra}
        temporary = output/'training-status.json.pending'
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(state_path)
    def cancelled():
        if (output/'cancel.request').exists():
            raise TrainingCancelled('사용자 요청으로 학습을 중단했습니다.')
    state('preparing')
    lease=None
    try:
        from .profile import load_profile, resolve_model, activate
        profile_path = config.get('profile_path')
        active = load_profile(profile_path)['active_model']
        expected_active_sha = active['sha256'] if active else None
        comparison_model = resolve_model('auto', profile_path)[0] if active else None
        corpus_summary = None
        previous=None
        from .correction_store import Store, corpus_path, data_root
        corpus_root = corpus_path(config)
        if cumulative:
            from .corpus import Corpus, TrainingLease
            lease=TrainingLease(corpus_root)
            state('accumulating')
            cancelled()
            library=Corpus(corpus_root)
            correction_root = Path(config.get('correction_store', data_root()/'corrections'))
            corrections = Store(correction_root) if (correction_root/'catalog.sqlite3').is_file() else None
            try:
                if train is not None:
                    if corrections: corrections.check_training_input(train)
                    corpus_summary=library.merge(train,val)
                correction_sync = corrections.replay_into(library,val) if corrections else None
                corpus_summary={**(corpus_summary or {}), **library.stats(), **({'correction_sync':correction_sync} if correction_sync else {})}
                previous=library.latest_model()
                train=library.snapshot(pending_only=True)
            finally:
                if corrections: corrections.close()
                library.close()
            if not train['pairs']:
                result={'state':'unchanged','model':previous['model'] if previous else None,'corpus':corpus_summary,
                        'note':'새로 추가되거나 정답이 바뀐 프레임이 없어 학습을 건너뛰었습니다.'}
                if previous and not active and config.get('auto_apply', True):
                    result['activation'] = activate(previous, profile_path, expected_active_sha)
                    result['note'] += ' ' + result['activation']['note']
                (output/'training-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
                state('unchanged',model=result['model'],corpus=corpus_summary,note=result['note'])
                return result
            if previous:base_model=Path(previous['model'])
            check_separation(train,val)
        from .runtime import configure_runtime
        configure_runtime()
        from ultralytics import YOLO
        model = YOLO(str(base_model))
        needs_etc = dataset_has_etc(train) or dataset_has_etc(val) or 'etc' in model.names.values()
        if needs_etc: ensure_etc_class(model)
        names, label_mapping = training_class_map(model.names)
        comparison_model = comparison_model or str(base_model)
        comparison = YOLO(comparison_model)
        if needs_etc: ensure_etc_class(comparison)
        comparison_names, _ = training_class_map(comparison.names)
        del comparison
        if comparison_names != names:
            raise ValueError('비교 모델과 시작 모델의 종류 매핑이 다릅니다. 같은 계열로 비교하세요.')
        manifest = {'config': config, 'starting_model':str(base_model), 'base_model_sha256': sha256(base_model),
                    'model_names': names, 'editor_to_model_ids': label_mapping, 'data': {}, 'corpus':corpus_summary}
        for split, dataset in [('train', train), ('val', val)]:
            cancelled()
            image_dir, label_dir = output/'data/images'/split, output/'data/labels'/split
            image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
            entries = []
            for position,(image, label) in enumerate(dataset['pairs']):
                cancelled()
                stem=dataset['names'][position] if 'names' in dataset else image.stem
                destination_image=image_dir/(stem+'.png');destination_label=label_dir/(stem+'.txt')
                shutil.copyfile(image, destination_image)
                destination_label.write_text(remap_labels(label.read_text(encoding='utf-8'), label_mapping), encoding='utf-8')
                entries.append({'image':destination_image.name,'image_sha256':sha256(destination_image),
                                'label_sha256':sha256(destination_label)})
            manifest['data'][split] = {'source_hashes': sorted(dataset['source_hashes']), 'files': entries,
                'annotation_origins': sorted({f.get('annotation_origin','legacy_reviewed') for f in dataset['document']['frames']})}
        (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        import yaml
        data_file = output/'dataset.yaml'
        data_file.write_text(yaml.safe_dump({'path':str(output/'data'), 'train':'images/train','val':'images/val',
            'names':names}, allow_unicode=True), encoding='utf-8')
        previous_metrics=None
        if base_model:
            comparison_model = comparison_model or str(base_model)
            state('baseline_validation',model=comparison_model)
            baseline=YOLO(comparison_model)
            if needs_etc: ensure_etc_class(baseline)
            baseline.add_callback('on_val_batch_start',lambda _:cancelled())
            measured=baseline.val(data=str(data_file),split='val',imgsz=config['imgsz'],batch=config['batch'],
                device=str(config['device']),workers=0,plots=False,project=str(output),name='previous-validation',rect=False,half=False)
            previous_metrics={str(k):float(v) for k,v in measured.results_dict.items()}
            del baseline
        def batch_callback(trainer):
            cancelled()
        def epoch_callback(trainer):
            cancelled()
            state('training', epoch=trainer.epoch+1, epochs=config['epochs'])
        model.add_callback('on_train_batch_start', batch_callback)
        model.add_callback('on_val_batch_start', batch_callback)
        model.add_callback('on_fit_epoch_end', epoch_callback)
        state('training', epoch=0, epochs=config['epochs'])
        model.train(data=str(data_file), epochs=config['epochs'], imgsz=config['imgsz'], batch=config['batch'],
                    device=str(config['device']), workers=0, amp=False, cache=False,
                    project=str(output), name='fit', exist_ok=False, optimizer='AdamW',
                    seed=0, deterministic=True, patience=5, plots=False, save=True,
                    lr0=0.0001, lrf=0.1,
                    close_mosaic=0, mosaic=0.0, mixup=0.0, resume=False)
        cancelled()
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError('학습이 끝났지만 best.pt가 없습니다.')
        state('validating', model=str(best))
        candidate = YOLO(str(best))
        candidate.add_callback('on_val_batch_start', batch_callback)
        metrics = candidate.val(data=str(data_file), split='val', imgsz=config['imgsz'], batch=config['batch'],
            device=str(config['device']), workers=0, plots=False, project=str(output), name='validation',
            rect=False, half=False)
        cancelled()
        result = {'model':str(best),'sha256':sha256(best), 'base_model':str(base_model),
                  'corpus':corpus_summary, 'training_frames':len(train['pairs']),
                  'training_mode':'incremental_new_or_changed' if cumulative else 'current_export_from_base',
                  'previous_metrics':previous_metrics,
                  'comparison_model':comparison_model,
                  'metrics':{str(k):float(v) for k,v in metrics.results_dict.items()},
                  'validation_is_independent_final_test':False, 'deployed':False,
                  'note':'검증 세트 성적이며 기존 모델 대비 개선을 보증하지 않습니다. 별도 최종 시험으로 비교하세요.'}
        result['metric_changes']={k:result['metrics'][k]-v for k,v in (previous_metrics or {}).items() if k in result['metrics']}
        result['validation_regressed']=result['metric_changes'].get('metrics/mAP50-95(B)',0)<0
        from .profile import adoption_decision
        result['continuation_accepted'], result['continuation_note'] = adoption_decision(result)
        if cumulative:
            library=Corpus(corpus_root)
            try:library.record_result(output,result,train)
            finally:library.close()
        if config.get('auto_apply', True):
            result['activation'] = activate(result, profile_path, expected_active_sha)
        else:
            result['activation'] = {'applied':False, 'note':'자동 적용이 꺼져 있습니다.'}
        (output/'training-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        state('complete', **result)
        return result
    except TrainingCancelled as exc:
        state('cancelled', error=str(exc)); return {'cancelled':True}
    except BaseException as exc:
        state('failed', error=str(exc)); raise
    finally:
        if lease:lease.close()
