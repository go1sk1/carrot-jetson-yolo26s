"""Portable local correction packages. No automatic sending or model execution."""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile
from .core import sha256
from .dataset import export_dataset

SCHEMA = 'sidevision-feedback-v2'
MAX_BYTES = 2*1024**3


def manual_document(document):
    from .correction_store import approval
    result = copy.deepcopy(document)
    result['frames'] = [f for f in result['frames'] if approval(f)]
    selected = {f['index'] for f in result['frames']}
    result['excluded_frame_indices'] = sorted(set(result.get('excluded_frame_indices', [])) - selected)
    result['include_untouched'] = False
    if not result['frames']:
        raise ValueError('확인된 사용자 수정 또는 검토 완료한 AI 수정이 없습니다.')
    return result


def export_feedback(document, source, output, perception=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('새 수정자료 폴더를 지정하세요.')
    doc = manual_document(document)
    output.mkdir(parents=True)
    annotation = output/'corrections.json'
    annotation.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    dataset = export_dataset(annotation, source, output/'dataset', 'train')
    return package_dataset(dataset, output/'feedback.zip', perception)


def package_dataset(dataset, destination, perception=None):
    from .training import inspect_dataset
    dataset, destination = Path(dataset), Path(destination)
    checked = inspect_dataset(dataset, 'train', allow_empty_labels=True)
    from .correction_store import approval
    if any(not approval(f) for f in checked['document']['frames']):
        raise ValueError('수정 묶음에는 확인된 정답만 포함할 수 있습니다.')
    files = sorted(p for p in dataset.rglob('*') if p.is_file())
    manifest = {'schema': SCHEMA, 'split': 'train', 'frames': len(checked['document']['frames']),
                'perception': perception, 'control_enabled': False,
                'note': 'Private correction package; preserves human/assistant provenance; no public upload.',
                'files': {p.relative_to(dataset).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in files}}
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('feedback-manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        for path in files:
            archive.write(path, 'dataset/'+path.relative_to(dataset).as_posix())
    return destination


def import_feedback(archive_path, output):
    """Validate every member before writing; never extractall or trust archive paths."""
    from .training import inspect_dataset
    output = Path(output)
    if output.exists():
        raise FileExistsError('기존 수정자료를 덮어쓰지 않습니다.')
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) > 20000 or len(names) != len(set(names)) or sum(m.file_size for m in members) > MAX_BYTES:
            raise ValueError('수정자료 묶음 크기·중복 항목 확인이 필요합니다.')
        for m in members:
            path = PurePosixPath(m.filename)
            mode = m.external_attr >> 16
            if (path.is_absolute() or '..' in path.parts or '\\' in m.filename or ':' in m.filename
                    or m.is_dir() or stat.S_ISLNK(mode) or m.flag_bits & 1):
                raise ValueError('허용되지 않은 묶음 경로입니다.')
        if archive.getinfo('feedback-manifest.json').file_size > 4*1024**2:
            raise ValueError('Manifest too large')
        manifest = json.loads(archive.read('feedback-manifest.json'))
        if manifest.get('schema') not in (SCHEMA, 'sidevision-feedback-v1') or manifest.get('split') != 'train' or manifest.get('control_enabled') is not False:
            raise ValueError('지원하지 않는 수정자료 형식입니다.')
        expected = {'feedback-manifest.json', *('dataset/'+p for p in manifest['files'])}
        if set(names) != expected:
            raise ValueError('명세에 없는 파일이 있습니다.')
        allowed_meta = {'annotations.json','export-status.json','classes.json','label-provenance.json','README.txt','dataset.yaml.example'}
        for name, entry in manifest['files'].items():
            parts = PurePosixPath(name).parts
            image = len(parts)==3 and parts[:2]==('images','train') and parts[-1].endswith('.png')
            label = len(parts)==3 and parts[:2]==('labels','train') and parts[-1].endswith('.txt')
            if name not in allowed_meta and not image and not label:
                raise ValueError('수정자료에 실행 파일이나 지원하지 않는 파일이 있습니다.')
            info = archive.getinfo('dataset/'+name)
            if info.file_size != entry['bytes'] or info.file_size > 64*1024**2:
                raise ValueError('파일 크기가 명세와 다릅니다.')
            if hashlib.sha256(archive.read(info)).hexdigest() != entry['sha256']:
                raise ValueError('수정자료 해시가 다릅니다.')
        output.mkdir(parents=True)
        for name in manifest['files']:
            dest = output/Path(*PurePosixPath(name).parts)
            if output.resolve() not in dest.resolve().parents:
                raise ValueError('Output escaped dataset directory')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read('dataset/'+name))
    checked = inspect_dataset(output, 'train', allow_empty_labels=True)
    from .correction_store import approval
    if len(checked['document']['frames']) != manifest['frames'] or any(not approval(f) for f in checked['document']['frames']):
        raise ValueError('확인된 수정 장면 명세가 다릅니다.')
    (output/'feedback-import.json').write_text(json.dumps({'archive_sha256':sha256(archive_path),'manifest':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    return output


def main():
    import argparse
    from .runtime import configure_runtime
    configure_runtime()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['import-train'])
    p.add_argument('archive',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--settings',type=Path,required=True)
    args=p.parse_args()
    from .training import validate_settings,inspect_dataset,train_model
    config=json.loads(args.settings.read_text(encoding='utf-8'))
    validate_settings(config)
    inspect_dataset(config['validation_dataset'],'val')
    dataset=import_feedback(args.archive,args.output/'dataset')
    config.update(train_dataset=str(dataset),output=str(args.output/'training'),cumulative=True,auto_apply=True,
                  model=str(Path(__file__).resolve().parents[2]/'yolo26s.pt'))
    (args.output/'job.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    result=train_model(config)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
