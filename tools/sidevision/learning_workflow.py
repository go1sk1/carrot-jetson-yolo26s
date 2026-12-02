"""One-click dispatch: keep corrections, train each head, validate separately."""
import argparse
import json
from pathlib import Path
import time
import os
import threading
import uuid

from .learning_events import write_json


def _run(config):
    from .runtime import configure_runtime
    configure_runtime()
    from .mask_training import collect,train
    from .feedback import manual_document
    from .dataset import export_dataset
    from .training import train_model,validate_settings
    root=Path(config['library']);output=Path(config['output']);output.mkdir(parents=True,exist_ok=False)
    results={};review=Path(config['review'])
    ids=collect(review,root/'road')
    if ids:
        try:results['road']=train(root/'road',config['road_weights'],output/'road',config.get('road_epochs',3))
        except Exception as e:results['road']={'state':'pending','reason':str(e),'labels_preserved':True}
    document=json.loads(Path(config['annotations']).read_text(encoding='utf-8'))
    try:document=manual_document(document)
    except ValueError:document=None
    if document and not (output/'cancel.request').exists():
        try:
            write_json(output/'annotations.json',document)
            dataset=export_dataset(output/'annotations.json',config['source'],output/'objects','train')
            settings=json.loads(Path(config['training_settings']).read_text(encoding='utf-8'))
            settings.update(train_dataset=str(dataset),output=str(output/'yolo'),cumulative=True,auto_apply=True,
                            model=config['object_weights'])
            validate_settings(settings)
            results['objects']=train_model(settings)
        except Exception as e:results['objects']={'state':'pending','reason':str(e),'labels_preserved':True}
    result={'control_enabled':False,'results':results,'created_utc_s':time.time(),
            'state':'cancelled' if (output/'cancel.request').exists() else 'complete' if results else 'no_corrections',
            'note':'Accepted perception models are for offline analysis; TensorRT re-export and fusion revalidation required before Jetson adoption.'}
    write_json(output/'workflow-result.json',result)
    return result


def run(config):
    """One library writer; another editor may still save its own corrections."""
    library=Path(config['library']);library.mkdir(parents=True,exist_ok=True)
    lock=library/'learning-job.lock';token=f'{os.getpid()}:{uuid.uuid4().hex}'
    try:
        with lock.open('x',encoding='utf-8') as stream:stream.write(token)
    except FileExistsError:
        raise RuntimeError('다른 누적학습 작업이 진행 중입니다. 수정자료는 보존됩니다.')
    finished=threading.Event();output=Path(config['output'])
    def cancellation():
        while not finished.wait(.25):
            if (output/'cancel.request').is_file():
                for name in ('road','yolo'):
                    child=output/name
                    if child.is_dir():(child/'cancel.request').touch(exist_ok=True)
    worker=threading.Thread(target=cancellation,daemon=True);worker.start()
    try:
        return _run(config)
    finally:
        finished.set();worker.join()
        if lock.read_text(encoding='utf-8')==token:lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);args=p.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text(encoding='utf-8'))),ensure_ascii=False,default=str))
