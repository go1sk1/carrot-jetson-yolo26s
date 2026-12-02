"""Offline GPU contention test: independent driving plan + recorded-video YOLO.

All outputs stay in files. No Jetlink client, CAN, vehicle messages or service
configuration is used. Driving inputs are synthetic, so this is a timing test.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--driving-engine',type=Path,required=True)
    p.add_argument('--yolo-engine',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--yolo-rate',type=float,default=20)
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--runtime-root',type=Path,help='Isolated code directory; defaults to --root')
    p.add_argument('--road-model',choices=['yolop','yolopv2'])
    p.add_argument('--road-engine',type=Path)
    p.add_argument('--road-rate',type=float,default=10)
    p.add_argument('--fusion-engine',type=Path)
    p.add_argument('--fusion-inputs',type=Path)
    p.add_argument('--fusion-manifest',type=Path)
    p.add_argument('--fusion-rate',type=float,default=10)
    a=p.parse_args()
    if a.seconds<=0 or a.yolo_rate<0 or a.road_rate<=0:
        p.error('Invalid duration/rate')
    if bool(a.road_model) != bool(a.road_engine):
        p.error('--road-model and --road-engine must be supplied together')
    if any((a.fusion_engine,a.fusion_inputs,a.fusion_manifest)) and not all((a.fusion_engine,a.fusion_inputs,a.fusion_manifest)):
        p.error('Fusion engine, inputs and manifest must be supplied together')
    if a.fusion_rate<=0:
        p.error('Fusion rate must be positive')
    a.output.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    common=[sys.executable,'-B','-m','tools.sidevision.native_trt']
    start=a.output/'start.flag'
    commands={'driving':common+['driving','--engine',str(a.driving_engine),'--output',str(a.output/'driving'),
                 '--seconds',str(a.seconds),'--rate','20']}
    if a.yolo_rate:
        commands['yolo']=common+['analyze','--engine',str(a.yolo_engine),'--source',str(a.video),
            '--metadata',str(a.root/'models/model-meta.json'),'--profile',str(a.root/'models/profile.json'),
            '--output',str(a.output/'yolo'),'--frames','0','--seconds',str(a.seconds),
            '--rate',str(a.yolo_rate),'--graph']
    if a.road_model:
        commands['road']=[sys.executable,'-B','-m','tools.sidevision.road',
            '--model',a.road_model,'--engine',str(a.road_engine),'--source',str(a.video),
            '--output',str(a.output/'road'),'--seconds',str(a.seconds),
            '--rate',str(a.road_rate),'--no-masks']
    if a.fusion_engine:
        commands['fusion']=[sys.executable,'-B','-m','tools.sidevision.neural_runtime',
            '--engine',str(a.fusion_engine),'--inputs',str(a.fusion_inputs),'--manifest',str(a.fusion_manifest),
            '--output',str(a.output/'fusion'),'--seconds',str(a.seconds),'--rate',str(a.fusion_rate)]
    children={}; handles=[]; monitor=None
    try:
        for name,command in commands.items():
            log=(a.output/(name+'.log')).open('w'); handles.append(log)
            children[name]=subprocess.Popen(command+['--ready',str(a.output/(name+'.ready')),'--start',str(start)],
                cwd=a.runtime_root or a.root,env=env,stdout=log,stderr=subprocess.STDOUT)
        timeout=time.monotonic()+240
        while not all((a.output/(name+'.ready')).exists() for name in children):
            for name,child in children.items():
                if child.poll() is not None:
                    raise RuntimeError(f'{name} exited during loading: {child.returncode}')
            if time.monotonic()>timeout:
                raise TimeoutError('Engine preparation timed out')
            time.sleep(.2)
        log=(a.output/'tegrastats.log').open('w'); handles.append(log)
        monitor=subprocess.Popen(['tegrastats','--interval','500'],stdout=log,stderr=subprocess.STDOUT)
        start.write_text(str(time.time()))
        timeout=time.monotonic()+a.seconds+90
        while any(child.poll() is None for child in children.values()):
            if time.monotonic()>timeout:
                raise TimeoutError('Concurrent workload timed out')
            time.sleep(.5)
        for name,child in children.items():
            if child.returncode:
                raise RuntimeError(f'{name} failed with exit {child.returncode}')
        result={'control_enabled':False,'driving_inputs':'synthetic; not a road-quality test',
                'yolo_rate':a.yolo_rate,'seconds_requested':a.seconds,
                'road_model':a.road_model,'road_rate':a.road_rate if a.road_model else None,
                'fusion_rate':a.fusion_rate if a.fusion_engine else None,
                'fusion_inputs':'cached recorded features, independent timing workload' if a.fusion_engine else None,
                'runs':{name:json.loads((a.output/name/'summary.json').read_text()) for name in children}}
        (a.output/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({name:entry['processing'] for name,entry in result['runs'].items()}),flush=True)
    finally:
        for child in [*children.values(),monitor]:
            if child is not None and child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait(timeout=5)
        for handle in handles: handle.close()


if __name__=='__main__':
    main()
