"""Manual control of the independent observer; a transient unit, never auto-start."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import uuid

ROOT=Path(__file__).resolve().parents[2]
LIVE=ROOT/'live'
UNIT='sidevision-observer.service'
DESCRIPTION='Sidevision read-only camera observer'


def command(*args,check=True):
    return subprocess.run(args,check=check,capture_output=True,text=True)


def unit_active():
    return command('systemctl','is-active','--quiet',UNIT,check=False).returncode==0


def check_owner():
    loaded=command('systemctl','show',UNIT,'--property=LoadState','--value',check=False).stdout.strip()
    if loaded=='not-found':
        return
    desc=command('systemctl','show',UNIT,'--property=Description','--value',check=False).stdout.strip()
    if desc and desc!=DESCRIPTION:
        raise RuntimeError('A different unit already uses the observer name')


def latest():
    data=json.loads((LIVE/'latest.json').read_text())
    path=Path(data['run'])
    if path.parent!=LIVE/'runs' or path.resolve().parent!=(LIVE/'runs').resolve():
        raise ValueError('Invalid observer result path')
    return path


def status():
    active=unit_active()
    path=latest() if (LIVE/'latest.json').exists() else None
    data={}
    if path and (path/'status.json').exists():
        data=json.loads((path/'status.json').read_text())
        heartbeat_age=time.time()-(path/'status.json').stat().st_mtime
        if not active or heartbeat_age>2:
            data['result_fresh']=False
        data['heartbeat_age_s']=heartbeat_age
    return {'service_active':active,'run':str(path) if path else None,'status':data}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('start','status','stop','report'))
    p.add_argument('--duration',type=int,default=1800)
    args=p.parse_args()
    check_owner()
    if args.action=='start':
        if not 1<=args.duration<=1800:
            raise ValueError('Duration must be 1..1800 seconds')
        if unit_active():
            raise RuntimeError('Observer is already running')
        LIVE.mkdir(exist_ok=True)
        out=LIVE/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
        command('sudo','-n','systemd-run','--quiet','--collect','--unit='+UNIT,
                '--description='+DESCRIPTION,'--uid=jetlink','--property=Nice=10',
                '--property=WorkingDirectory='+str(ROOT),'--property=KillSignal=SIGINT',
                '--property=TimeoutStopSec=20','--property=RuntimeMaxSec='+str(args.duration+30),
                '--setenv=PYTHONDONTWRITEBYTECODE=1',str(ROOT/'venv/bin/python'),
                '-m','tools.sidevision.live','--engine',str(ROOT/'models/yolo26s-fp16.plan'),
                '--metadata',str(ROOT/'models/model-meta.json'),'--profile',str(ROOT/'models/profile.json'),
                '--output',str(out),'--duration',str(args.duration))
        (LIVE/'latest.json').write_text(json.dumps({'run':str(out)}))
    elif args.action=='stop':
        if unit_active():
            command('sudo','-n','systemctl','stop',UNIT)
    elif args.action=='report':
        if unit_active():
            raise RuntimeError('Stop the observer before creating its report')
        from .live_report import build
        build(latest())
    print(json.dumps(status(),ensure_ascii=False))


if __name__=='__main__':
    main()
