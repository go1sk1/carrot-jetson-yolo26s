"""Fixed, signed, owner-requested phone setup. Writes only this app's DATA files.

No arbitrary command/path/URL arguments. No original Jetlink source, firmware,
OS mount, model, Wi-Fi setting, or vehicle control change. No primary restart.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import types

ROOT=Path('/run/carrot-data/sidevision-learning')
PUBLIC_KEY='e79c8d3948950b5c911757b385d56c0aa41ebd9b2bc23e33ffd679916bdd3db0'
OLD_MANAGER='fa9ee5a41877f1c562c0e71fdaf91b481c32d6ee625d9a6b20fade0d1eab371c'
PARKED_MANAGER='a2e5fd301ae1620251159ae0f3bcee6678169399ba0352c3556894ee05cb196c'
OLD_HELPERS={'boot.py':'6e19936a1b16c86ea24687286482fad17ce82e1d6dcdb3431a19dc8a98896507',
             'cooperative.py':'2c7de1e09c41c5c3662fd1923bc5112ab25fa50a6363755dde8d9d44a5a320b2'}
INFERENCE='sidevision-review-inference.service'
MAX_RELEASE=8<<20


def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()


def plain(path):
    path=Path(path).absolute()
    for part in (path,*path.parents):
        if part.is_symlink() or getattr(part,'is_junction',lambda:False)():raise ValueError('Linked installation path')
    if path.exists() and path.is_file() and path.stat().st_nlink!=1:raise ValueError('Shared installation file')
    return path


def read_json(path,limit=65536):
    with plain(path).open('rb') as stream:raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('Oversized installation record')
    return json.loads(raw)


def verified_source(root=ROOT):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    source=plain(Path(__file__).absolute().parents[2])
    if source.parent!=plain(root/'app-updater/releases'):raise ValueError('Only an installed signed release can perform setup')
    envelope=read_json(source/'release.json',MAX_RELEASE)
    body=envelope['body']
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC_KEY)).verify(
        base64.b64decode(envelope['signature'],validate=True),canonical(body))
    if (body.get('schema')!='sidevision-app-release-v1' or body.get('mobile_setup_schema')!=1 or
            body.get('version')!=source.name or body.get('resident_protocol')!='sidevision-resident-v1' or
            body.get('vehicle_control_enabled') is not False or body.get('changes_models') is not False):
        raise ValueError('Unsupported signed setup release')
    entry=body['files']['tools/sidevision/mobile_manager.py']
    data=base64.b64decode(entry['data'],validate=True)
    if len(data)>128*1024 or len(data)!=entry['bytes'] or digest(data)!=entry['sha256']:
        raise ValueError('Invalid signed manager')
    manager=types.ModuleType('signed_phone_manager')
    exec(compile(data,'<signed-phone-manager>','exec'),manager.__dict__)
    _,files=manager.validate_release(envelope)
    for name,expected in files.items():
        if plain(source/name).read_bytes()!=expected:raise ValueError('Installed signed source changed')
    selected=manager.state(root)
    if selected.get('active')!=source.name or selected.get('transaction'):
        raise ValueError('Wait for the application update to finish before setup')
    return source,body,files,manager


def public_status(root=ROOT):
    result={'supported':True,'complete':False,'reboot_required':False}
    try:
        receipt=read_json(root/'mobile-setup.json')
        if receipt.get('state')=='complete':
            result.update(complete=True,version=receipt.get('version'),
                reboot_required=receipt.get('boot_id')==Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except FileNotFoundError:pass
    except (OSError,ValueError,TypeError):result['error']='설치 상태를 읽을 수 없습니다.'
    try:
        failure=read_json(root/'mobile-setup-error.json')
        if not result['complete'] or failure.get('time',0)>receipt.get('time',0):
            result.update(error_code=failure.get('error_code'),error=failure.get('error'),detail=failure.get('detail'))
    except (OSError,ValueError,TypeError):pass
    return result


def worker_status(root):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as stream:
        stream.settimeout(3);stream.connect(str(root/'app-updater/control.sock'))
        stream.sendall(b'{"action":"status"}\n')
        with stream.makefile('rb') as incoming:raw=incoming.readline(16385)
    if len(raw)>16384:raise ValueError('Oversized worker response')
    value=json.loads(raw)
    if value.get('ok') is not True:raise ValueError('Worker did not answer')
    return value['result']


def plan(root,source,files,manager):
    if os.uname().machine!='aarch64' or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    installed=read_json(root/'install-state.json')
    if installed.get('state')!='complete' or installed.get('control_enabled') is not False:
        raise ValueError('Complete observation-only base installation required')
    if read_json(root/'collection-enabled.json').get('enabled') is not True:raise ValueError('Collection is disabled by the owner')
    from . import cooperative,boot,resident_inference
    if not cooperative.load_config(root,verify_models=True):raise ValueError('Verified cooperative configuration required')
    bootstrap=Path('/usr/lib/systemd/system/sidevision-review-bootstrap.service')
    if plain(bootstrap).read_bytes().replace(b'\r\n',b'\n')!=boot.bootstrap_text(root,cooperative=True).encode():
        raise ValueError('Existing boot registration differs; no OS changes made')
    if plain(root/'systemd'/manager.WORKER).read_text()!=manager.worker_unit(root):raise ValueError('Existing update unit differs')
    observer=plain(root/'systemd'/manager.UNIT).read_text()
    if f'ExecStart={root}/venv/bin/python -B {root}/app-updater/app_updater.py run-observer' not in observer or 'User=jetlink\n' not in observer:
        raise ValueError('Existing observer unit differs')
    mapping={
        'app-updater/app_updater.py':files['tools/sidevision/mobile_manager.py'],
        'tools/sidevision/boot.py':files['tools/sidevision/boot.py'],
        'tools/sidevision/cooperative.py':files['tools/sidevision/cooperative.py'],
        'systemd/'+INFERENCE:resident_inference.unit_text(root).encode(),
        'resident-inference.json':canonical({'schema':1,'enabled':True}),
    }
    for name,new in mapping.items():
        path=plain(root/name)
        if not path.exists():
            if name in ('resident-inference.json','systemd/'+INFERENCE):continue
            raise ValueError('Required installed helper is missing')
        old=path.read_bytes()
        if old==new:continue
        if name=='app-updater/app_updater.py' and digest(old) in (OLD_MANAGER,PARKED_MANAGER):continue
        if name.startswith('tools/sidevision/') and digest(old.replace(b'\r\n',b'\n'))==OLD_HELPERS.get(path.name):continue
        raise ValueError('An installed helper changed independently: '+name)
    return mapping


def restore_files(root,before,written,manager):
    for name,new in reversed(list(written.items())):
        path=plain(root/name)
        if path.read_bytes()!=new:raise RuntimeError('Changed setup file retained for owner review: '+name)
        previous=before[name]
        if previous is None:
            path.unlink()  # Exact newly created setup file only; never a recursive delete.
        else:manager.durable(path,previous)


def install(root,source,body,files,manager):
    mapping=plan(root,source,files,manager)
    gate=manager.MaintenanceGate();gate()
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise RuntimeError('Application update is still running')
        if (root/'mobile-setup.json').exists():
            prior=read_json(root/'mobile-setup.json')
            if (prior.get('state')=='complete' and prior.get('installed_hashes')=={n:digest(v) for n,v in mapping.items()}
                    and all(plain(root/n).read_bytes()==v for n,v in mapping.items())):
                return prior
        protected=manager.protected_state(root)
        if any('ro' not in value.split(',') for value in protected['mounts'].values()):raise ValueError('Protected filesystems must stay read-only')
        observer=manager.command('systemctl','show',manager.UNIT,'-p','MainPID','-p','NRestarts','-p','ActiveState')
        before={name:(plain(root/name).read_bytes() if plain(root/name).exists() else None) for name in mapping}
        backup=plain(root/'installation'/('mobile-setup-'+body['version']))
        backup.mkdir(parents=True,exist_ok=True)
        snapshot={'version':body['version'],'files':{n:base64.b64encode(v).decode() if v is not None else None for n,v in before.items()}}
        if (backup/'before.json').exists():
            saved=read_json(backup/'before.json',1<<20)
            if saved.get('version')!=body['version'] or set(saved.get('files',{}))!=set(mapping):raise ValueError('Unknown setup backup retained')
        else:manager.durable(backup/'before.json',snapshot)
        gate();written={};stopped=False
        try:
            manager.command('systemctl','stop',manager.WORKER);stopped=True
            # Only DATA helper files and our own new service. The primary and
            # observer remain running. Boot registration itself is unchanged.
            for name,new in mapping.items():
                gate()
                path=plain(root/name)
                current=path.read_bytes() if path.exists() else None
                if current!=before[name]:raise RuntimeError('File changed during setup')
                if current!=new:manager.durable(path,new);written[name]=new
            manager.command('systemctl','start',manager.WORKER)
            until=time.monotonic()+10
            while True:
                try:
                    if worker_status(root).get('manager_version')==manager.MANAGER_VERSION:break
                except (OSError,ValueError):pass
                if time.monotonic()>=until:raise RuntimeError('Updated manager did not answer')
                time.sleep(.2)
            if manager.protected_state(root)!=protected or manager.command('systemctl','show',manager.UNIT,'-p','MainPID','-p','NRestarts','-p','ActiveState')!=observer:
                raise RuntimeError('Protected service/settings changed independently')
            gate()
            receipt={'state':'complete','version':body['version'],'manager_version':manager.MANAGER_VERSION,
                'boot_id':manager.boot_id(),'reboot_required_at_install':True,'primary_restarted':False,
                'observer_restarted':False,'root_or_efi_modified':False,'time':time.time(),
                'installed_hashes':{n:digest(v) for n,v in mapping.items()}}
            manager.durable(root/'mobile-setup.json',receipt)
            return receipt
        except BaseException:
            if stopped:manager.command('systemctl','stop',manager.WORKER)
            restore_files(root,before,written,manager)
            if stopped:manager.command('systemctl','start',manager.WORKER)
            raise


def reboot(root,manager):
    if read_json(root/'mobile-setup.json').get('state')!='complete':raise ValueError('Finish setup first')
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise ValueError('Update still running')
        manager.MaintenanceGate()()
        manager.command('systemctl','reboot')
    return {'reboot_requested':True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('install','reboot','check'))
    args=parser.parse_args()
    if os.geteuid()!=0:raise PermissionError('This fixed action needs the installed owner sudo authorization')
    def interrupted(*_):raise KeyboardInterrupt('Setup service was interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    manager=None
    try:
        source,body,files,manager=verified_source()
        # Bound fixed systemctl/findmnt calls. No shell, user commands or paths.
        manager.command=lambda *items:subprocess.check_output(list(map(str,items)),text=True,
            stderr=subprocess.STDOUT,timeout=15).strip()
        if args.action=='check':
            plan(ROOT,source,files,manager);result={'checked':True}
        elif args.action=='install':result=install(ROOT,source,body,files,manager)
        else:result=reboot(ROOT,manager)
        print(json.dumps(result,ensure_ascii=False))
    except Exception as error:
        if manager is not None and isinstance(error,manager.UpdateBlocked):code,message=error.code,str(error)
        else:code,message='setup_failed','설정을 완료하지 못했습니다. 기존 파일을 보존했습니다. 진단 기록을 확인해 주세요.'
        record={'state':'failed','error_code':code,'error':message,'detail':type(error).__name__+': '+str(error)[:400],'time':time.time()}
        if manager is not None:manager.durable(ROOT/'mobile-setup-error.json',record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    # Fixed module execution gives plan() its signed package imports.
    main()
