"""One-time signed manager/app repair for a completed standalone SSD install."""
import base64
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT=Path('/run/carrot-data/sidevision-learning')
PUBLIC_KEY='e79c8d3948950b5c911757b385d56c0aa41ebd9b2bc23e33ffd679916bdd3db0'
VERSION='2026.12.04.16'
URL='https://raw.githubusercontent.com/go1sk1/carrot-jetson-yolo26s/sidevision-updates/updates/releases/'+VERSION+'.json.gz'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()


def verified(raw):
    if len(raw)>8<<20:raise ValueError('Oversized signed release')
    import io
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        data=stream.read((8<<20)+1)
    if len(data)>8<<20:raise ValueError('Oversized release contents')
    envelope=json.loads(data);body=envelope['body']
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC_KEY)).verify(base64.b64decode(envelope['signature'],validate=True),canonical(body))
    if body.get('version')!=VERSION:raise ValueError('Unexpected release version')
    entry=body['files']['tools/sidevision/mobile_manager.py']
    code=base64.b64decode(entry['data'],validate=True)
    if len(code)!=entry['bytes'] or hashlib.sha256(code).hexdigest()!=entry['sha256']:raise ValueError('Manager checksum mismatch')
    # Only code covered by the existing trusted release signature is loaded.
    import types
    manager=types.ModuleType('verified_standalone_manager')
    exec(compile(code,'<signed-mobile-manager>','exec'),manager.__dict__)
    checked,files=manager.validate_release(envelope)
    if checked!=body or manager.MANAGER_VERSION!='2026.12.04.mobile7':raise ValueError('Unsupported signed manager')
    return manager,envelope,body,files


def main():
    if os.geteuid()!=0:raise RuntimeError('Run with sudo and the Sidevision venv Python')
    if os.uname().machine!='aarch64' or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise RuntimeError('This repair is for the Jetson 36.4.7 SSD image only')
    if json.loads((ROOT/'install-state.json').read_text()).get('state')!='complete':
        raise RuntimeError('First installation must finish before applying this update')
    print('1/4 서명된 복구 버전을 다운로드하고 검증합니다.',flush=True)
    with urllib.request.urlopen(URL,timeout=30) as response:raw=response.read((8<<20)+1)
    manager,envelope,body,files=verified(raw)
    manager.plain(ROOT)
    manager.require_setup_boot(ROOT)
    if manager.state(ROOT).get('highest_sequence',0)>body['sequence']:
        raise RuntimeError('A newer version is already installed; it will not be downgraded')
    print('2/4 콤마 미연결·영상 대기·주행 GPU 미사용을 확인합니다.',flush=True)
    manager.MaintenanceGate()()
    # Stage only signed application code. Preserve current selection and models.
    with manager.update_lock(ROOT):
        if manager.state(ROOT).get('transaction'):raise RuntimeError('An update is already in progress')
        manager.stage(ROOT,envelope)
    source=manager.folder(ROOT,VERSION)
    sys.path.insert(0,str(source))
    from tools.sidevision import mobile_setup
    mapping=mobile_setup.plan(ROOT,source,files,manager)
    if any((ROOT/name).read_bytes()!=data for name,data in mapping.items() if name!='app-updater/app_updater.py'):
        raise RuntimeError('This small repair does not change boot or model services. Keep the diagnostic output for review.')
    print('3/4 업데이트 관리자를 갱신합니다. 기존 관리자는 백업합니다.',flush=True)
    mobile_setup.install(ROOT,source,body,files,manager,manager_only=False)
    print('4/4 인식 앱을 갱신합니다. 화면이 잠시 재연결됩니다.',flush=True)
    archive=manager.plain(ROOT/'app-updater'/('repair-'+VERSION+'.json'))
    manager.durable(archive,envelope)
    progress=manager.Progress(ROOT,'update')
    try:
        if manager.state(ROOT)['active']!=VERSION:
            manager.apply(ROOT,version=VERSION,archive=archive,progress=progress)
        progress.finish()
    except Exception as error:
        progress.finish(error);raise
    selected=manager.state(ROOT)
    if selected['active']!=VERSION or mobile_setup.worker_status(ROOT).get('manager_version')!=manager.MANAGER_VERSION:
        raise RuntimeError('Final installed version could not be confirmed')
    print('완료: '+VERSION+' / 콤마 없이 업데이트 가능. 웹 화면을 새로고침하세요.',flush=True)


if __name__=='__main__':main()
