"""Signed observation-app updates. Manual parked activation; no OS or model writes.

The stable copy lives in DATA/app-updater. Only the observer uses a versioned
source tree; original application sources, models, settings and recordings stay.
"""
import argparse
import asyncio
import base64
from contextlib import contextmanager
import hashlib
import gzip
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shutil
import stat
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import urllib.error
import uuid

ROOT = Path('/run/carrot-data/sidevision-learning')
UNIT = 'sidevision-review-observer.service'
WORKER = 'sidevision-review-app-update.service'
PUBLIC_KEY = 'e79c8d3948950b5c911757b385d56c0aa41ebd9b2bc23e33ffd679916bdd3db0'
BASE_URL = 'https://raw.githubusercontent.com/go1sk1/carrot-jetson-yolo26s/sidevision-updates/'
CHANNEL_URL = BASE_URL + 'updates/channel.json'
MAX_BYTES = 8 << 20
VERSION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
PLATFORM = {'architecture': 'aarch64', 'l4t': '36.4.7', 'python': '3.10'}
MANAGER_VERSION = '2026.12.04.mobile1'
MAINTENANCE_URL = 'http://192.168.60.1:7000/api/sidevision/maintenance'


class UpdateBlocked(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def maintenance_facts(body, nonce):
    """Require original healthy signals; missing/ambiguous fields never mean stopped."""
    if not isinstance(body, dict) or body.get('schema') != 'sidevision-maintenance-v1' or body.get('nonce') != nonce:
        raise UpdateBlocked('invalid_vehicle_state', '차량 상태 응답을 확인할 수 없습니다.')
    device = body.get('device', {})
    if device.get('is_offroad') is True and device.get('is_onroad') is False:
        return 'offroad'
    if device.get('is_offroad') is not False or device.get('is_onroad') is not True:
        raise UpdateBlocked('unknown_vehicle_mode', '차량 작동 상태를 확인할 수 없습니다.')
    services = body.get('services', {})
    for name in ('carState', 'selfdriveState', 'carControl'):
        row = services.get(name, {})
        ages = [row.get('receive_age_ms'), row.get('event_age_ms')]
        if (any(row.get(key) is not True for key in ('seen', 'valid', 'alive')) or
                any(type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age < 250 for age in ages)):
            raise UpdateBlocked('stale_vehicle_state', '차량 속도·주행보조 상태가 최신인지 확인되지 않습니다.')
    car = services['carState'].get('values', {})
    speed = car.get('vEgo')
    if (car.get('standstill') is not True or car.get('gasPressed') is not False or
            type(speed) not in (int, float) or not math.isfinite(speed) or abs(speed) >= .01):
        raise UpdateBlocked('vehicle_moving', '차량을 완전히 정지하고 가속페달에서 발을 떼어 주세요.')
    for name, fields in [('selfdriveState', ('enabled', 'active')),
                         ('carControl', ('enabled', 'latActive', 'longActive'))]:
        if any(services[name].get('values', {}).get(key) is not False for key in fields):
            raise UpdateBlocked('assistance_engaged', '주행보조를 해제한 뒤 업데이트를 눌러 주세요.')
    return 'parked_onroad'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def maintenance_sample():
    nonce = uuid.uuid4().hex
    request = urllib.request.Request(MAINTENANCE_URL + '?nonce=' + nonce, headers={'Cache-Control': 'no-cache'})
    start = time.monotonic()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=1) as response:
            raw = response.read(16385)
        if len(raw) > 16384 or time.monotonic() - start >= .5:
            raise UpdateBlocked('slow_vehicle_state', '차량 상태 응답이 지연됐습니다. 다시 시도해 주세요.')
        return maintenance_facts(json.loads(raw), nonce)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            # Old comma software retains the previous Offroad-only path. Never
            # interpret an absent API as evidence that the vehicle is parked.
            try:
                offroad()
                return 'offroad_legacy'
            except Exception:
                raise UpdateBlocked('comma_update_required', '정차 중 Onroad 업데이트에는 콤마의 유지보수 상태 기능도 필요합니다.') from error
        raise UpdateBlocked('vehicle_state_unavailable', '콤마 차량 상태를 읽을 수 없습니다. USB 연결을 확인하세요.') from error
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise UpdateBlocked('vehicle_state_unavailable', '콤마 차량 상태를 읽을 수 없습니다. USB 연결을 확인하세요.') from error


class MaintenanceGate:
    def __init__(self, sample=maintenance_sample, clock=time.monotonic, sleep=time.sleep):
        self.sample, self.clock, self.sleep = sample, clock, sleep
        self.last = None

    def __call__(self):
        start = self.clock()
        # Re-establish a continuous 3-second stationary interval after a slow
        # download/staging interval. Every destructive step also re-reads facts.
        hold = self.last is None or start - self.last > 1
        try:
            while True:
                mode = self.sample()
                now = self.clock()
                if not hold or now - start >= 3:
                    self.last = now
                    return mode
                self.sleep(.2)
        except BaseException:
            self.last = None
            raise


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def digest(data): return hashlib.sha256(data).hexdigest()


def plain(path):
    path = Path(path).absolute()
    for p in [path, *path.parents]:
        if p.is_symlink() or getattr(p, 'is_junction', lambda: False)(): raise ValueError('Unexpected linked path')
    if path.exists() and path.is_file() and path.stat().st_nlink != 1: raise ValueError('Unexpected hard links')
    return path


def durable(path, value):
    path = plain(path); data = value if isinstance(value, bytes) else canonical(value)
    pending = plain(path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending'))
    with pending.open('xb') as stream:
        os.fchmod(stream.fileno(), 0o644)
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def read_json(path, limit=MAX_BYTES):
    with plain(path).open('rb') as f: data = f.read(limit + 1)
    if len(data) > limit: raise ValueError('Oversized metadata')
    return json.loads(data)


def decode_release(data):
    if len(data) > MAX_BYTES: raise ValueError('Oversized release')
    if data.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream: data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES: raise ValueError('Oversized expanded release')
    return json.loads(data)


def signed(envelope, key=PUBLIC_KEY):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    body = envelope['body']
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(
        base64.b64decode(envelope['signature'], validate=True), canonical(body))
    return body


def code_path(name):
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in ('', '.', '..') for x in name.split('/')) or '\\' in name:
        raise ValueError('Unsafe source path')
    if name in ('tools/__init__.py', 'LICENSE'): return True
    if not name.startswith('tools/sidevision/'): raise ValueError('Only Sidevision application sources are accepted')
    if p.suffix not in ('.py', '.html') and p.name != 'requirements-live.txt' and not p.name.startswith('LICENSE'):
        raise ValueError('Models, settings, recordings and binaries are excluded')
    return True


def validate_release(envelope, key=PUBLIC_KEY):
    body = signed(envelope, key)
    if body.get('schema') != 'sidevision-app-release-v1' or not VERSION.fullmatch(body.get('version', '')):
        raise ValueError('Invalid application release')
    if type(body.get('sequence')) is not int or body['sequence'] < 1 or body.get('platform') != PLATFORM:
        raise ValueError('Incompatible application release')
    if body.get('vehicle_control_enabled') is not False or body.get('changes_models') is not False:
        raise ValueError('Only observation application updates are supported')
    files = body.get('files', {})
    needed = {'tools/__init__.py', 'tools/sidevision/__init__.py', 'tools/sidevision/device_setup.py',
              'tools/sidevision/live.py', 'tools/sidevision/wifi_view.py', 'tools/sidevision/wifi_view.html',
              'tools/sidevision/requirements-live.txt', 'LICENSE'}
    if not needed <= set(files) or len(files) > 200: raise ValueError('Incomplete or oversized application')
    decoded = {}; total = 0
    for name, entry in files.items():
        code_path(name); data = base64.b64decode(entry['data'], validate=True); total += len(data)
        if total > MAX_BYTES or len(data) != entry['bytes'] or digest(data) != entry['sha256']:
            raise ValueError('Source checksum/size mismatch')
        if name.endswith('.py'): compile(data, name, 'exec')
        decoded[name] = data
    return body, decoded


def checked_url(url):
    p = urllib.parse.urlsplit(url)
    if not url.startswith(BASE_URL) or p.scheme != 'https' or p.username or p.password or p.query or p.fragment:
        raise ValueError('Unexpected update location')
    if urllib.parse.unquote(p.path) != p.path or any(x in ('.', '..') for x in p.path.split('/')): raise ValueError('Unsafe update location')
    return url


def fetch(url, limit):
    checked_url(url)
    with urllib.request.urlopen(url, timeout=20) as response:
        checked_url(response.url); data = response.read(limit + 1)
    if len(data) > limit: raise ValueError('Oversized update download')
    return data


def channel(envelope, key=PUBLIC_KEY):
    body = signed(envelope, key)
    if body.get('schema') != 'sidevision-app-channel-v1': raise ValueError('Unknown update channel')
    item = body['release']; checked_url(item['url'])
    if (not VERSION.fullmatch(item.get('version', '')) or type(item.get('sequence')) is not int or item['sequence'] < 1
            or type(item.get('bytes')) is not int or not 0 < item['bytes'] <= MAX_BYTES
            or not re.fullmatch('[0-9a-f]{64}', item.get('sha256', ''))): raise ValueError('Invalid update identity')
    return body


def home(root): return plain(root / 'app-updater')
def state(root): return read_json(home(root) / 'selection.json', 65536)
def boot_id(): return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


@contextmanager
def update_lock(root):
    import fcntl
    with plain(home(root) / 'update.lock').open('a') as f:
        os.fchmod(f.fileno(), 0o644); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def updater_running(root):
    import fcntl
    try:
        with plain(home(root) / 'update.lock').open('rb') as f:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: return True
    except FileNotFoundError: pass
    return False


def selected(root, current_boot=None, running=None):
    value = state(root); pending = value.get('transaction')
    if pending:
        alive = updater_running(root) if running is None else running
        if pending['boot_id'] != (current_boot or boot_id()) or not alive:
            return pending['before']['active']
    return value['active']


def folder(root, version):
    if not VERSION.fullmatch(version): raise ValueError('Invalid source version')
    return plain(home(root) / 'releases' / version)


def verified_folder(root, version, key=PUBLIC_KEY):
    target = folder(root, version); metadata = read_json(target / 'release.json')
    if version == state(root)['baseline']:
        body = metadata
        if body.get('version') != version or body.get('local_baseline') is not True: raise ValueError('Invalid baseline')
        expected = body['hashes']
    else:
        body, files = validate_release(metadata, key)
        if body['version'] != version: raise ValueError('Version mismatch')
        expected = {n: digest(data) for n, data in files.items()}
    for n, value in expected.items():
        code_path(n)
        if digest(plain(target / n).read_bytes()) != value: raise ValueError('Installed source changed')
    return target, body


def stage(root, envelope, key=PUBLIC_KEY):
    body, files = validate_release(envelope, key)
    requirements = 'tools/sidevision/requirements-live.txt'
    def dependencies(data):
        return sorted(line.strip() for line in data.decode().splitlines() if line.strip() and not line.lstrip().startswith('#'))
    if dependencies(files[requirements]) != dependencies(plain(root / requirements).read_bytes()):
        raise ValueError('Python dependency changes need a separately tested installer')
    target = folder(root, body['version'])
    if target.exists():
        if read_json(target / 'release.json') != envelope: raise ValueError('Release version conflict')
        verified_folder(root, body['version'], key); return body
    temporary = plain(home(root) / 'releases' / ('staging-' + uuid.uuid4().hex)); temporary.mkdir()
    for n, data in files.items():
        path = temporary / n; path.parent.mkdir(parents=True, exist_ok=True); durable(path, data)
    durable(temporary / 'release.json', envelope)
    # A new interpreter checks imports without constructing engines or cameras.
    subprocess.run([str(root/'venv/bin/python'), '-B', '-c',
                    'import tools.sidevision.device_setup, tools.sidevision.wifi_view'],
                   cwd=temporary, check=True, timeout=30, capture_output=True)
    temporary.rename(target)
    fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    return body


def command(*args): return subprocess.check_output(list(map(str, args)), text=True, stderr=subprocess.STDOUT).strip()


def offroad():
    with urllib.request.urlopen('http://192.168.60.1:7000/api/vision_test/status', timeout=4) as f:
        device = json.load(f)['device']
    if device.get('is_offroad') is not True or device.get('is_onroad') is not False:
        raise RuntimeError('정차·주행보조 해제 상태를 확인할 수 없습니다. 기존 버전을 유지합니다.')


def protected_state(root):
    return {'primary': command('systemctl', 'show', 'carrot-jetlink.service', '-p', 'MainPID', '-p', 'NRestarts', '-p', 'ActiveState'),
            'mounts': {p: command('findmnt', '-n', '-o', 'OPTIONS', '-T', p) for p in ('/', '/boot/efi')},
            'settings': {n: digest((root/n).read_bytes()) for n in ('wifi-view.json', 'cooperative-config.json', 'collection-enabled.json') if (root/n).exists()}}


def observer_process(pid, main_pid):
    """device_setup is the unit MainPID; the HTTP observer is its direct child."""
    if type(pid) is not int or type(main_pid) is not int or pid <= 0 or main_pid <= 0:
        return False
    if pid == main_pid:
        return True
    try:
        status = (Path('/proc')/str(pid)/'status').read_text()
        if len(status) > 16384:
            return False
        parent = next(line.split(':', 1)[1].strip() for line in status.splitlines() if line.startswith('PPid:'))
        if parent != str(main_pid):
            return False
        child_group = (Path('/proc')/str(pid)/'cgroup').read_text()
        main_group = (Path('/proc')/str(main_pid)/'cgroup').read_text()
        return (len(child_group) <= 16384 and child_group == main_group and
                any(line.endswith('/'+UNIT) for line in child_group.splitlines()))
    except (OSError, ValueError, StopIteration):
        return False


def restart_check(root, active, check=None):
    check = check or MaintenanceGate()
    check(); started = time.time()
    if not active: return
    command('systemctl', 'restart', UNIT)
    healthy_since = None
    health_pid = None
    until = time.monotonic() + 60
    while time.monotonic() < until:
        check()
        if command('systemctl', 'is-active', UNIT) != 'active': raise RuntimeError('인식 서비스가 시작되지 않았습니다.')
        statuses = sorted((root/'sessions').glob('*/status.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        if statuses and statuses[0].stat().st_mtime >= started:
            record = read_json(statuses[0], 65536)
            try:
                port = read_json(root/'wifi-view.json', 4096)['port']
                pid = int(command('systemctl', 'show', UNIT, '-p', 'MainPID', '--value'))
                base = 'http://127.0.0.1:' + str(port)
                healthy = False
                try:
                    with urllib.request.urlopen(base+'/api/diagnostics', timeout=2) as f:
                        data = f.read(65537)
                    diagnostic = json.loads(data) if len(data) <= 65536 else {}
                    healthy = (observer_process(diagnostic.get('observer_pid'), pid) and
                               diagnostic.get('viewer_revision') == state(root)['active'])
                except urllib.error.HTTPError as error:
                    if error.code != 404: raise
                    # Pre-diagnostics releases keep their original preparation
                    # health criterion. New diagnostics distinguish a healthy
                    # viewer waiting for models from a failed app installation.
                    healthy = record.get('cooperative_prepared') is True and pid > 0
                with urllib.request.urlopen(base+'/api/frame', timeout=2) as f:
                    healthy = healthy and f.status == 200
                if healthy:
                    if healthy_since is None or pid != health_pid:
                        healthy_since = time.monotonic(); health_pid = pid
                    if time.monotonic() - healthy_since >= 2:
                        return
                else:
                    healthy_since = None
            except (OSError, ValueError, TypeError, KeyError):
                healthy_since = None
        time.sleep(.5)
    raise RuntimeError('새 인식 앱의 실행 버전 또는 Wi-Fi 화면 확인에 실패했습니다.')


def activate(root, version, sequence, restart, check=None, clock=boot_id):
    """Caller holds update_lock. Durable pointer, verified rollback and boot recovery."""
    check = check or MaintenanceGate()
    before = state(root)
    if before.get('transaction'): raise RuntimeError('이전 중단 작업을 먼저 복구하세요.')
    if before['active'] == version: return before
    check()
    pending = {**before, 'active': version, 'transaction': {'before': before, 'boot_id': clock()}}
    durable(home(root)/'selection.json', pending)
    try:
        check(); restart(); check()
    except BaseException as error:
        durable(home(root)/'selection.json', before)
        recovered = False
        try: check(); restart(); recovered = True
        except Exception: pass
        durable(home(root)/'last-result.json', {'state': 'rolled_back', 'error': str(error),
            'restored': before['active'], 'restarted': recovered, 'time': time.time()})
        raise
    after = {**before, 'active': version, 'previous': before['active'],
             'highest_sequence': max(before['highest_sequence'], sequence)}
    durable(home(root)/'selection.json', after)
    durable(home(root)/'last-result.json', {'state': 'complete', 'version': version, 'time': time.time()})
    return after


def recover(root):
    value = state(root)
    if value.get('transaction'):
        old = value['transaction']['before']; verified_folder(root, old['active'])
        durable(home(root)/'selection.json', old)
        durable(home(root)/'last-result.json', {'state': 'interrupted_recovered', 'restored': old['active'], 'time': time.time()})


def check_update(root):
    envelope = json.loads(fetch(CHANNEL_URL, 65536)); body = channel(envelope)
    if body['release']['sequence'] < state(root)['highest_sequence']: raise ValueError('Older channel metadata rejected')
    durable(home(root)/'channel.json', envelope)
    durable(home(root)/'check.json', {'checked_at': time.time(), 'error': None})
    return body


def status(root):
    value = state(root); active = selected(root)
    result = {'installed': active, 'available': False, 'version': None, 'notes': '',
              'manager_version': MANAGER_VERSION, 'activation_policy': 'offroad_or_verified_stationary_disengaged',
              'rollback_available': bool(value.get('previous')), 'updating': updater_running(root)}
    try:
        body = channel(read_json(home(root)/'channel.json', 65536)); item = body['release']
        if item['sequence'] >= value['highest_sequence']:
            result.update(available=item['version'] != active, version=item['version'], notes=body.get('notes', '')[:1000])
    except FileNotFoundError: pass
    for file, key in [('check.json', 'check'), ('last-result.json', 'last_result'), ('operation.json', 'operation')]:
        if (home(root)/file).exists(): result[key] = read_json(home(root)/file, 65536)
    return result


def require_setup_boot(root):
    receipt = plain(root/'mobile-setup.json')
    if receipt.exists():
        record = read_json(receipt, 65536)
        if record.get('state') == 'complete' and record.get('boot_id') == boot_id():
            raise UpdateBlocked('setup_reboot_required', '최초 설정을 마치려면 먼저 이 화면에서 젯슨을 재부팅하세요.')


def apply(root, version=None, archive=None, rollback=False):
    if os.geteuid() != 0: raise PermissionError('관리자 업데이트 서비스가 필요합니다.')
    if os.uname().machine != PLATFORM['architecture'] or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    with update_lock(root):
        require_setup_boot(root)
        gate = MaintenanceGate()
        gate(); recover(root); original = protected_state(root)
        if any('ro' not in v.split(',') for v in original['mounts'].values()): raise ValueError('Protected filesystems must remain read-only')
        if rollback:
            target = state(root).get('previous')
            if not target: raise ValueError('복구할 이전 버전이 없습니다.')
            _, body = verified_folder(root, target); sequence = body.get('sequence', 0)
        else:
            if archive is None:
                item = check_update(root)['release']
                if version != item['version']: raise ValueError('새 버전 정보가 바뀌었습니다. 다시 확인하세요.')
                raw = fetch(item['url'], item['bytes'])
                if len(raw) != item['bytes'] or digest(raw) != item['sha256']: raise ValueError('Download integrity mismatch')
                envelope = decode_release(raw)
            else: envelope = read_json(archive)
            body, _ = validate_release(envelope)
            if body['sequence'] < state(root)['highest_sequence']: raise ValueError('Use explicit rollback for an older release')
            if archive is None and (body['sequence'] != item['sequence'] or body['version'] != item['version']): raise ValueError('Channel/release mismatch')
            body = stage(root, envelope); target = body['version']; sequence = body['sequence']
        if plain(root/'resident-inference.json').is_file() and body.get('resident_protocol') != 'sidevision-resident-v1':
            raise UpdateBlocked('incompatible_previous_version', '이전 버전은 새 모델 서비스를 지원하지 않아 복구할 수 없습니다. 현재 버전을 유지합니다.')
        active = subprocess.run(['systemctl', 'is-active', '--quiet', UNIT]).returncode == 0
        gate()
        result = activate(root, target, sequence, lambda: restart_check(root, active, gate), check=gate)
        if protected_state(root) != original: raise RuntimeError('Protected service/settings changed independently; inspect evidence')
        return result


def worker_unit(root):
    return f'''[Unit]
Description=Sidevision manual application update service
RequiresMountsFor={root}
[Service]
Type=simple
User=root
ExecStart={root}/venv/bin/python -B {home(root)}/app_updater.py serve
WorkingDirectory={root}
Restart=on-failure
RestartSec=10
Nice=19
MemoryMax=256M
UMask=0022
'''


def ensure_worker(root):
    path = plain(root/'systemd'/WORKER)
    if path.read_text() != worker_unit(root): raise ValueError('Update worker unit differs')
    runtime = Path('/run/systemd/system')/WORKER
    if runtime.is_symlink():
        if runtime.resolve() != path: raise ValueError('Unexpected worker unit')
    elif runtime.exists(): raise ValueError('Unexpected worker registration')
    else:
        command('systemctl', 'link', '--runtime', path); command('systemctl', 'daemon-reload')
    command('systemctl', 'start', '--no-block', WORKER)


def run_inference(root):
    version=selected(root);target,body=verified_folder(root,version)
    if body.get('resident_protocol')!='sidevision-resident-v1':
        raise ValueError('Selected app does not provide the resident protocol')
    os.chdir(target);sys.path.insert(0,str(target))
    from tools.sidevision.resident_inference import serve
    serve(root)


def run_observer(root):
    version = selected(root); target, _ = verified_folder(root, version)
    os.chdir(target); sys.path.insert(0, str(target))
    os.environ['PYTHONPATH'] = str(target)
    sys.argv = ['tools.sidevision.device_setup', 'observe', '--root', str(root)]
    runpy.run_module('tools.sidevision.device_setup', run_name='__main__')


async def serve(root):
    import pwd
    socket = home(root)/'control.sock'
    if socket.exists():
        if not stat.S_ISSOCK(socket.lstat().st_mode): raise ValueError('Unexpected worker socket path')
        socket.unlink()  # A stale socket owned by this singleton service, never a data file.
    task = None
    async def launch(action, version=None):
        nonlocal task
        if task and not task.done(): raise RuntimeError('업데이트 작업이 진행 중입니다.')
        command = [str(root/'venv/bin/python'), '-B', str(home(root)/'app_updater.py'), action]
        if version: command += ['--version', version]
        async def job():
            log = home(root)/('job-'+str(time.time_ns())+'.log')
            started = time.time()
            durable(home(root)/'operation.json', {'action': action, 'state': 'running', 'time': started})
            with log.open('xb') as stream:
                process = await asyncio.create_subprocess_exec(*command, stdout=stream, stderr=stream)
                rc = await process.wait()
            if rc:
                result = read_json(home(root)/'operation.json', 65536)
                if result.get('state') == 'running':
                    durable(home(root)/'operation.json', {'action': action, 'state': 'failed',
                        'error_code': 'worker_interrupted', 'error': '업데이트 작업이 중단됐습니다. 다시 시도해 주세요.',
                        'time': time.time(), 'log': log.name})
            else:
                durable(home(root)/'operation.json', {'action': action, 'state': 'complete', 'time': time.time()})
        task = asyncio.create_task(job())
    async def handle(reader, writer):
        try:
            raw = await asyncio.wait_for(reader.readline(), 5)
            if len(raw) > 4096: raise ValueError('Request too large')
            request = json.loads(raw); action = request.get('action')
            if action == 'status':
                result = status(root)
                result['updating'] = bool(result['updating'] or (task and not task.done()))
            elif action in ('check', 'update', 'rollback'):
                version = request.get('version')
                if action == 'update' and (not isinstance(version, str) or not VERSION.fullmatch(version)): raise ValueError('Invalid version')
                await launch(action, version if action == 'update' else None); result = {'accepted': True}
            else: raise ValueError('Unsupported action')
            writer.write(canonical({'ok': True, 'result': result})+b'\n')
        except Exception as error: writer.write(canonical({'ok': False, 'error': str(error)})+b'\n')
        finally:
            await writer.drain(); writer.close(); await writer.wait_closed()
    server = await asyncio.start_unix_server(handle, path=str(socket), limit=4097)
    os.chown(socket, 0, pwd.getpwnam('jetlink').pw_gid); os.chmod(socket, 0o660)
    async def periodic():
        await asyncio.sleep(10)
        while True:
            try: await launch('check')
            except RuntimeError: pass
            await asyncio.sleep(6*3600)
    periodic_task = asyncio.create_task(periodic())
    try:
        async with server: await server.serve_forever()
    finally: periodic_task.cancel()


def install(root, source, initial):
    """One-time opt-in for SSD users. No root/EFI mounts or primary service changes."""
    if os.geteuid() != 0: raise PermissionError('Run the installation with sudo')
    offroad(); root = plain(root)
    if read_json(root/'install-state.json').get('state') != 'complete': raise ValueError('Complete Sidevision installation required')
    if os.uname().machine != PLATFORM['architecture'] or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    body, _ = validate_release(read_json(initial))  # Before any device mutation.
    unit = plain(root/'systemd'/UNIT); current_unit = unit.read_bytes()
    base = home(root)
    old = plain(base/'observer.service.before').read_bytes() if base.exists() else current_unit
    expected = f'ExecStart={root}/venv/bin/python -B -m tools.sidevision.device_setup observe --root {root}'
    if expected.encode() not in old or b'User=jetlink\n' not in old: raise ValueError('Unrecognized observer unit; retained')
    new = old.decode().replace(expected, f'ExecStartPre=+{root}/venv/bin/python -B {base}/app_updater.py ensure-worker\nExecStart={root}/venv/bin/python -B {base}/app_updater.py run-observer')
    if current_unit not in (old, new.encode()): raise ValueError('Observer unit changed independently')
    if base.exists():
        if plain(base/'app_updater.py').read_bytes() != Path(source).read_bytes(): raise ValueError('Different updater already installed')
        verified_folder(root, state(root)['baseline'])
    else:
        base.mkdir(mode=0o755); (base/'releases').mkdir()
        durable(base/'app_updater.py', Path(source).read_bytes()); durable(base/'observer.service.before', old)
        baseline = base/'releases'/'baseline-installed'; baseline.mkdir()
        hashes = {}
        for p in plain(root/'tools').rglob('*'):
            if p.is_symlink(): raise ValueError('Linked baseline source')
            if not p.is_file(): continue
            name = p.relative_to(root).as_posix()
            try: code_path(name)
            except ValueError: continue
            data = p.read_bytes(); target = baseline/name; target.parent.mkdir(parents=True, exist_ok=True)
            durable(target, data); hashes[name] = digest(data)
        durable(baseline/'release.json', {'local_baseline': True, 'version': 'baseline-installed', 'hashes': hashes})
        durable(base/'selection.json', {'active': 'baseline-installed', 'baseline': 'baseline-installed', 'previous': None, 'highest_sequence': 0})
        durable(base/'update.lock', b'')
    stage(root, read_json(initial))
    durable(root/'systemd'/WORKER, worker_unit(root).encode())
    offroad(); durable(unit, new.encode()); command('systemctl', 'daemon-reload')
    try: return apply(root, archive=initial)
    except BaseException:
        # Restore the prior service definition. Original sources were never edited.
        durable(unit, current_unit); command('systemctl', 'daemon-reload')
        try: offroad(); command('systemctl', 'restart', UNIT)
        except Exception: pass
        raise


def action_error(root, action, error):
    if isinstance(error, UpdateBlocked):
        code, message = error.code, str(error)
    elif isinstance(error, (urllib.error.URLError, TimeoutError)):
        code, message = 'download_failed', '배포 서버에 연결하지 못했습니다. 인터넷 연결 후 다시 확인해 주세요.'
    elif isinstance(error, ValueError):
        code, message = 'verification_failed', '업데이트 검증에 실패했습니다. 기존 버전과 진단 기록을 보존했습니다.'
    else:
        code, message = 'application_update_failed', '인식 앱 업데이트를 완료하지 못했습니다. 업데이트 진단 기록을 확인해 주세요.'
    record = {'action': action, 'state': 'failed', 'error_code': code, 'error': message, 'time': time.time()}
    durable(home(root)/'operation.json', record)
    # Existing installed viewer versions only render check.error. Keep that
    # compatibility field precise, while the new UI uses operation.action.
    durable(home(root)/'check.json', {'checked_at': time.time(), 'action': action, 'error_code': code, 'error': message})


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['install', 'check', 'status', 'update', 'rollback', 'serve', 'ensure-worker', 'run-observer', 'run-inference'])
    p.add_argument('--root', type=Path, default=ROOT); p.add_argument('--version'); p.add_argument('--archive', type=Path)
    args = p.parse_args(); root = plain(args.root)
    if args.action == 'run-observer': run_observer(root); return
    if args.action == 'run-inference': run_inference(root); return
    if args.action == 'ensure-worker': ensure_worker(root); return
    if args.action == 'serve': asyncio.run(serve(root)); return
    try:
        if args.action == 'status': result = status(root)
        elif args.action == 'check': result = check_update(root)
        elif args.action == 'install': result = install(root, Path(__file__), args.archive)
        else: result = apply(root, args.version, args.archive, args.action == 'rollback')
    except Exception as error:
        if args.action in ('check', 'update', 'rollback'):
            action_error(root, args.action, error)
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__': main()
