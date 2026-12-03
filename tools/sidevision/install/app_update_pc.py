"""Windows SSH helper for the owner's already registered installation key."""
import argparse,base64,ipaddress,json,os,subprocess,zlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ip');p.add_argument('--key',type=Path);p.add_argument('--known-hosts',type=Path)
    p.add_argument('--check-only',action='store_true');args=p.parse_args()
    ip=str(ipaddress.IPv4Address(args.ip or input('젯슨 IP 주소: ').strip()))
    directory=Path(os.environ.get('LOCALAPPDATA',''))/'CarrotSidevisionSSD/device'
    key=args.key or directory/'pc-key';known=args.known_hosts or directory/'known_hosts'
    if not key.is_file():
        key=Path(input('이 젯슨에 등록된 본인의 SSH 개인키 파일 경로: ').strip().strip('"'))
    if not key.is_file():raise FileNotFoundError('등록된 SSH 키가 필요합니다.')
    known.parent.mkdir(parents=True,exist_ok=True)
    options=['ssh.exe','-F','none','-T','-x','-i',str(key),'-o','IdentitiesOnly=yes','-o','PasswordAuthentication=no',
        '-o','ClearAllForwardings=yes','-o','UpdateHostKeys=no','-o','ConnectTimeout=8',
        '-o','StrictHostKeyChecking=ask','-o','UserKnownHostsFile='+str(known)]
    target='jetlink@'+ip
    # A first host-key prompt is handled interactively by OpenSSH, before stdin
    # is used for the installer. Existing host identities are never discarded.
    subprocess.run(options+[target,'test -f /etc/carrot-jetlink-image.json && hostname'],check=True)
    support=Path(__file__).parent
    if args.check_only:
        command='sudo -n /run/carrot-data/sidevision-learning/venv/bin/python -B /run/carrot-data/sidevision-learning/app-updater/app_updater.py status'
        subprocess.run(options+['-o','BatchMode=yes',target,command],check=True);return
    files={n:base64.b64encode((support/n).read_bytes()).decode() for n in ['app_updater.py','initial-release.json.gz']}
    payload=base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
    remote='payload='+repr(payload)+'\n'+r'''
import base64,json,pathlib,types,zlib
files=json.loads(zlib.decompress(base64.b64decode(payload)))
source=base64.b64decode(files['app_updater.py']);module=types.ModuleType('setup_updater')
exec(compile(source,'app_updater.py','exec'),module.__dict__)
release=module.decode_release(base64.b64decode(files['initial-release.json.gz']));module.validate_release(release)
module.offroad();root=module.ROOT
location=module.plain(root/'installation'/('app-update-pc-setup-'+module.digest(source)[:12]));location.mkdir(parents=True,exist_ok=True)
for name,data in [('app_updater.py',source),('initial-release.json',module.canonical(release))]:
    path=module.plain(location/name)
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError('기존 준비 파일과 다릅니다. 원본을 보존하고 중단합니다.')
    else:module.durable(path,data)
print(json.dumps(module.install(root,location/'app_updater.py',location/'initial-release.json'),ensure_ascii=False))
'''
    subprocess.run(options+['-o','BatchMode=yes',target,'sudo -n /run/carrot-data/sidevision-learning/venv/bin/python -B -'],
                   input=remote,text=True,encoding='utf-8',check=True)
    print('완료. 휴대폰에서 http://'+ip+':8787/ 을 새로고침하세요.')


if __name__=='__main__':main()
