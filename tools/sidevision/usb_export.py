"""Copy review packages and bounded diagnostics; preserve unrelated USB files."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from .core import immutable_digest as sha256
from .learning_events import read_event, write_json
from .rlog_capture import packages, validate_package
from .spool_lock import spool_lock
from .diagnostics import export_snapshot

_diagnostic_exports={}


def usb_volumes(tree):
    """Only filesystems below a USB transport disk, never a system mount."""
    found=[]
    def walk(node, usb=False, system=False):
        usb=usb or node.get('tran')=='usb'
        mounts=node.get('mountpoints') or []
        system=system or any(m in ('/','/boot','/boot/efi','/run/carrot-data') for m in mounts)
        children=node.get('children',[])
        if usb and not system and node.get('type') in ('part','disk') and not children and node.get('fstype') in ('vfat','exfat','ext4','ntfs','ntfs3') and not node.get('ro'):
            name=node.get('path','');uid=node.get('uuid','') or ''
            if re.fullmatch(r'/dev/[a-zA-Z0-9]+',name) and re.fullmatch(r'[a-zA-Z0-9-]{4,80}',uid):
                found.append({'device':name,'uuid':uid,'filesystem':node['fstype'],
                              'mounts':[m for m in mounts if m]})
        for child in children:walk(child,usb,system)
    # A root filesystem anywhere on a disk excludes the whole disk.
    def has_system(n):
        return any(m in ('/','/boot','/boot/efi','/run/carrot-data') for m in (n.get('mountpoints') or [])) or any(has_system(c) for c in n.get('children',[]))
    for disk in tree.get('blockdevices',[]):walk(disk,False,has_system(disk))
    return found


def safe_directory(root, parts):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError('USB mount is not a regular directory')
    current=root
    for part in parts:
        current=current/part
        if current.is_symlink():raise ValueError('USB destination contains a symlink')
        current.mkdir(exist_ok=True)
    return current


def export_to(spool, mount, device_id='jetson'):
    with spool_lock(spool,exclusive=True) as locked:
        if not locked:return {'copied':0,'destination':str(mount),'state':'waiting','reason':'로그 또는 Drive 작업이 끝나면 다시 시도합니다.'}
        return _export_locked(spool,mount,device_id)


def _export_locked(spool, mount, device_id='jetson'):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',device_id):raise ValueError('Invalid device label')
    destination=safe_directory(mount,[])
    completed=0
    for source in packages(spool):
        if source.is_symlink():continue
        digest=sha256(source)
        kind='rlogs' if source.parent.name=='rlogs' else 'event'
        # User requested the volume root, without a Sidevision subdirectory.
        target=destination/(f'sidevision-{kind}-{digest}.zip')
        if target.is_symlink():raise ValueError('USB target is a symlink')
        if target.exists():
            if sha256(target)==digest:continue
            raise ValueError('USB에 같은 이름의 손상된 파일이 있습니다. 기존 파일은 보존합니다.')
        package=validate_package(source)
        # Every supported package is <=512 MiB; explicitly guard FAT32's limit.
        if source.stat().st_size >= 4*1024**3:raise ValueError('FAT32 single-file limit exceeded')
        if shutil.disk_usage(destination).free < source.stat().st_size+64*1024**2:
            raise OSError('USB 여유 공간이 부족합니다.')
        temporary=target.with_suffix('.copying')
        # Interrupted copies stay on USB for inspection. Use a unique retry path.
        if temporary.exists() or temporary.is_symlink():temporary=destination/(target.stem+f'.{time.time_ns()}.copying')
        with source.open('rb') as src, temporary.open('xb') as dst:
            shutil.copyfileobj(src,dst,1024*1024);dst.flush();os.fsync(dst.fileno())
        if sha256(temporary)!=digest:raise ValueError('USB 복사 후 SHA256 불일치')
        temporary.rename(target)
        # Exclusive creation never follows a USB-supplied symlink or overwrites
        # another user's file (this service may mount storage as root).
        receipt=target.with_suffix('.verified.json')
        if not receipt.exists() and not receipt.is_symlink():
            with receipt.open('x',encoding='utf-8') as out:
                json.dump({'source_sha256':digest,'bytes':target.stat().st_size,
                    'copied_utc_s':time.time(),'schema':package['schema'],
                    'log_kind':package.get('log_kind','received candidate frames')},out)
                out.flush();os.fsync(out.fileno())
        completed+=1
    from .usb_retention import retire_verified
    retirement=retire_verified(spool,destination)
    return {'copied':completed,'destination':str(destination),**retirement}


def scan(spool, device_id, auto_mount=False):
    raw=subprocess.run(['lsblk','-J','-p','-o','PATH,TYPE,TRAN,FSTYPE,UUID,RO,MOUNTPOINTS'],check=True,capture_output=True,text=True,timeout=10)
    results=[]
    volumes=usb_volumes(json.loads(raw.stdout))
    for key in list(_diagnostic_exports):
        if key not in {v['uuid'] for v in volumes}:del _diagnostic_exports[key]
    for volume in volumes:
        try:
            mounts=volume['mounts']
            if not mounts and auto_mount:
                # udisks selects the actual filesystem/mountpoint; no shell and no format.
                subprocess.run(['udisksctl','mount','--block-device',volume['device'],'--options','nosuid,nodev,noexec'],
                               check=True,capture_output=True,text=True,timeout=20)
                check=subprocess.run(['findmnt','-J','-S',volume['device'],'-o','TARGET'],check=True,capture_output=True,text=True,timeout=5)
                mounts=[f['target'] for f in json.loads(check.stdout).get('filesystems',[])]
            if not mounts:raise OSError('USB가 마운트되지 않았습니다.')
            cached=_diagnostic_exports.get(volume['uuid'])
            if cached and time.monotonic()-cached[0]<60:diagnostic=cached[1]
            else:
                try:
                    machine=Path('/etc/machine-id').read_bytes()
                    import hashlib
                    diagnostic=export_snapshot(Path(spool).parent/'diagnostics',mounts[0],hashlib.sha256(machine).hexdigest()[:12])
                    _diagnostic_exports[volume['uuid']]=(time.monotonic(),diagnostic)
                except Exception as error:diagnostic={'state':'waiting','reason':str(error)[:250]}
            result=export_to(spool,mounts[0],device_id)
            results.append({'uuid':volume['uuid'],'state':'complete','diagnostics':diagnostic,**result})
        except Exception as e:
            results.append({'uuid':volume['uuid'],'state':'waiting','reason':str(e)[:300]})
    write_json(Path(spool)/'usb-status.json',{'checked_utc_s':time.time(),'volumes':results,'state':'waiting_for_usb' if not results else 'checked'})
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spool',type=Path,required=True)
    p.add_argument('--device-id',default='jetson');p.add_argument('--auto-mount',action='store_true');p.add_argument('--once',action='store_true')
    args=p.parse_args();args.spool.mkdir(parents=True,exist_ok=True)
    while True:
        try:scan(args.spool,args.device_id,args.auto_mount)
        except Exception as e:write_json(args.spool/'usb-status.json',{'state':'waiting','reason':str(e)[:300]})
        if args.once:break
        time.sleep(5)


if __name__=='__main__':main()
