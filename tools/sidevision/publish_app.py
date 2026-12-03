"""Build a signed application release from an explicitly reviewed source snapshot."""
import argparse
import base64
import gzip
import json
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from . import app_updater as app


def build(source, version, sequence, notes, validation, key_path, output):
    source, output = Path(source), Path(output)
    files = {}
    for path in source.rglob('*'):
        if path.is_symlink(): raise ValueError('Linked publication source')
        if path.is_file():
            name=path.relative_to(source).as_posix();app.code_path(name);files[name]=path.read_bytes()
    hashes={n:app.digest(data) for n,data in files.items()}
    if validation.get('tests_passed') is not True or validation.get('files') != hashes:
        raise ValueError('Validation must refer to these exact source files')
    key=serialization.load_pem_private_key(Path(key_path).read_bytes(),password=None)
    if key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()!=app.PUBLIC_KEY:
        raise ValueError('Signing key does not match installed updater')
    def sign(body):return {'body':body,'signature':base64.b64encode(key.sign(app.canonical(body))).decode()}
    release=sign({'schema':'sidevision-app-release-v1','version':version,'sequence':sequence,'platform':app.PLATFORM,
        'vehicle_control_enabled':False,'changes_models':False,'notes':notes,'validation':validation,
        'files':{n:{'data':base64.b64encode(data).decode(),'bytes':len(data),'sha256':hashes[n]} for n,data in files.items()}})
    app.validate_release(release)
    packed=gzip.compress(app.canonical(release),mtime=0)
    output.mkdir(parents=True,exist_ok=True);releases=output/'updates/releases';releases.mkdir(parents=True,exist_ok=True)
    name=version+'.json.gz'
    with (releases/name).open('xb') as f:f.write(packed)
    channel=sign({'schema':'sidevision-app-channel-v1','notes':notes[:1000],
        'release':{'version':version,'sequence':sequence,'url':app.BASE_URL+'updates/releases/'+name,
                   'bytes':len(packed),'sha256':app.digest(packed)}})
    (output/'updates/channel.json').write_bytes(app.canonical(channel))
    return {'version':version,'bytes':len(packed),'sha256':app.digest(packed),'published':False}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['source','validation','key','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--version',required=True);p.add_argument('--sequence',type=int,required=True);p.add_argument('--notes',required=True)
    a=p.parse_args();print(json.dumps(build(a.source,a.version,a.sequence,a.notes,json.loads(a.validation.read_text()),a.key,a.output)))
