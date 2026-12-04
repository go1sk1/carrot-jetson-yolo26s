"""Opt-in PC-to-own-Jetson correction sync. Never publishes user data or trains a model."""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import zipfile

from .correction_store import Store, SCHEMA, MAX_BYTES, canonical, digest, durable, plain


def build_bundle(config, state):
    sources, blobs = [], {}
    acknowledged = state.get('acknowledged', {})
    known = set(state.get('known_assets', []))
    fingerprints = {}
    for filename in config['review_indices']:
        index = json.loads(plain(filename).read_text(encoding='utf-8-sig'))
        for row in index:
            directory = plain(row['path'])
            database = plain(directory/'annotations-autosave.sqlite3')
            if not database.is_file(): continue
            with sqlite3.connect(database.as_uri()+'?mode=ro', uri=True, timeout=10) as connection:
                saved = connection.execute('SELECT revision,document FROM draft WHERE id=1').fetchone()
            if not saved: continue
            revision, raw = saved
            document = json.loads(raw)
            # Navigation-only autosaves do not create another training revision.
            document.pop('last_viewed_index', None)
            assets = {}
            for frame in document.get('frames', []):
                source = document['inputs'][frame['index']]
                if Path(source['name']).name != source['name']:
                    raise ValueError('Unexpected input image path')
                image = plain(directory/'images'/source['name'])
                suffix = image.suffix.lower()
                if suffix not in ('.jpg', '.png'): raise ValueError('Unsupported correction image')
                assets[str(frame['index'])] = {'sha256': source['sha256'], 'suffix': suffix}
            role = 'heldout' if row.get('route') in config.get('heldout_routes', []) or row['id'] in config.get('heldout_sources', []) else 'train'
            fingerprint = digest(canonical({'document': document, 'assets': assets, 'role': role}))
            fingerprints[row['id']] = fingerprint
            if acknowledged.get(row['id']) == fingerprint: continue
            for frame in document.get('frames', []):
                a = assets[str(frame['index'])]
                if a['sha256'] in known or a['sha256'] in blobs: continue
                image = plain(directory/'images'/document['inputs'][frame['index']]['name'])
                data = image.read_bytes()
                if digest(data) != a['sha256']: raise ValueError('Original image changed')
                blobs[a['sha256']] = (a['suffix'], data)
            sources.append({'id': row['id'], 'revision': revision, 'document': document, 'assets': assets,
                            'route': row.get('route') or document.get('route_id') or '', 'role': role})
    if not sources: return None
    manifest = {'schema': SCHEMA, 'producer': config['producer'], 'private': True, 'control_enabled': False,
                'sources': sources, 'blobs': [{'sha256': sha, 'suffix': suffix, 'bytes': len(data)} for sha, (suffix, data) in sorted(blobs.items())]}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json', canonical(manifest))
        for sha, (suffix, data) in sorted(blobs.items()): archive.writestr('images/'+sha+suffix, data)
    packed = buffer.getvalue()
    if len(packed) > MAX_BYTES: raise ValueError('Correction transfer exceeds supported size')
    return packed, {s['id']: fingerprints[s['id']] for s in sources}, set(blobs), len(sources)


def send(config, packed):
    remote = config['remote']
    host = remote['host']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', host): raise ValueError('Invalid configured Jetson host')
    for key in ('python', 'receiver'):
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+', remote[key]) or '..' in remote[key].split('/'):
            raise ValueError('Invalid configured Jetson path')
    command = [remote['python'], '-B', remote['receiver'], 'receive-stdin', '--sha256', digest(packed)]
    args = ['ssh', '-T', '-i', str(plain(remote['identity_file'])), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6',
            '-o', 'StrictHostKeyChecking=yes', '-o', 'UserKnownHostsFile='+str(plain(remote['known_hosts'])),
            host, shlex.join(command)]
    process = subprocess.run(args, input=packed, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if process.returncode:
        raise RuntimeError('Jetson sync failed: '+process.stderr.decode('utf-8', errors='replace')[-1800:])
    result = json.loads(process.stdout.decode('utf-8'))
    if result.get('archive_sha256') != digest(packed): raise ValueError('Jetson acknowledgement differs')
    return result


def run_once(config_path):
    config = json.loads(plain(config_path).read_text(encoding='utf-8-sig'))
    if config.get('enabled') is not True: return {'state': 'disabled'}
    state_path = plain(config['state'])
    state_path.parent.mkdir(parents=True, exist_ok=True)
    from .corpus import TrainingLease
    lease = TrainingLease(state_path.parent/'sync-lease')
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    try:
        built = build_bundle(config, state)
        if built is None:
            state.update(state='up_to_date', checked_utc=datetime.now(timezone.utc).isoformat())
            durable(state_path, canonical(state))
            return {'state': state['state'], 'summary': state.get('summary')}
        packed, acknowledged, assets, count = built
        archive = plain(state_path.parent/'bundles'/(digest(packed)+'.zip'))
        if not archive.exists(): durable(archive, packed)
        local = Store(config['local_store'])
        try: local.import_bundle(archive)
        finally: local.close()
        result = send(config, packed)
        state.update(state='synced', last_success_utc=datetime.now(timezone.utc).isoformat(),
                     acknowledged={**state.get('acknowledged', {}), **acknowledged},
                     known_assets=sorted(set(state.get('known_assets', [])) | assets),
                     last_archive_sha256=digest(packed), summary=result['summary'], sources_sent=count)
        state.pop('error', None)
        durable(state_path, canonical(state))
        return {'state': 'synced', 'sources_sent': count, 'summary': result['summary'], 'model_applied': False}
    except Exception as exc:
        state.update(state='pending_retry', error=str(exc), checked_utc=datetime.now(timezone.utc).isoformat())
        # If one side was restored/reset, resend the image objects next time.
        if 'Missing correction image' in str(exc): state['known_assets'] = []
        durable(state_path, canonical(state))
        raise
    finally: lease.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    result = run_once(args.config)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__': main()
