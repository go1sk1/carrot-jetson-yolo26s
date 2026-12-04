"""Private, durable correction history shared by review, sync and training.

No model activation and no public upload. Original reviewer provenance is retained.
"""
import argparse
import copy
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import sys
import time
import uuid
import zipfile

SCHEMA = 'sidevision-corrections-v1'
JETSON_ROOT = Path('/run/carrot-data/sidevision-learning')
MAX_BYTES = 512 << 20


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plain(path):
    path = Path(path).absolute()
    if path.drive.lower() == 'd:':
        raise ValueError('D drive is excluded')
    for item in [path, *path.parents]:
        if item.exists() or item.is_symlink():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Linked correction path')
    return path


def data_root():
    explicit = os.environ.get('SIDEVISION_DATA_ROOT')
    if explicit:
        return plain(explicit)
    if os.name != 'nt' and JETSON_ROOT.is_dir():
        selection = JETSON_ROOT/'app-updater/selection.json'
        if selection.is_file():
            state = json.loads(selection.read_text())
            if state.get('transaction'):
                raise RuntimeError('Application update recovery is pending; corrections remain preserved')
            version = state['active']
            if not isinstance(version,str) or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in version):
                raise ValueError('Invalid active application version')
            return plain(JETSON_ROOT/'app-updater/releases'/version/'sidevision-data')
        return plain(JETSON_ROOT/'sidevision-data')
    return plain(Path(__file__).resolve().parents[2] / 'sidevision-data')


def corpus_path(config=None):
    value = (config or {}).get('corpus_root')
    if not value:
        return data_root() / 'training-library'
    path = plain(value)
    # Older editors saved a path inside a replaceable application release.
    if os.name != 'nt' and JETSON_ROOT.is_dir() and JETSON_ROOT in path.parents:
        if path.parts[-2:] == ('sidevision-data', 'training-library'):
            return data_root() / 'training-library'
    return path


@contextmanager
def program_data_lease():
    """Block application swaps while corrections or training are using their data."""
    lock = JETSON_ROOT/'app-updater/update.lock'
    if os.name == 'nt' or not lock.is_file():
        yield
        return
    import fcntl
    with plain(lock).open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(stream, fcntl.LOCK_UN)


def approval(frame):
    origin = frame.get('annotation_origin', '')
    if frame.get('reviewed') is True and (frame.get('inclusion_explicit') is True or origin in ('user_edited', 'user_track_propagated')):
        return 'human_confirmed'
    if (not frame.get('reviewed') and origin in ('assistant_pre_review', 'assistant_secondpass')
            and frame.get('assistant_review_status') == 'corrections_complete'
            and frame.get('requires_user_review') is False
            and (frame.get('ai_changes') or frame.get('secondpass_changes'))):
        return 'assistant_reviewed'
    return None


def durable(path, data):
    path = plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    with pending.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    if os.name != 'nt':
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)


def valid_frame(frame):
    from .dataset import validate_annotations
    geometric = copy.deepcopy(frame)
    geometric['reviewed'] = True  # Geometry check only; stored provenance is untouched.
    validate_annotations({'schema': 'sidevision-annotations-v1', 'frames': [geometric]})


class Store:
    def __init__(self, root=None):
        self.root = plain(root or data_root() / 'corrections')
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(plain(self.root / 'catalog.sqlite3'), timeout=30)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS sources (
              id TEXT PRIMARY KEY, producer TEXT, revision INTEGER, fingerprint TEXT,
              document TEXT, assets TEXT, route TEXT, role TEXT, updated REAL);
            CREATE TABLE IF NOT EXISTS revisions (
              id INTEGER PRIMARY KEY, source TEXT, producer TEXT, revision INTEGER,
              fingerprint TEXT, document TEXT, assets TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS receipts (sha TEXT PRIMARY KEY, result TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        ''')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO settings VALUES (?,?)', ('store_id', uuid.uuid4().hex))

    def close(self):
        self.db.close()

    def object_path(self, sha, suffix):
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha) or suffix not in ('.jpg', '.png'):
            raise ValueError('Invalid image identity')
        return plain(self.root / 'objects' / (sha + suffix))

    def import_bundle(self, archive):
        archive = plain(archive)
        if archive.stat().st_size > MAX_BYTES:
            raise ValueError('Oversized correction archive')
        archive_sha = digest(archive.read_bytes())
        previous = self.db.execute('SELECT result FROM receipts WHERE sha=?', (archive_sha,)).fetchone()
        if previous:
            return {**json.loads(previous[0]), 'already_received': True, 'summary': self.summary()}
        with zipfile.ZipFile(archive) as z:
            entries = z.infolist()
            if len(entries) > 20000 or len({e.filename for e in entries}) != len(entries) or sum(e.file_size for e in entries) > MAX_BYTES:
                raise ValueError('Oversized or duplicate archive members')
            for e in entries:
                p = PurePosixPath(e.filename)
                if p.is_absolute() or '..' in p.parts or '\\' in e.filename or ':' in e.filename or e.is_dir() or stat.S_ISLNK(e.external_attr >> 16) or e.flag_bits & 1:
                    raise ValueError('Unsafe correction archive member')
            if z.getinfo('manifest.json').file_size > 32 << 20:
                raise ValueError('Oversized correction manifest')
            manifest = json.loads(z.read('manifest.json'))
            if manifest.get('schema') != SCHEMA or manifest.get('control_enabled') is not False or manifest.get('private') is not True:
                raise ValueError('Unsupported correction bundle')
            producer = manifest['producer']
            if not isinstance(producer, str) or not 1 <= len(producer) <= 128:
                raise ValueError('Invalid producer')
            images = {}
            for entry in manifest['blobs']:
                target = self.object_path(entry['sha256'], entry['suffix'])
                name = 'images/' + target.name
                data = z.read(name)
                if len(data) != entry['bytes'] or digest(data) != entry['sha256'] or len(data) > 16 << 20:
                    raise ValueError('Correction image hash/size mismatch')
                images[entry['sha256']] = (target, data)
            expected = {'manifest.json', *('images/' + p.name for p, _ in images.values())}
            if {e.filename for e in entries} != expected:
                raise ValueError('Unexpected correction bundle content')
            seen_sources = set()
            for item in manifest['sources']:
                sid, doc, assets = item['id'], item['document'], item['assets']
                if not isinstance(sid, str) or len(sid) != 64 or any(c not in '0123456789abcdef' for c in sid) or sid in seen_sources:
                    raise ValueError('Invalid or duplicate source identity')
                seen_sources.add(sid)
                if type(item['revision']) is not int or item['revision'] < 0 or item['role'] not in ('train', 'heldout'):
                    raise ValueError('Invalid revision or partition')
                if doc.get('schema') != 'sidevision-annotations-v1' or not doc.get('inputs') or not doc.get('source_identity'):
                    raise ValueError('Incomplete source document')
                indices = set()
                for frame in doc.get('frames', []):
                    valid_frame(frame)
                    index = frame['index']
                    if index in indices: raise ValueError('Duplicate frame index')
                    indices.add(index)
                    a = assets[str(index)]
                    image = self.object_path(a['sha256'], a['suffix'])
                    if a['sha256'] not in images:
                        if not image.is_file() or digest(image.read_bytes()) != a['sha256']:
                            raise ValueError('Missing correction image: ' + a['sha256'])
                    if index >= len(doc['inputs']) or doc['inputs'][index]['sha256'] != a['sha256']:
                        raise ValueError('Image does not match original annotation inputs')
                if set(assets) != {str(i) for i in indices}:
                    raise ValueError('Unexpected frame assets')
        counts = {'added_sources': 0, 'updated_sources': 0, 'unchanged_sources': 0, 'preserved_human_frames': 0}
        # Every member was verified before durable data or catalog changes.
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            for item in manifest['sources']:
                old = self.db.execute('SELECT producer,revision,fingerprint,document,role FROM sources WHERE id=?', (item['id'],)).fetchone()
                raw = canonical(item['document']).decode()
                fingerprint = digest(canonical({'document': item['document'], 'assets': item['assets'], 'role': item['role']}))
                if old and old[0] != producer:
                    raise ValueError('Source is owned by another producer')
                if old and item['revision'] < old[1]:
                    raise ValueError('Stale correction revision')
                if old and item['revision'] == old[1] and fingerprint != old[2]:
                    raise ValueError('Conflicting correction revision')
                if old and fingerprint == old[2]:
                    counts['unchanged_sources'] += 1
                    continue
                effective = copy.deepcopy(item['document'])
                if old:
                    prior = {f['index']: f for f in json.loads(old[3])['frames']}
                    for n, frame in enumerate(effective['frames']):
                        before = prior.get(frame['index'])
                        if before and approval(before) == 'human_confirmed' and approval(frame) == 'assistant_reviewed':
                            effective['frames'][n] = before
                            counts['preserved_human_frames'] += 1
                role = 'heldout' if item['role'] == 'heldout' or old and old[4] == 'heldout' else 'train'
                for a in item['assets'].values():
                    if a['sha256'] in images:
                        target, data = images[a['sha256']]
                        if target.exists():
                            if digest(target.read_bytes()) != a['sha256']: raise ValueError('Stored image changed')
                        else: durable(target, data)
                assets = canonical(item['assets']).decode()
                self.db.execute('INSERT INTO revisions(source,producer,revision,fingerprint,document,assets,created) VALUES (?,?,?,?,?,?,?)',
                                (item['id'], producer, item['revision'], fingerprint, raw, assets, time.time()))
                self.db.execute('INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                                (item['id'], producer, item['revision'], fingerprint, canonical(effective).decode(), assets,
                                 item.get('route') or effective.get('route_id') or '', role, time.time()))
                counts['updated_sources' if old else 'added_sources'] += 1
            result = {'schema': SCHEMA, 'archive_sha256': archive_sha, 'changes': counts, 'store': str(self.root), 'model_applied': False}
            self.db.execute('INSERT INTO receipts VALUES (?,?,?)', (archive_sha, canonical(result).decode(), time.time()))
        return {**result, 'summary': self.summary()}

    def rows(self):
        for sid, revision, fingerprint, doc, assets, route, role in self.db.execute('SELECT id,revision,fingerprint,document,assets,route,role FROM sources ORDER BY id'):
            yield {'id': sid, 'revision': revision, 'fingerprint': fingerprint, 'document': json.loads(doc),
                   'assets': json.loads(assets), 'route': route, 'role': role}

    def summary(self):
        result = {'sources': 0, 'stored_frames': 0, 'human_confirmed': 0, 'assistant_reviewed': 0,
                  'unconfirmed': 0, 'eligible_train_frames': 0, 'heldout_approved_frames': 0, 'partial_empty_deferred': 0}
        for row in self.rows():
            result['sources'] += 1
            for frame in row['document']['frames']:
                result['stored_frames'] += 1
                kind = approval(frame)
                result[kind or 'unconfirmed'] += 1
                if not kind: continue
                if row['role'] == 'heldout': result['heldout_approved_frames'] += 1
                elif not frame['boxes'] and frame.get('annotation_completeness') != 'complete': result['partial_empty_deferred'] += 1
                else: result['eligible_train_frames'] += 1
        result['revisions'] = self.db.execute('SELECT COUNT(*) FROM revisions').fetchone()[0]
        result['automatic_training_input'] = True
        result['automatic_model_deployment'] = False
        return result

    def replay_into(self, library, validation):
        """Refresh the existing cumulative Corpus before its pending-only snapshot."""
        from .dataset import yolo_labels
        from .corpus import source_key
        import cv2
        rows = list(self.rows())
        store_id = self.db.execute("SELECT value FROM settings WHERE key='store_id'").fetchone()[0]
        with library.db:
            library.db.execute('CREATE TABLE IF NOT EXISTS correction_imports(store TEXT, source TEXT, fingerprint TEXT, PRIMARY KEY(store,source))')
            for row in rows:
                if row['role'] != 'heldout': continue
                hashes = [i['sha256'] for i in row['document']['inputs']]
                occupied = library.db.execute('SELECT key,hashes FROM sources').fetchall()
                if any(set(json.loads(h)) & set(hashes) for _, h in occupied):
                    raise ValueError('Held-out corrections overlap an existing training source')
                values = [('source', h) for h in hashes] + ([('route', row['route'])] if row['route'] else [])
                library.db.executemany('INSERT OR IGNORE INTO heldout VALUES (?,?)', values)
        result = {'sources_imported': 0, 'frames_available': 0, 'sources_unchanged': 0}
        for row in rows:
            if row['role'] != 'train': continue
            done = library.db.execute('SELECT fingerprint FROM correction_imports WHERE store=? AND source=?', (store_id, row['id'])).fetchone()
            if done and done[0] == row['fingerprint']:
                result['sources_unchanged'] += 1
                continue
            document = copy.deepcopy(row['document'])
            approved = [f for f in document['frames'] if approval(f) and (f['boxes'] or f.get('annotation_completeness') == 'complete')]
            selected = {f['index'] for f in approved}
            old_indices = {r[0] for r in library.db.execute('SELECT frame FROM samples WHERE source=?', (source_key(document),))}
            document['excluded_frame_indices'] = sorted((old_indices | {f['index'] for f in document['frames']}) - selected)
            document['frames'] = sorted(approved, key=lambda f: f['index'])
            document['route_id'] = row['route']
            staging = plain(library.root / ('correction-import-' + uuid.uuid4().hex))
            staging.mkdir()
            created, pairs = [], []
            try:
                for frame in document['frames']:
                    a = row['assets'][str(frame['index'])]
                    image = self.object_path(a['sha256'], a['suffix'])
                    if digest(image.read_bytes()) != a['sha256']: raise ValueError('Stored correction image changed')
                    target, label = staging / f"{frame['index']}.png", staging / f"{frame['index']}.txt"
                    im = cv2.imread(str(image))
                    if im is None or im.shape[:2] != (frame['height'], frame['width']):
                        raise ValueError('Stored image dimensions differ')
                    if not cv2.imwrite(str(target), im): raise OSError('Correction image conversion failed')
                    created.append(target)
                    label.write_text(yolo_labels(frame), encoding='utf-8'); created.append(label)
                    pairs.append((target, label))
                train = {'document': document, 'pairs': pairs, 'source_hashes': {i['sha256'] for i in document['inputs']},
                         'route_ids': {row['route']} if row['route'] else set()}
                library.merge(train, validation)
                with library.db:
                    library.db.execute('INSERT OR REPLACE INTO correction_imports VALUES (?,?,?)', (store_id, row['id'], row['fingerprint']))
                result['sources_imported'] += 1
                result['frames_available'] += len(pairs)
            finally:
                for item in created:
                    plain(item)
                    if item.stat().st_nlink != 1: raise ValueError('Unexpected import staging hard link')
                    item.unlink()
                staging.rmdir()
        return result

    def check_training_input(self, train):
        """Do not let an older exported dataset undo the latest synced correction."""
        from .corpus import source_key
        key = source_key(train['document'])
        for row in self.rows():
            if source_key(row['document']) != key: continue
            if row['role'] == 'heldout':
                raise ValueError('This source is reserved for validation, not training')
            latest = {f['index']: f for f in row['document']['frames']}
            for frame in train['document']['frames']:
                current = latest.get(frame['index'])
                if not current or not approval(current) or frame['boxes'] != current['boxes']:
                    raise ValueError('Selected export differs from the latest saved correction; sync the current review first')


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('receive', 'receive-stdin', 'status', 'prepare'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    store = Store(args.root)
    try:
        if args.command == 'receive-stdin':
            data = sys.stdin.buffer.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES or digest(data) != args.sha256:
                raise ValueError('Received archive checksum/size mismatch')
            archive = plain(store.root/'received'/(args.sha256+'.zip'))
            if archive.exists():
                if digest(archive.read_bytes()) != args.sha256: raise ValueError('Receipt archive changed')
            else: durable(archive, data)
            result = store.import_bundle(archive)
        elif args.command == 'receive': result = store.import_bundle(args.archive)
        elif args.command == 'prepare':
            from .corpus import Corpus, TrainingLease
            root = corpus_path()
            lease = TrainingLease(root)
            library = Corpus(root)
            try:
                result = store.replay_into(library, {'pairs': [], 'source_hashes': set(), 'route_ids': set()})
                result['corpus'] = library.stats()
                result['next_training_frames'] = len(library.snapshot(pending_only=True)['pairs'])
                result['trained_frames'] = library.db.execute('SELECT COUNT(*) FROM trained').fetchone()[0]
                result['model_applied'] = False
            finally: library.close(); lease.close()
        else: result = store.summary()
        print(json.dumps(result, ensure_ascii=True))
    finally: store.close()


def main():
    with program_data_lease():
        _main()


if __name__ == '__main__':
    main()
