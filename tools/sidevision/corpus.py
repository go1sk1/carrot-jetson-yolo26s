"""Durable cumulative training examples; latest manual labels win per source frame."""
import hashlib
import json
import shutil
import sqlite3
import time
import os
from pathlib import Path
from .core import sha256


def source_key(document):
    return hashlib.sha256(json.dumps([i['sha256'] for i in document['inputs']]).encode()).hexdigest()


class Corpus:
    def __init__(self, root):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.root/'catalog.sqlite3',timeout=30)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS sources (key TEXT PRIMARY KEY, hashes TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS samples (source TEXT, frame INTEGER, image TEXT, label TEXT, annotation TEXT,
                PRIMARY KEY(source,frame));
            CREATE TABLE IF NOT EXISTS heldout (kind TEXT, hash TEXT, PRIMARY KEY(kind,hash));
            CREATE TABLE IF NOT EXISTS revisions (id INTEGER PRIMARY KEY, created REAL, source TEXT, document TEXT, changes TEXT);
            CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY, created REAL, output TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS trained (source TEXT, frame INTEGER, image TEXT, label TEXT, PRIMARY KEY(source,frame));
            CREATE TABLE IF NOT EXISTS source_routes (source TEXT PRIMARY KEY, route TEXT NOT NULL);
        ''')

    def close(self):self.db.close()

    def object(self, path, category, suffix):
        digest=sha256(path)
        target=self.root/'objects'/category/(digest+suffix)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            # Caller holds the catalog write transaction, so concurrent imports serialize.
            pending=target.with_suffix(suffix+'.pending')
            shutil.copyfile(path,pending)
            if sha256(pending)!=digest:raise ValueError('자료 복사 중 파일이 변경되었습니다.')
            pending.replace(target)
        elif sha256(target)!=digest:raise ValueError(f'누적 보관 자료가 손상되었습니다: {target}')
        return digest

    def merge(self, train, val):
        doc=train['document'];key=source_key(doc)
        excluded=doc.get('excluded_frame_indices',[])
        frames=sorted(doc['frames'],key=lambda f:f['index'])
        if not isinstance(excluded,list) or any(type(i) is not int or i<0 for i in excluded):
            raise ValueError('제외할 프레임 목록이 잘못되었습니다.')
        if set(excluded)&{f['index'] for f in frames}:raise ValueError('동일 프레임이 포함과 제외 양쪽에 있습니다.')
        val_images={sha256(image) for image,_ in val['pairs']}
        new_images={sha256(image) for image,_ in train['pairs']}
        changes={'added':0,'updated':0,'unchanged':0,'preserved_manual':0,'excluded':0}
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            prior_hashes=set()
            for (hashes,) in self.db.execute('SELECT hashes FROM sources'):
                prior_hashes.update(json.loads(hashes))
            existing_images={r[0] for r in self.db.execute('SELECT image FROM samples')}
            held_sources={r[0] for r in self.db.execute("SELECT hash FROM heldout WHERE kind='source'")}
            held_images={r[0] for r in self.db.execute("SELECT hash FROM heldout WHERE kind='image'")}
            prior_routes={r[0] for r in self.db.execute('SELECT route FROM source_routes')}
            held_routes={r[0] for r in self.db.execute("SELECT hash FROM heldout WHERE kind='route'")}
            train_routes=train.get('route_ids',set());val_routes=val.get('route_ids',set())
            if (prior_routes|train_routes)&val_routes or train_routes&held_routes:
                raise ValueError('동일 주행의 다른 구간을 학습과 검증 양쪽에 사용할 수 없습니다.')
            if (prior_hashes|train['source_hashes'])&val['source_hashes'] or (existing_images|new_images)&val_images:
                raise ValueError('검증 자료가 과거 또는 현재 학습 자료와 겹칩니다. 별도 검증 자료를 선택하세요.')
            if train['source_hashes']&held_sources or new_images&held_images:
                raise ValueError('이 자료는 이전에 검증용으로 사용되어 학습 누적에 추가할 수 없습니다.')
            self.db.executemany('INSERT OR IGNORE INTO heldout VALUES (?,?)',
                [('source',h) for h in val['source_hashes']]+[('image',h) for h in val_images]+[('route',r) for r in val_routes])
            self.db.execute('INSERT OR IGNORE INTO sources VALUES (?,?)',(key,json.dumps(sorted(train['source_hashes']))))
            if len(train_routes)>1:raise ValueError('한 원본에 여러 주행 식별자가 있습니다.')
            for route in train_routes:self.db.execute('INSERT OR REPLACE INTO source_routes VALUES (?,?)',(key,route))
            for index in excluded:
                changes['excluded']+=self.db.execute('DELETE FROM samples WHERE source=? AND frame=?',(key,index)).rowcount
            for frame,(image,label) in zip(frames,train['pairs']):
                old=self.db.execute('SELECT image,label,annotation FROM samples WHERE source=? AND frame=?',(key,frame['index'])).fetchone()
                origin=frame.get('annotation_origin','legacy_reviewed')
                if old:
                    from .correction_store import approval
                    prior_annotation=json.loads(old[2])
                    preserve = origin=='model_unreviewed' and prior_annotation.get('annotation_origin','legacy_reviewed')!='model_unreviewed'
                    preserve |= approval(prior_annotation)=='human_confirmed' and approval(frame)=='assistant_reviewed'
                    if preserve:
                        changes['preserved_manual']+=1;continue
                image_hash=self.object(image,'images','.png');label_hash=self.object(label,'labels','.txt')
                annotation=json.dumps(frame,ensure_ascii=False,sort_keys=True)
                if old and (image_hash,label_hash,annotation)==old:
                    changes['unchanged']+=1;continue
                self.db.execute('INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?)',(key,frame['index'],image_hash,label_hash,annotation))
                changes['updated' if old else 'added']+=1
            self.db.execute('INSERT INTO revisions(created,source,document,changes) VALUES (?,?,?,?)',
                (time.time(),key,json.dumps(doc,ensure_ascii=False),json.dumps(changes)))
        return {**self.stats(), 'changes':changes}

    def stats(self):
        count,sources=self.db.execute('SELECT COUNT(*),COUNT(DISTINCT source) FROM samples').fetchone()
        revisions=self.db.execute('SELECT COUNT(*) FROM revisions').fetchone()[0]
        return {'frames':count,'sources':sources,'revisions':revisions}

    def latest_model(self):
        for (raw,) in self.db.execute('SELECT result FROM experiments ORDER BY id DESC'):
            result=json.loads(raw)
            if result.get('continuation_accepted') is False or result.get('validation_regressed') is True:
                continue
            model=Path(result['model'])
            if result.get('model_data_relative'):
                from .correction_store import plain
                relative=Path(result['model_data_relative'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Invalid model location in cumulative library')
                model=plain(self.root.parent/relative)
            if not model.is_file() or sha256(model)!=result['sha256']:
                raise ValueError('이전 학습 모델이 없거나 변경되었습니다. 모델 파일을 원래 위치에 복구하세요.')
            return {**result,'model':str(model)}
        return None

    def record_result(self, output, result, snapshot=None):
        result=dict(result)
        try:
            result['model_data_relative']=Path(result['model']).absolute().relative_to(self.root.parent).as_posix()
        except ValueError:
            pass
        with self.db:
            self.db.execute('INSERT INTO experiments(created,output,result) VALUES (?,?,?)',
                (time.time(),str(output),json.dumps(result,ensure_ascii=False)))
            if snapshot is not None and result.get('continuation_accepted', True) and not result.get('validation_regressed', False):
                self.db.executemany('INSERT OR REPLACE INTO trained VALUES (?,?,?,?)',snapshot['sample_keys'])

    def snapshot(self, pending_only=False):
        # One read transaction produces an immutable membership list for this job.
        with self.db:
            self.db.execute('BEGIN')
            rows=list(self.db.execute('SELECT source,frame,image,label,annotation FROM samples ORDER BY source,frame'))
            hashes={key:json.loads(values) for key,values in self.db.execute('SELECT key,hashes FROM sources')}
            trained={(s,f):(i,l) for s,f,i,l in self.db.execute('SELECT source,frame,image,label FROM trained')}
            routes=dict(self.db.execute('SELECT source,route FROM source_routes'))
        if pending_only:
            rows=[r for r in rows if trained.get((r[0],r[1]))!=(r[2],r[3])]
        pairs=[];frames=[];names=[];source_hashes=set()
        for source,index,image,label,annotation in rows:
            image_path=self.root/'objects/images'/(image+'.png');label_path=self.root/'objects/labels'/(label+'.txt')
            if sha256(image_path)!=image or sha256(label_path)!=label:raise ValueError('누적 보관 파일의 해시가 일치하지 않습니다.')
            pairs.append((image_path,label_path));frames.append(json.loads(annotation))
            names.append(f'{source}_{index:08d}')
            source_hashes.update(hashes[source])
        if not pending_only and (not frames or not any(f['boxes'] for f in frames)):raise ValueError('누적 학습 자료에 물체 정답이 없습니다.')
        return {'directory':self.root,'pairs':pairs,'names':names,'document':{'frames':frames},'source_hashes':source_hashes,
                'route_ids':{routes[s] for s,_,_,_,_ in rows if s in routes},
                'sample_keys':[(s,f,i,l) for s,f,i,l,_ in rows]}


class TrainingLease:
    """Serialize model lineage across editor windows; released on process exit."""
    def __init__(self, root):
        root=Path(root);root.mkdir(parents=True,exist_ok=True)
        self.file=(root/'training.lock').open('a+b')
        if self.file.tell()==0:self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.file.close();raise RuntimeError('이 보관함의 다른 학습이 진행 중입니다. 완료 후 다시 실행하세요.')

    def close(self):
        self.file.close()
