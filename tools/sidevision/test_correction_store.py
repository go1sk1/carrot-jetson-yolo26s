"""Correction lifecycle integration fixtures remain in the recorded task test root."""
import copy
import io
import json
import os
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile
import cv2
import numpy as np

from .correction_store import Store, approval, canonical, digest
from .correction_sync import build_bundle, run_once
from .corpus import Corpus


class CorrectionStoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ['SIDEVISION_TEST_ROOT'])/self._testMethodName
        self.root.mkdir(parents=True, exist_ok=False)
        self.rows = []
        self.index = self.root/'review-index.json'
        self.config = {'enabled': True, 'producer': 'fixture-pc', 'review_indices': [str(self.index)],
                       'heldout_routes': ['heldout-drive'], 'local_store': str(self.root/'local'),
                       'state': str(self.root/'sync/state.json'), 'remote': {}}
        self.source('train', [self.frame('human'), self.frame('assistant'), self.frame('unconfirmed'), self.frame('empty')])
        self.source('heldout-drive', [self.frame('human')])
        self.index.write_text(json.dumps(self.rows), encoding='utf-8')

    def frame(self, kind):
        frame = {'width': 64, 'height': 48, 'source_time_s': 0, 'boxes': [{'class_id':2,'box':[5,7,40,40]}],
                 'reviewed':kind in ('human','empty'), 'inclusion_explicit':True, 'annotation_origin':'user_edited'}
        if kind == 'assistant':
            frame.update(annotation_origin='assistant_secondpass', assistant_review_status='corrections_complete',
                         requires_user_review=False, secondpass_changes=[{'action':'class'}])
        if kind == 'unconfirmed': frame.update(annotation_origin='model_unreviewed', inclusion_explicit=False)
        if kind == 'empty': frame['boxes']=[]
        return frame

    def source(self, route, frames):
        sid=digest(route.encode());directory=self.root/sid;images=directory/'images';images.mkdir(parents=True)
        inputs=[]
        for i,f in enumerate(frames):
            f['index']=i
            p=images/f'{i:06d}.jpg'
            im=np.empty((48,64,3),dtype=np.uint8);im[:]=(30+i*40,50+len(self.rows)*100,70)
            assert cv2.imwrite(str(p),im)
            inputs.append({'name':p.name,'sha256':digest(p.read_bytes())})
        doc={'schema':'sidevision-annotations-v1','source_identity':digest(canonical(inputs)), 'source_name':route,
             'inputs':inputs,'route_id':route,'source_fps':5,'frames':frames}
        with sqlite3.connect(directory/'annotations-autosave.sqlite3') as c:
            c.execute('CREATE TABLE draft(id INTEGER PRIMARY KEY, revision INTEGER, document TEXT)')
            c.execute('INSERT INTO draft VALUES(1,1,?)',(json.dumps(doc),))
        self.rows.append({'id':sid,'path':str(directory),'route':route})

    def change(self, row, callback):
        with sqlite3.connect(Path(row['path'])/'annotations-autosave.sqlite3') as c:
            revision,raw=c.execute('SELECT revision,document FROM draft WHERE id=1').fetchone()
            doc=json.loads(raw);callback(doc)
            c.execute('UPDATE draft SET revision=?,document=? WHERE id=1',(revision+1,json.dumps(doc)))

    def bundle(self, state=None):
        packed,ack,assets,count=build_bundle(self.config,state or {})
        p=self.root/(digest(packed)+'.zip');p.write_bytes(packed)
        return p,{'acknowledged':ack,'known_assets':list(assets)},count

    def test_store_reopen_dedup_pending_changes_and_holdout(self):
        path,state,count=self.bundle();self.assertEqual(count,2)
        store=Store(self.root/'remote')
        first=store.import_bundle(path)
        self.assertEqual(first['summary']['human_confirmed'],3)
        self.assertEqual(first['summary']['assistant_reviewed'],1)
        self.assertEqual(first['summary']['unconfirmed'],1)
        self.assertEqual(first['summary']['eligible_train_frames'],2)
        self.assertEqual(first['summary']['heldout_approved_frames'],1)
        self.assertEqual(first['summary']['partial_empty_deferred'],1)
        self.assertTrue(store.import_bundle(path)['already_received'])
        store.close();store=Store(self.root/'remote')
        library=Corpus(self.root/'library')
        val={'pairs':[],'source_hashes':set(),'route_ids':set()}
        try:
            store.replay_into(library,val)
            snapshot=library.snapshot(pending_only=True)
            self.assertEqual(len(snapshot['pairs']),2)
            self.assertEqual(sum(approval(f)=='assistant_reviewed' for f in snapshot['document']['frames']),1)
            self.assertEqual(library.db.execute('SELECT count(*) FROM trained').fetchone()[0],0)
            store.replay_into(library,val)
            self.assertEqual(library.stats()['frames'],2)
            model=self.root/'rejected.pt';model.write_bytes(b'fixture')
            library.record_result(self.root,{'model':str(model),'sha256':digest(model.read_bytes()),'continuation_accepted':False},snapshot)
            self.assertEqual(len(library.snapshot(pending_only=True)['pairs']),2)
            library.record_result(self.root,{'model':str(model),'sha256':digest(model.read_bytes()),'continuation_accepted':True},snapshot)
            self.assertEqual(len(library.snapshot(pending_only=True)['pairs']),0)
            self.change(self.rows[0],lambda d:d['frames'][0]['boxes'][0].update(class_id=7))
            changed,new_state,count=self.bundle(state)
            self.assertEqual(count,1)
            with zipfile.ZipFile(changed) as z:self.assertEqual(json.loads(z.read('manifest.json'))['blobs'],[])
            store.import_bundle(changed);store.replay_into(library,val)
            pending=library.snapshot(pending_only=True)
            self.assertEqual(len(pending['pairs']),1)
            self.assertEqual(pending['document']['frames'][0]['boxes'][0]['class_id'],7)
            self.assertTrue(store.import_bundle(path)['already_received'])
            self.assertEqual(next(r for r in store.rows() if r['role']=='train')['document']['frames'][0]['boxes'][0]['class_id'],7)
        finally:library.close();store.close()

    def test_human_priority_holdout_sticky_and_stale_export(self):
        path,state,_=self.bundle();store=Store(self.root/'remote');store.import_bundle(path)
        try:
            def ai(d):
                d['frames'][0].update(self.frame('assistant'));d['frames'][0]['index']=0
                d['frames'][0]['boxes'][0]['class_id']=7
            self.change(self.rows[0],ai)
            changed,_,_=self.bundle(state)
            result=store.import_bundle(changed)
            self.assertEqual(result['changes']['preserved_human_frames'],1)
            row=next(r for r in store.rows() if r['role']=='train')
            self.assertEqual(approval(row['document']['frames'][0]),'human_confirmed')
            stale=copy.deepcopy(row['document']);stale['frames'][0]['boxes'][0]['class_id']=7
            with self.assertRaises(ValueError):store.check_training_input({'document':stale})
            self.config['heldout_routes']=[]
            self.change(self.rows[1],lambda d:d.update(note='still held out'))
            changed,_,_=self.bundle()
            store.import_bundle(changed)
            self.assertEqual(next(r for r in store.rows() if r['route']=='heldout-drive')['role'],'heldout')
        finally:store.close()

    def test_accepted_model_continues_after_program_data_moves(self):
        original=self.root/'version1/sidevision-data';original.mkdir(parents=True)
        model=original/'models/accepted.pt';model.parent.mkdir();model.write_bytes(b'accepted fixture model')
        library=Corpus(original/'training-library')
        library.record_result(model.parent,{'model':str(model),'sha256':digest(model.read_bytes()),'continuation_accepted':True})
        library.close()
        target=self.root/'version2/sidevision-data';target.parent.mkdir();original.rename(target)
        library=Corpus(target/'training-library')
        try:self.assertEqual(Path(library.latest_model()['model']),target/'models/accepted.pt')
        finally:library.close()

    def test_no_public_upload_and_offline_retry_keeps_local_corrections(self):
        config=self.root/'config.json';config.write_text(json.dumps(self.config),encoding='utf-8')
        with patch('tools.sidevision.correction_sync.send',side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):run_once(config)
        state=json.loads(Path(self.config['state']).read_text())
        self.assertEqual(state['state'],'pending_retry')
        self.assertNotIn('acknowledged',state)
        local=Store(self.config['local_store'])
        self.assertEqual(local.summary()['stored_frames'],5);local.close()
        remote=Store(self.root/'remote')
        def receive(_,packed):
            p=self.root/'wire.zip';p.write_bytes(packed);return remote.import_bundle(p)
        try:
            with patch('tools.sidevision.correction_sync.send',side_effect=receive):result=run_once(config)
            self.assertEqual(result['state'],'synced')
            with patch('tools.sidevision.correction_sync.send',side_effect=AssertionError('No retransmission')):
                self.assertEqual(run_once(config)['state'],'up_to_date')
        finally:remote.close()

    def test_tamper_and_path_traversal_rejected(self):
        source,_,_=self.bundle();store=Store(self.root/'remote')
        try:
            for kind in ('tamper','path'):
                bad=self.root/(kind+'.zip')
                with zipfile.ZipFile(source) as a,zipfile.ZipFile(bad,'w') as b:
                    for n in a.namelist():b.writestr(n,b'bad' if kind=='tamper' and n.startswith('images/') else a.read(n))
                    if kind=='path':b.writestr('../outside','bad')
                with self.assertRaises(ValueError):store.import_bundle(bad)
                self.assertEqual(store.summary()['sources'],0)
            self.assertFalse((self.root/'outside').exists())
        finally:store.close()

    def test_next_training_automatically_imports_user_and_assistant_corrections(self):
        from .training import train_model
        from .dataset import CLASSES, yolo_labels
        path,_,_=self.bundle();store=Store(self.root/'remote');store.import_bundle(path);store.close()
        val=self.root/'validation';(val/'images/val').mkdir(parents=True);(val/'labels/val').mkdir(parents=True)
        frame=self.frame('human');frame['index']=0
        sid=digest(b'independent-final-validation')
        doc={'schema':'sidevision-annotations-v1','source_identity':sid,'source_name':'validation','route_id':'third-drive',
             'inputs':[{'name':'val.jpg','sha256':sid}],'frames':[frame]}
        stem=sid[:16]+'_00000000'
        im=np.empty((48,64,3),dtype=np.uint8);im[:]=(0,255,255)
        assert cv2.imwrite(str(val/'images/val'/(stem+'.png')),im)
        (val/'labels/val'/(stem+'.txt')).write_text(yolo_labels(frame))
        (val/'annotations.json').write_text(json.dumps(doc))
        (val/'classes.json').write_text(json.dumps({'names':list(CLASSES.values()),'original_coco_ids':list(CLASSES)}))
        (val/'export-status.json').write_text(json.dumps({'state':'complete','split':'val','frames':1}))
        base=self.root/'base.pt';base.write_bytes(b'fixture weights')
        calls=[]
        class FakeYOLO:
            names=dict(enumerate(CLASSES.values()))
            def __init__(self,path):pass
            def add_callback(self,*args):pass
            def val(self,**kwargs):return SimpleNamespace(results_dict={'metrics/mAP50-95(B)':.6,'metrics/precision(B)':.8,'metrics/recall(B)':.8})
            def train(self,**kwargs):
                calls.append(kwargs)
                best=Path(kwargs['project'])/'fit/weights/best.pt';best.parent.mkdir(parents=True);best.write_bytes(b'fixture trained weights')
                self.trainer=SimpleNamespace(best=best)
        cfg={'epochs':1,'batch':1,'imgsz':64,'device':'cpu','separate_drive_confirmed':True,'cumulative':True,
             'correction_store':str(self.root/'remote'),'corpus_root':str(self.root/'training-corpus'),
             'validation_dataset':str(val),'model':str(base),'output':str(self.root/'training-output'),
             'profile_path':str(self.root/'profile.json'),'auto_apply':False}
        with patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=FakeYOLO)}):
            result=train_model(cfg)
        self.assertEqual(len(calls),1)
        self.assertEqual(result['training_frames'],2)
        self.assertFalse(result['activation']['applied'])
        self.assertFalse(result['deployed'])
        manifest=json.loads((self.root/'training-output/manifest.json').read_text())
        self.assertEqual(set(manifest['data']['train']['annotation_origins']),{'user_edited','assistant_secondpass'})

    def test_etc_survives_sync_and_next_training_snapshot(self):
        self.change(self.rows[0],lambda d:d['frames'][0]['boxes'][0].update(class_id=80))
        path,_,_=self.bundle();store=Store(self.root/'remote');library=Corpus(self.root/'library')
        try:
            store.import_bundle(path)
            store.replay_into(library,{'pairs':[],'source_hashes':set(),'route_ids':set()})
            snapshot=library.snapshot(pending_only=True)
            self.assertTrue(any(b['class_id']==80 for f in snapshot['document']['frames'] for b in f['boxes']))
            self.assertTrue(any(label.read_text().startswith('6 ') for _,label in snapshot['pairs']))
        finally:library.close();store.close()
