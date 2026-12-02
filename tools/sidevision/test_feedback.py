"""Fixtures stay in the caller's recorded task directory for audited cleanup."""
import copy
import hashlib
import json
import os
from pathlib import Path
import unittest
import zipfile
from .dataset import CLASSES, yolo_labels
from .feedback import package_dataset, import_feedback, manual_document
from .training import inspect_dataset, check_separation
from .corpus import Corpus


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['SIDEVISION_TEST_ROOT'])/self._testMethodName
        self.root.mkdir(parents=True,exist_ok=False)

    def dataset(self,name,split='train',negative=True):
        import cv2
        import numpy as np
        root=self.root/name;root.mkdir()
        sid=hashlib.sha256(name.encode()).hexdigest()
        frame={'index':0,'width':12,'height':8,'source_time_s':0,'reviewed':True,'annotation_origin':'user_edited',
               'boxes':[] if negative else [{'class_id':2,'box':[1,1,9,6]}]}
        doc={'schema':'sidevision-annotations-v1','source_identity':sid,'source_name':name,
             'inputs':[{'name':name+'.ts','sha256':sid}],'source_fps':20,'frames':[frame]}
        (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
        stem=sid[:16]+'_00000000'
        cv2.imwrite(str(root/'images'/split/(stem+'.png')),np.full((8,12,3),0 if negative else 130,np.uint8))
        (root/'labels'/split/(stem+'.txt')).write_text(yolo_labels(frame),encoding='utf-8')
        (root/'annotations.json').write_text(json.dumps(doc),encoding='utf-8')
        (root/'classes.json').write_text(json.dumps({'names':list(CLASSES.values()),'original_coco_ids':list(CLASSES)}))
        (root/'export-status.json').write_text(json.dumps({'state':'complete','split':split,'frames':1}))
        return root

    def test_roundtrip_negative_label_and_duplicate_import(self):
        source=self.dataset('source')
        archive=package_dataset(source,self.root/'feedback.zip')
        first=import_feedback(archive,self.root/'import1')
        second=import_feedback(archive,self.root/'import2')
        train1=inspect_dataset(first,'train',True);train2=inspect_dataset(second,'train',True)
        self.assertEqual(train1['document']['frames'][0]['boxes'],[])
        self.assertEqual(train1['pairs'][0][1].read_text(),'')
        val=inspect_dataset(self.dataset('validation','val',False),'val')
        check_separation(train1,val)
        library=Corpus(self.root/'library')
        try:
            self.assertEqual(library.merge(train1,val)['changes']['added'],1)
            self.assertEqual(library.merge(train2,val)['changes']['unchanged'],1)
            self.assertEqual(library.stats()['frames'],1)
        finally:library.close()

    def test_tamper_rejected_before_writing(self):
        archive=package_dataset(self.dataset('source'),self.root/'valid.zip')
        with zipfile.ZipFile(archive) as a,zipfile.ZipFile(self.root/'bad.zip','w') as b:
            for name in a.namelist():
                b.writestr(name,b'changed' if name.endswith('.png') else a.read(name))
        with self.assertRaises(ValueError):import_feedback(self.root/'bad.zip',self.root/'rejected')
        self.assertFalse((self.root/'rejected').exists())

    def test_traversal_rejected_before_writing(self):
        with zipfile.ZipFile(self.root/'bad.zip','w') as b:b.writestr('../escape.txt','x')
        with self.assertRaises(ValueError):import_feedback(self.root/'bad.zip',self.root/'rejected')
        self.assertFalse((self.root/'rejected').exists())

    def test_only_manual_and_no_model_execution_in_package(self):
        source=self.dataset('source')
        doc=json.loads((source/'annotations.json').read_text())
        auto=copy.deepcopy(doc['frames'][0]);auto.update(index=1,annotation_origin='model_unreviewed')
        doc['frames'].append(auto)
        self.assertEqual(len(manual_document(doc)['frames']),1)
        (source/'execute.py').write_text('raise SystemExit()')
        archive=package_dataset(source,self.root/'package.zip')
        with self.assertRaises(ValueError):import_feedback(archive,self.root/'rejected')


if __name__=='__main__':unittest.main()
