import copy
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch
from .corpus import Corpus


def dataset(source, image, label='label1', origin='user_edited', index=0):
    return {'source_hashes':{source},'pairs':[(Path(image+'.png'),Path(label+'.txt'))],
            'document':{'inputs':[{'sha256':source}], 'frames':[{'index':index,
                'boxes':[{'class_id':2,'box':[0,0,10,10]}], 'annotation_origin':origin}]}}


class CorpusTest(unittest.TestCase):
    def test_heldout_route_blocks_different_segment(self):
        val={**self.val,'route_ids':{'drive-val'}}
        self.library.merge({**dataset('source-a','image-a'),'route_ids':{'drive-train'}},val)
        with self.assertRaises(ValueError):
            self.library.merge({**dataset('source-b','image-b'),'route_ids':{'drive-val'}},val)
    def test_rejected_model_does_not_consume_pending_examples(self):
        self.library.merge(dataset('source-a','image-a'),self.val)
        snapshot=self.library.snapshot(pending_only=True)
        self.library.record_result('rejected',{'model':'absent','continuation_accepted':False},snapshot)
        self.assertIsNone(self.library.latest_model())
        self.assertEqual(len(self.library.snapshot(pending_only=True)['pairs']),1)

    def setUp(self):
        db=sqlite3.connect(':memory:')
        with patch('pathlib.Path.mkdir'),patch('tools.sidevision.corpus.sqlite3.connect',return_value=db):
            self.library=Corpus('unused-corpus-test')
        self.library.object=lambda path,*args:path.stem
        self.hash_patch=patch('tools.sidevision.corpus.sha256',side_effect=lambda path:Path(path).stem)
        self.hash_patch.start()
        self.val=dataset('validation-source','val-image')

    def tearDown(self):
        self.hash_patch.stop();self.library.close()

    def test_accumulate_deduplicate_and_latest_manual(self):
        train=dataset('source-a','image-a')
        self.assertEqual(self.library.merge(train,self.val)['frames'],1)
        self.assertEqual(self.library.merge(train,self.val)['changes']['unchanged'],1)
        self.assertEqual(self.library.merge(dataset('source-b','image-b'),self.val)['frames'],2)
        correction=dataset('source-a','image-a','label2')
        self.assertEqual(self.library.merge(correction,self.val)['changes']['updated'],1)
        self.assertEqual(self.library.stats()['frames'],2)
        self.assertEqual(self.library.merge(dataset('source-a','image-a','prediction','model_unreviewed'),self.val)['changes']['preserved_manual'],1)

    def test_explicit_exclusion_keeps_history(self):
        self.library.merge(dataset('a','a'),self.val)
        newer=dataset('a','second',index=1);newer['document']['excluded_frame_indices']=[0]
        result=self.library.merge(newer,self.val)
        self.assertEqual(result['frames'],1);self.assertEqual(result['changes']['excluded'],1)
        self.assertEqual(result['revisions'],2)

    def test_old_training_cannot_become_validation(self):
        first=dataset('a','a');self.library.merge(first,self.val)
        with self.assertRaises(ValueError):self.library.merge(dataset('b','b'),first)
        self.assertEqual(self.library.stats()['frames'],1)

    def test_previous_validation_cannot_become_training(self):
        self.library.merge(dataset('a','a'),self.val)
        with self.assertRaises(ValueError):self.library.merge(self.val,dataset('new-val','new-val'))

    def test_duplicate_image_in_validation_rejected(self):
        self.library.merge(dataset('a','image-a'),self.val)
        with self.assertRaises(ValueError):self.library.merge(dataset('b','image-b'),dataset('renamed-source','image-a'))

    def test_snapshots_use_unique_matching_image_label_names(self):
        self.library.merge(dataset('a','image-a','label1'),self.val)
        self.library.merge(dataset('b','image-b','label2'),self.val)
        result=self.library.snapshot()
        self.assertEqual(len(set(result['names'])),2)
        self.assertEqual(len(result['pairs']),2)

    def test_incremental_snapshot_excludes_already_trained_samples(self):
        self.library.merge(dataset('a','image-a','label1'),self.val)
        first=self.library.snapshot(pending_only=True)
        self.library.record_result('job1',{'model':'test'},first)
        self.assertEqual(len(self.library.snapshot(pending_only=True)['pairs']),0)
        self.library.merge(dataset('a','image-a','label2'),self.val)
        self.assertEqual(len(self.library.snapshot(pending_only=True)['pairs']),1)
        # Import alone does not mark pending examples learned (failed jobs can retry).
        self.assertEqual(len(self.library.snapshot(pending_only=True)['pairs']),1)
        self.library.merge(dataset('b','image-b'),self.val)
        self.assertEqual(len(self.library.snapshot(pending_only=True)['pairs']),2)
