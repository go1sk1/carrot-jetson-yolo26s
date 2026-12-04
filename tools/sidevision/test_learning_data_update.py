"""Verify application update/rollback retains the latest learning data in-place."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from . import app_updater as app


class LearningDataUpdateTest(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['SIDEVISION_TEST_ROOT'])/self._testMethodName
        for v in ('v1','v2','v3'):(self.root/'app-updater/releases'/v).mkdir(parents=True)
        self.original={'active':'v1','previous':None,'baseline':'v1','highest_sequence':1}
        self.write(self.root/'app-updater/selection.json',self.original)
        self.data=self.root/'app-updater/releases/v1/sidevision-data'
        self.data.mkdir();(self.data/'corrections.json').write_text('original')

    def write(self,path,value):
        Path(path).write_text(json.dumps(value),encoding='utf-8')

    def activate(self,version,sequence,restart=lambda:None):
        with patch.object(app,'durable',side_effect=self.write):
            return app.activate(self.root,version,sequence,restart,check=lambda:None,clock=lambda:'fixture-boot')

    def test_update_and_rollback_keep_newest_data_and_file_identity(self):
        identity=(self.data/'corrections.json').stat().st_ino
        self.activate('v2',2)
        target=self.root/'app-updater/releases/v2/sidevision-data/corrections.json'
        self.assertFalse(self.data.exists())
        self.assertEqual(target.stat().st_ino,identity)
        target.write_text('latest human correction')
        self.activate('v1',1)
        self.assertEqual((self.data/'corrections.json').read_text(),'latest human correction')
        self.assertFalse(target.parent.exists())
        self.assertEqual(app.state(self.root)['highest_sequence'],2)

    def test_restart_failure_returns_data_before_restoring_version(self):
        calls=[]
        def restart():
            calls.append(1)
            if len(calls)==1:raise RuntimeError('fixture startup failure')
        with self.assertRaises(RuntimeError):self.activate('v2',2,restart)
        self.assertEqual(app.state(self.root)['active'],'v1')
        self.assertEqual((self.data/'corrections.json').read_text(),'original')

    def test_interrupted_move_recovery(self):
        pending={**self.original,'active':'v2','transaction':{'before':self.original,'boot_id':'old','learning_data_move':True}}
        self.write(self.root/'app-updater/selection.json',pending)
        app.move_learning_data(self.root,'v1','v2')
        with patch.object(app,'durable',side_effect=self.write),patch.object(app,'verified_folder',return_value=(self.root,{})):
            app.recover(self.root)
        self.assertEqual(app.state(self.root),self.original)
        self.assertEqual((self.data/'corrections.json').read_text(),'original')

    def test_conflicting_destination_preserves_both_without_switching(self):
        target=self.root/'app-updater/releases/v2/sidevision-data';target.mkdir()
        (target/'other.json').write_text('retain')
        with self.assertRaises(ValueError):self.activate('v2',2)
        self.assertEqual(app.state(self.root)['active'],'v1')
        self.assertTrue((self.data/'corrections.json').exists())
        self.assertTrue((target/'other.json').exists())
