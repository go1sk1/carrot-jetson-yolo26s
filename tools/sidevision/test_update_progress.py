import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid
import os
HERE=Path(os.environ.get('SIDEVISION_TEST_ROOT','.'))
from tools.sidevision import mobile_manager as app

def root():
    path=HERE/'tests-work'/('progress-'+uuid.uuid4().hex[:8]);(path/'app-updater').mkdir(parents=True);return path

@unittest.skipUnless(os.environ.get('SIDEVISION_TEST_ROOT'),'Set SIDEVISION_TEST_ROOT to an owned disposable test workspace')
class Tests(unittest.TestCase):
    def test_measured_progress_time_and_success_only_reaches_100(self):
        path=root();now=[10.];p=app.Progress(path,'update',lambda:now[0])
        now[0]+=3;p.step('download',25,100,force=True)
        value=app.progress_status(path,lambda:now[0])
        self.assertEqual(value['percent'],17.5);self.assertEqual(value['elapsed_s'],3.)
        self.assertNotIn('pid',value);self.assertGreater(value['remaining_s'],0)
        now[0]+=2;p.step('download',50,100,force=True)
        self.assertEqual(app.progress_status(path,lambda:now[0])['estimate_basis'],'measured_rate')
        now[0]+=1;p.step('finalize',1,1,force=True)
        self.assertEqual(app.progress_status(path,lambda:now[0])['percent'],99)
        p.finish();final=app.progress_status(path,lambda:10000.)
        self.assertEqual(final['percent'],100);self.assertEqual(final['elapsed_s'],6.)
        self.assertEqual(final['state'],'complete');self.assertEqual(final['remaining_s'],0)

    def test_failure_never_claims_complete_and_does_not_train_eta(self):
        path=root();p=app.Progress(path,'update');p.step('stage',3,10,force=True);p.finish(ValueError('integrity test failure'))
        value=app.progress_status(path)
        self.assertEqual(value['state'],'failed');self.assertLess(value['percent'],100)
        self.assertIsNone(value['remaining_s']);self.assertFalse((path/'app-updater/progress-timing.json').exists())

    def test_slow_phase_reports_unknown_eta_instead_of_zero_seconds(self):
        path=root();now=[1.];p=app.Progress(path,'update',lambda:now[0]);p.step('health',force=True)
        now[0]=40.;p.step('health',force=True)
        self.assertIsNone(app.progress_status(path,lambda:40.)['remaining_s']);p.finish(RuntimeError('test timeout'))

    def test_crash_pid_reuse_or_reboot_marks_interrupted_without_100(self):
        path=root();p=app.Progress(path,'update');p.step('stage',1,2,force=True)
        with patch.object(app,'process_identity',return_value='other-start'):
            value=app.progress_status(path);self.assertEqual(value['state'],'interrupted');self.assertLess(value['percent'],100)
        with patch.object(app,'boot_id',return_value='different-boot'):
            self.assertEqual(app.progress_status(path)['state'],'interrupted')
        p.finish(RuntimeError('fixture finished'))

    def test_duplicate_operations_do_not_overwrite_running_progress(self):
        path=root();p=app.Progress(path,'update');before=app.read_json(path/'app-updater/progress.json')
        with self.assertRaises(BlockingIOError):app.Progress(path,'setup')
        self.assertEqual(app.read_json(path/'app-updater/progress.json'),before);p.finish()

    def test_download_counts_real_bytes_and_rejects_oversized_body(self):
        calls=[];data=b'x'*170001
        class Response(io.BytesIO):url=app.BASE_URL+'updates/fixture.json.gz'
        with patch.object(app.urllib.request,'urlopen',return_value=Response(data)):
            self.assertEqual(app.fetch(Response.url,len(data),lambda done,total:calls.append((done,total))),data)
        self.assertEqual(calls[-1],(len(data),len(data)));self.assertGreater(len(calls),1)
        self.assertEqual([c[0] for c in calls],sorted(c[0] for c in calls))
        with patch.object(app.urllib.request,'urlopen',return_value=Response(data)),self.assertRaises(ValueError):
            app.fetch(Response.url,10,lambda *_:None)

    def test_stage_progress_tracks_written_files_and_final_import_check(self):
        path=root();(path/'app-updater/releases').mkdir();(path/'tools/sidevision').mkdir(parents=True)
        (path/'tools/sidevision/requirements-live.txt').write_bytes(b'')
        files={'tools/sidevision/requirements-live.txt':b'','tools/sidevision/a.py':b'value=1\n'}
        p=app.Progress(path,'update')
        with patch.object(app,'validate_release',return_value=({'version':'test'},files)),patch.object(app.subprocess,'run'):
            app.stage(path,{'fixture':True},progress=p)
        value=app.progress_status(path)
        self.assertEqual(value['phase'],'stage');self.assertEqual(value['percent'],85)
        self.assertEqual((path/'app-updater/releases/test/tools/sidevision/a.py').read_bytes(),files['tools/sidevision/a.py'])
        p.finish(RuntimeError('stage-only fixture'))

    def test_completed_history_is_used_for_next_estimate(self):
        path=root();now=[1.];p=app.Progress(path,'update',lambda:now[0]);now[0]+=6;p.step('metadata',force=True);p.finish()
        p2=app.Progress(path,'update',lambda:now[0]);self.assertEqual(app.progress_status(path,lambda:now[0])['estimate_basis'],'history');p2.finish()

    def test_optional_eta_history_failure_keeps_real_success_and_releases_lock(self):
        path=root();p=app.Progress(path,'update');real=app.durable
        def write(target,value):
            if target.name=='progress-timing.json':raise OSError('fixture history failure')
            return real(target,value)
        with patch.object(app,'durable',side_effect=write):p.finish()
        self.assertEqual(app.progress_status(path)['state'],'complete')
        self.assertEqual(app.progress_status(path)['percent'],100)
        p2=app.Progress(path,'setup');p2.finish()


if __name__=="__main__":unittest.main()

