import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from .diagnostics import Store,clean,emit,status_event,export_snapshot,verify_archive,wanted_journal,JOURNAL_SELECTION
from .learning_events import write_json
from .spool_lock import spool_lock


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='diagnostics-',dir=os.environ['SIDEVISION_TEST_ROOT']))
        self.ssd=self.root/'ssd';self.usb=self.root/'usb';self.usb.mkdir()
        self.store=Store(self.ssd);self.device='012345abcdef'

    def rows(self):return [json.loads(line) for p in self.store.files() for line in p.read_text(encoding='utf-8').splitlines()]

    def test_usb_kernel_cause_is_retained_without_service_unit(self):
        entry={'_TRANSPORT':'kernel','MESSAGE':'usb 2-2: USB disconnect, device number 6',
               '__CURSOR':'kernel-cursor','__MONOTONIC_TIMESTAMP':'255900000'}
        self.assertTrue(wanted_journal(entry))
        self.store.journal(entry,'boot')
        row=self.rows()[0]
        self.assertEqual(row['transport'],'kernel')
        self.assertEqual(row['monotonic_us'],'255900000')
        self.assertEqual(json.loads((self.ssd/'cursor.json').read_text())['selection_version'],JOURNAL_SELECTION)
        result=export_snapshot(self.ssd,self.usb,self.device)
        with zipfile.ZipFile(self.usb/result['file']) as z:
            self.assertIn(b'USB disconnect',b''.join(z.read(n) for n in z.namelist() if n.endswith('.jsonl')))

    def test_service_and_kernel_filter_avoids_unrelated_app_logs(self):
        self.assertTrue(wanted_journal({'UNIT':'carrot-jetlink.service','MESSAGE':'Stopped'}))
        self.assertTrue(wanted_journal({'_TRANSPORT':'kernel','MESSAGE':list(b'tegra-xusb: reset failed')}))
        self.assertTrue(wanted_journal({'_TRANSPORT':'kernel','MESSAGE':'Out of memory: Killed process'}))
        self.assertFalse(wanted_journal({'_SYSTEMD_UNIT':'unrelated.service','MESSAGE':'usb password data'}))
        self.assertFalse(wanted_journal({'_TRANSPORT':'kernel','MESSAGE':'audit: unrelated event'}))

    def test_unexpected_kernel_errors_are_kept_without_collecting_app_logs(self):
        entry={'_TRANSPORT':'kernel','PRIORITY':'3','MESSAGE':'tegra-i2c c240000.i2c: un-recovered arbitration lost'}
        self.assertTrue(wanted_journal(entry))
        self.assertFalse(wanted_journal(dict(entry,_TRANSPORT='journal',_SYSTEMD_UNIT='unrelated.service')))
        self.assertFalse(wanted_journal(dict(entry,PRIORITY='6')))
        self.assertFalse(wanted_journal(dict(entry,PRIORITY='invalid')))

    def test_ssd_records_survive_new_process_instance_and_boot_identity(self):
        self.store.journal({'MESSAGE':'disconnect','__CURSOR':'old','_BOOT_ID':'old-boot'},'old-boot')
        reopened=Store(self.ssd)
        reopened.journal({'MESSAGE':'ready','__CURSOR':'new','_BOOT_ID':'new-boot'},'new-boot')
        self.assertEqual([r['boot_id'] for r in self.rows()],['old-boot','new-boot'])
        self.assertEqual(json.loads((self.ssd/'cursor.json').read_text())['cursor'],'new')

    def test_cursor_not_advanced_after_failed_record_sync(self):
        self.store.journal({'MESSAGE':'one','__CURSOR':'one'},'boot')
        with patch('os.fsync',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):self.store.journal({'MESSAGE':'two','__CURSOR':'two'},'boot')
        self.assertEqual(json.loads((self.ssd/'cursor.json').read_text())['cursor'],'one')

    def test_bounded_rotation_keeps_newest_and_unrelated_files(self):
        store=Store(self.ssd,limit=8192,part=2048)
        (self.ssd/'user.log').write_text('keep')
        for i in range(150):store.append('test',number=i,message='x'*300)
        self.assertLessEqual(sum(p.stat().st_size for p in store.files()),8192)
        rows=[json.loads(l) for p in store.files() for l in p.read_text().splitlines()]
        self.assertEqual(rows[-1]['number'],149);self.assertNotEqual(rows[0]['number'],0)
        self.assertEqual((self.ssd/'user.log').read_text(),'keep')

    def test_many_restarts_are_bounded_by_file_count(self):
        for i in range(40):Store(self.ssd).append('restart',index=i)
        self.assertLessEqual(len(self.store.files()),32)

    def test_secret_redaction_and_journal_traceback(self):
        self.store.journal({'MESSAGE':'Traceback: password=hunter2 token=abc Bearer xyz https://u:pw@local/x','__CURSOR':'c'},'b')
        self.store.journal({'MESSAGE':json.dumps({'access_token':'private','error':'USB disconnected'})},'b')
        text=json.dumps(self.rows())
        for secret in ('hunter2','token=abc','Bearer xyz','u:pw','\"private\"'):self.assertNotIn(secret,text)
        self.assertIn('Traceback',text);self.assertIn('USB disconnected',text)

    def test_status_errors_are_logged_once_per_change(self):
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'1'}),patch('sys.stdout',new_callable=io.StringIO) as out:
            for t in range(3):write_json(self.root/'usb-status.json',{'state':'waiting','reason':'USB failure','checked_utc_s':t})
            write_json(self.root/'usb-status.json',{'state':'complete'})
            self.assertEqual(len(out.getvalue().splitlines()),2)

    def test_failed_status_write_reports_error(self):
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'1'}),patch('sys.stdout',new_callable=io.StringIO) as out:
            with self.assertRaises(OSError):write_json(self.root/'absent/x-status.json',{})
            self.assertIn('storage_write_failed',out.getvalue())

    def test_diagnostic_export_does_not_trigger_endless_new_snapshots(self):
        with patch.dict(os.environ,{'SIDEVISION_DIAGNOSTICS':'1'}),patch('sys.stdout',new_callable=io.StringIO) as out:
            for i in range(3):
                write_json(self.root/'usb-status.json',{'state':'checked','diagnostics':{'state':'complete','file':str(i),'snapshot_sha256':str(i)}})
            self.assertEqual(len(out.getvalue().splitlines()),1)

    def test_usb_contains_logs_even_without_candidate(self):
        self.store.append('storage_failed',reason='No space')
        result=export_snapshot(self.ssd,self.usb,self.device)
        meta=verify_archive(self.usb/result['file'],self.device)
        self.assertEqual(meta['schema'],'sidevision-diagnostics-v1');self.assertTrue(self.store.files())
        with zipfile.ZipFile(self.usb/result['file']) as z:self.assertIn(b'No space',z.read(next(iter(meta['files']))))

    def test_usb_rotates_two_snapshots_without_duplicate_unchanged_copy(self):
        for i in range(5):self.store.append('error',index=i);export_snapshot(self.ssd,self.usb,self.device)
        copies=list(self.usb.glob('*.zip'));self.assertEqual(len(copies),2)
        before={p.name:p.stat().st_mtime_ns for p in copies}
        export_snapshot(self.ssd,self.usb,self.device)
        self.assertEqual(before,{p.name:p.stat().st_mtime_ns for p in copies})

    def test_usb_interruption_keeps_ssd_and_previous_then_retries(self):
        self.store.append('old');old=export_snapshot(self.ssd,self.usb,self.device)
        old_bytes=(self.usb/old['file']).read_bytes();self.store.append('new')
        with patch('tools.sidevision.usb_retention.sync_usb',side_effect=OSError('USB unplugged')):
            with self.assertRaises(OSError):export_snapshot(self.ssd,self.usb,self.device)
        self.assertEqual((self.usb/old['file']).read_bytes(),old_bytes)
        result=export_snapshot(self.ssd,self.usb,self.device)
        self.assertEqual(result['state'],'complete');self.assertEqual(len(self.rows()),2)

    def test_partial_owned_copy_is_replaced_on_retry(self):
        self.store.append('new')
        original=zipfile.ZipFile.writestr
        def fail(*args,**kwargs):raise OSError('power lost')
        with patch.object(zipfile.ZipFile,'writestr',fail):
            with self.assertRaises(OSError):export_snapshot(self.ssd,self.usb,self.device)
        self.assertEqual(export_snapshot(self.ssd,self.usb,self.device)['state'],'complete')

    def test_existing_personal_or_corrupt_usb_file_not_overwritten(self):
        self.store.append('error');target=self.usb/f'sidevision-diagnostics-{self.device}-A.zip';target.write_bytes(b'personal')
        with self.assertRaises(zipfile.BadZipFile):export_snapshot(self.ssd,self.usb,self.device)
        self.assertEqual(target.read_bytes(),b'personal');self.assertTrue(self.store.files())

    def test_snapshot_does_not_include_private_configuration(self):
        self.store.append('okay');(self.ssd/'rclone.conf').write_text('private-token')
        result=export_snapshot(self.ssd,self.usb,self.device)
        self.assertNotIn(b'private-token',(self.usb/result['file']).read_bytes())

    def test_concurrent_reader_does_not_mutate_records(self):
        self.store.append('original')
        with spool_lock(self.ssd,exclusive=True):
            with self.assertRaises(BlockingIOError):self.store.append('should wait')
        self.assertEqual(len(self.rows()),1)

    def test_hardlinked_log_is_retained(self):
        self.store.append('one');p=self.store.files()[0];os.link(p,self.root/'shared.jsonl')
        with self.assertRaises(ValueError):Store(self.ssd,limit=1024,part=1024).append('next')
        self.assertTrue(p.exists())


if __name__=='__main__':unittest.main()
