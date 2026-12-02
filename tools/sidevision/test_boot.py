import unittest
from .boot import temporary_writable,bootstrap_text


class BootTests(unittest.TestCase):
    def simulate(self,fail_body=False,fail_sync=False,fail_remount=False):
        state={'mount_ro':True,'block_ro':True};calls=[]
        def run(*args):
            calls.append(args)
            if args[0]=='findmnt':return 'ro,norecovery' if state['mount_ro'] else 'rw,norecovery'
            if args[:2]==('blockdev','--getro'):return str(int(state['block_ro']))
            if args[:2]==('blockdev','--setrw'):state['block_ro']=False
            if args[:2]==('blockdev','--setro'):state['block_ro']=True
            if args[:3]==('mount','-o','remount,rw'):
                if fail_remount:raise RuntimeError('remount failed')
                state['mount_ro']=False
            if args[:3]==('mount','-o','remount,ro'):state['mount_ro']=True
            if args[0]=='sync' and fail_sync:raise RuntimeError('sync failed')
            return ''
        def execute():
            with temporary_writable('/test','/dev/fixture',run):
                self.assertFalse(state['mount_ro']);self.assertFalse(state['block_ro'])
                if fail_body:raise RuntimeError('write failed')
        if fail_body or fail_sync or fail_remount:
            with self.assertRaises(RuntimeError):execute()
        else:execute()
        self.assertTrue(state['mount_ro']);self.assertTrue(state['block_ro'])
        return calls

    def test_restore_after_success(self):self.simulate()
    def test_restore_after_file_failure(self):self.simulate(fail_body=True)
    def test_restore_after_sync_failure(self):self.simulate(fail_sync=True)
    def test_restore_after_remount_failure(self):self.simulate(fail_remount=True)
    def test_bootstrap_does_not_run_original_inference(self):
        text=bootstrap_text()
        self.assertIn('tools.sidevision.boot restore',text)
        self.assertIn('After=carrot-protected-storage.service',text)
        self.assertNotIn('/opt/carrot-jetlink',text)


if __name__=='__main__':unittest.main()
