import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .usb_export import scan, _diagnostic_exports


class UsbDiscoveryTests(unittest.TestCase):
    def test_real_lsblk_tree_semantics_preserve_usb_parent(self):
        # util-linux emits children only for NAME or explicit --tree. Partition
        # TRAN is null on the actual FAT32 device; inheritance is necessary.
        partition={'path':'/dev/sda1','type':'part','tran':None,'fstype':'vfat',
                   'uuid':'5C5D-D340','ro':False,'mountpoints':[None]}
        disk={'path':'/dev/sda','type':'disk','tran':'usb','fstype':None,'mountpoints':[None]}
        mounted=[]
        def command(args,**kwargs):
            if args[0]=='lsblk':
                columns=args[args.index('-o')+1].split(',')
                tree=('--tree' in args or 'NAME' in columns)
                nodes=[dict(disk,children=[partition])] if tree else [disk,partition]
                return SimpleNamespace(stdout=json.dumps({'blockdevices':nodes}))
            if args[0]=='udisksctl':mounted.append(args[args.index('--block-device')+1]);return SimpleNamespace(stdout='')
            if args[0]=='findmnt':return SimpleNamespace(stdout=json.dumps({'filesystems':[{'target':'/media/root/5C5D-D340'}]}))
            raise AssertionError(args)
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='usb-discovery-') as tmp:
            _diagnostic_exports.clear()
            with patch('tools.sidevision.usb_export.subprocess.run',side_effect=command), \
                 patch('tools.sidevision.usb_export.export_to',return_value={'copied':1}), \
                 patch('tools.sidevision.usb_export.export_snapshot',return_value={'state':'complete'}):
                result=scan(Path(tmp),'jetson',auto_mount=True)
            self.assertEqual(mounted,[str(Path('/dev/sda1'))])
            self.assertEqual(result[0]['uuid'],'5C5D-D340')
            self.assertEqual(result[0]['copied'],1)


if __name__=='__main__':unittest.main()
