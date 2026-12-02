import os
import tempfile
import unittest
from pathlib import Path
from .folders import scan_folder, find_log


class FolderTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='folders-', dir=os.environ.get('SIDEVISION_TEST_ROOT')))

    def touch(self,name):
        target = self.root/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(b'fixture')
        return target

    def test_pair_subfolders_numeric_order_and_qcamera_preference(self):
        self.touch('nested/route--10--qcamera.ts')
        self.touch('nested/route--2--fcamera.hevc')
        video = self.touch('nested/route--2--qcamera.ts')
        log = self.touch('nested/route--2--rlog.zst')
        self.touch('nested/route--2--ecamera.hevc')
        pairs = scan_folder(self.root)
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0],{'video':video,'rlog':log})
        self.assertIsNone(pairs[1]['rlog'])

    def test_never_pairs_other_segment(self):
        video = self.touch('route--2--qcamera.ts')
        self.touch('route--3--rlog.zst')
        self.assertIsNone(find_log(video))

    def test_generic_video_still_available_for_yolo(self):
        self.touch('drive.mp4')
        self.touch('unrelated--1--rlog.zst')
        self.assertEqual(len(scan_folder(self.root)),1)
        self.assertIsNone(scan_folder(self.root)[0]['rlog'])

    def test_empty_folder(self):
        self.assertEqual(scan_folder(self.root),[])

    def test_segment_directory_layout(self):
        video = self.touch('route--2/qcamera.ts')
        log = self.touch('route--2/rlog.zst')
        self.touch('route--2/fcamera.hevc')
        self.touch('route--10/qcamera.ts')
        pairs = scan_folder(self.root)
        self.assertEqual(len(pairs),2)
        self.assertEqual(pairs[0],{'video':video,'rlog':log})
