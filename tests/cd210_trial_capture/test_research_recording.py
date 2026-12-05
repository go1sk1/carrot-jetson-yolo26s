import json
import os
from pathlib import Path
import tempfile
import unittest

from .runtime import configure_runtime
configure_runtime()
import cv2
import numpy as np

from .learning_events import EventRecorder, read_event
from .perception_summary import SCHEMA
from .test_research_sampling import row
from .usb_export import export_to


class RecordingTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ['SIDEVISION_TEST_ROOT'])
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='research-recording-', dir=root))
        ok, jpeg = cv2.imencode('.jpg', np.zeros((96, 160, 3), np.uint8))
        self.assertTrue(ok)
        self.jpeg = jpeg.tobytes()
        self.masks = np.zeros((2, 96, 160), bool)

    def observe(self, recorder, index, brake=False):
        record = row(index, brake)
        record.update(width=160, height=96, detections=[], brightness_jump=0., source_segment_index=4)
        return recorder.observe(record, self.jpeg, self.masks)

    def test_reference_clip_preserves_features_context_and_usb_copy(self):
        spool = self.root/'spool'
        recorder = EventRecorder(spool, {'research_capture_schema': SCHEMA}, reserve_mb=0)
        try:
            for index in range(76):
                self.observe(recorder, index)
        finally:
            recorder.close()
        archives = list(spool.glob('*.zip'))
        self.assertEqual(len(archives), 1)
        meta, records, _ = read_event(archives[0])
        self.assertEqual(meta['sample_kind'], 'research_observation')
        self.assertFalse(meta['confirmed_false_positive'])
        self.assertFalse(meta['control_enabled'])
        self.assertFalse(meta['truncated_post_roll'])
        self.assertEqual(meta['source_segments'], [4])
        self.assertAlmostEqual(records[0]['received_monotonic_s'], 5.)
        self.assertAlmostEqual(records[-1]['received_monotonic_s'], 15.)
        self.assertTrue(all(len(r['perception_features']['values']) == 164 for r in records))
        self.assertTrue(all(r['source_frame_id'] == r['shadow_decision']['source_context']['frame_id'] for r in records))
        usb = self.root/'usb'; usb.mkdir()
        self.assertEqual(export_to(spool, usb)['copied'], 1)
        copies = list(usb.glob('*.zip'))
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0].read_bytes(), archives[0].read_bytes())

    def test_driver_input_clip_is_not_an_error_label(self):
        spool = self.root/'spool'
        recorder = EventRecorder(spool, {'research_capture_schema': SCHEMA}, reserve_mb=0)
        try:
            for index in range(45):
                self.observe(recorder, index, brake=index >= 10)
        finally:
            recorder.close()
        meta, records, _ = read_event(next(spool.glob('*.zip')))
        self.assertEqual({r['code'] for r in meta['reasons']}, {'research_driver_input_context'})
        self.assertFalse(meta['confirmed_false_positive'])
        self.assertTrue(any(r['shadow_decision']['source_context']['state']['car']['brakePressed'] for r in records))

    def test_primary_gpu_gaps_still_allow_reference_clip(self):
        spool = self.root/'spool'
        recorder = EventRecorder(spool, {'research_capture_schema': SCHEMA}, reserve_mb=0)
        try:
            for index in range(0, 100, 3):
                self.observe(recorder, index)
        finally:
            recorder.close()
        archives = list(spool.glob('*.zip'))
        self.assertEqual(len(archives), 1)
        meta, _, _ = read_event(archives[0])
        self.assertTrue(meta['truncated_post_roll'])
        self.assertEqual(meta['sample_kind'], 'research_observation')

    def test_storage_limit_preserves_no_unbounded_archive(self):
        spool = self.root/'spool'
        recorder = EventRecorder(spool, {'research_capture_schema': SCHEMA}, max_mb=0, reserve_mb=0)
        try:
            for index in range(76):
                self.observe(recorder, index)
        finally:
            recorder.close()
        self.assertEqual(list(spool.glob('*.zip')), [])
        self.assertEqual(recorder.state['state'], 'storage_limit')
        self.assertEqual(recorder.state['skipped'], 1)


if __name__ == '__main__':
    unittest.main()
