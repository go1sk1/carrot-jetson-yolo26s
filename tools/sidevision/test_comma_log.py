import io
import struct
import unittest

from .comma_log import CommaLog, check_pair, messages


class CommaLogTests(unittest.TestCase):
    def test_pair_and_mismatch(self):
        self.assertEqual(check_pair('route--6--qcamera.ts', 'route--6--rlog.zst'), (6, 'qRoadEncodeIdx'))
        self.assertEqual(check_pair('route--6--fcamera.hevc', 'route--6--rlog.bz2'), (6, 'roadEncodeIdx'))
        for path in ['route--7--rlog.zst', 'other--6--rlog.zst', 'rlog.zst']:
            with self.assertRaises(ValueError):
                check_pair('route--6--qcamera.ts', path)

    def test_message_framing(self):
        one = struct.pack('<II', 0, 1) + b'12345678'
        two = struct.pack('<IIII', 1, 1, 1, 0) + b'12345678abcdefgh'
        self.assertEqual(list(messages(io.BytesIO(one+two))), [one, two])
        for data in [b'1', one[:-1], struct.pack('<I', 513)]:
            with self.assertRaises(ValueError):
                list(messages(io.BytesIO(data)))

    def test_segment_directory_names(self):
        self.assertEqual(check_pair('route--6/qcamera.ts', 'route--6/rlog.zst'), (6, 'qRoadEncodeIdx'))
        self.assertEqual(check_pair('route--6/fcamera.hevc', 'route--6/rlog.zst'), (6, 'roadEncodeIdx'))
        with self.assertRaises(ValueError):
            check_pair('route--6/qcamera.ts', 'route--7/rlog.zst')

    def test_temporal_alignment_and_stride(self):
        log = CommaLog.__new__(CommaLog)
        log.encodes = {0: (7202, 1000000000), 2: (7204, 1100000000)}
        model = {'timestamp': 1100000000, 'mono': 1160000000}
        log.models = {7204: model}
        log.radar_by_model = {1160000000: (1170000000, {'linked': True})}
        log.radar, log.radar_times = [], []
        log.cars = [(1090000000, {'vEgo': 10}), (1110000000, {'vEgo': 99})]
        log.car_times = [row[0] for row in log.cars]
        self.assertEqual(log.at(2)['frame_id'], 7204)
        self.assertIs(log.at(2)['model'], model)
        self.assertEqual(log.at(2)['car']['vEgo'], 10)
        self.assertTrue(log.at(2)['radar']['linked'])
        self.assertIn('reason', log.at(1))
        log.models[7204] = {'timestamp': 9000000000, 'mono': 1160000000}
        self.assertIsNone(log.at(2)['model'])

    def test_stale_or_future_samples_hidden(self):
        rows = [(1000000000, {'speed': 10})]
        self.assertIsNone(CommaLog.preceding(rows, [1000000000], 999999999))
        self.assertIsNone(CommaLog.preceding(rows, [1000000000], 1300000000))
        self.assertEqual(CommaLog.preceding(rows, [1000000000], 1100000000), {'speed': 10})


if __name__ == '__main__':
    unittest.main()
