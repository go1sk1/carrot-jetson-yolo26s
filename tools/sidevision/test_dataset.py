import copy
import unittest

from .dataset import validate_annotations, yolo_labels


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.doc = {'schema': 'sidevision-annotations-v1', 'frames': [
            {'index': 0, 'width': 100, 'height': 50, 'reviewed': True,
             'boxes': [{'class_id': 7, 'box': [10, 5, 90, 45]}]}]}

    def test_mapping_and_normalization(self):
        frame = validate_annotations(self.doc)[0]
        self.assertEqual(yolo_labels(frame), '5 0.50000000 0.50000000 0.80000000 0.80000000\n')

    def test_empty_reviewed_image_is_negative(self):
        self.doc['frames'][0]['boxes'] = []
        self.assertEqual(yolo_labels(validate_annotations(self.doc)[0]), '')

    def test_reject_unreviewed_and_duplicate(self):
        self.doc['frames'][0]['reviewed'] = False
        with self.assertRaises(ValueError): validate_annotations(self.doc)
        self.doc['frames'][0]['reviewed'] = True
        self.doc['frames'].append(copy.deepcopy(self.doc['frames'][0]))
        with self.assertRaises(ValueError): validate_annotations(self.doc)

    def test_reject_invalid_boxes(self):
        for box in [[-1, 5, 90, 45], [10, 5, 101, 45], [10, 5, 10, 45], [10, 5, float('nan'), 45]]:
            with self.subTest(box=box):
                self.doc['frames'][0]['boxes'][0]['box'] = box
                with self.assertRaises(ValueError): validate_annotations(self.doc)

    def test_reject_class_mismatch(self):
        self.doc['frames'][0]['boxes'][0]['class_id'] = 4
        with self.assertRaises(ValueError): validate_annotations(self.doc)


if __name__ == '__main__':
    unittest.main()
