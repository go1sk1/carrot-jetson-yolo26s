import unittest
import numpy as np
from .road import Transform, prepare, decode, pack, unpack


class RoadTest(unittest.TestCase):
    def test_model_specific_rgb_normalization(self):
        image = np.full((32, 32, 3), (0, 128, 255), np.uint8)
        v2, _ = prepare(image, 'yolopv2', (32, 32))
        v1, _ = prepare(image, 'yolop', (32, 32))
        np.testing.assert_allclose(v2[0, :, 0, 0], [1, 128/255, 0])
        np.testing.assert_allclose(v1[0, :, 0, 0],
            (np.array([1, 128/255, 0])-[.485,.456,.406])/[.229,.224,.225], rtol=1e-6)
        self.assertTrue(v1.flags.c_contiguous)
        self.assertEqual(v1.dtype, np.float32)

    def test_recording_geometry_preserved(self):
        _, t = prepare(np.zeros((330, 526, 3), np.uint8), 'yolop')
        self.assertEqual((t.resized_width, t.resized_height, t.left, t.top), (640, 402, 0, 7))

    def test_padding_cannot_become_road(self):
        _, t = prepare(np.zeros((16, 32, 3), np.uint8), 'yolop', (32, 32))
        road = np.zeros((1, 2, 32, 32), np.float32)
        road[:, 1] = 1
        road[:, 1, 8:24] = 0
        road[:, 0, 8:24] = 1
        masks = decode(road, road, t, 'yolop')
        self.assertFalse(masks.any())

    def test_lane_decision_differs_by_model(self):
        t = Transform(32,32,32,32,0,0,32,32)
        road = np.zeros((1,2,32,32), np.float32)
        lane = np.full((1,1,32,32), .5, np.float32)
        self.assertFalse(decode(road,lane,t,'yolopv2')[1].any())
        lane[:, :, :, 16:] = .51
        self.assertEqual(int(decode(road,lane,t,'yolopv2')[1].sum()), 512)
        two = np.concatenate([lane+.01, lane], axis=1)
        self.assertFalse(decode(road,two,t,'yolop')[1].any())

    def test_restore_asymmetric_padding_and_original_dimensions(self):
        _, t = prepare(np.zeros((9, 31, 3), np.uint8), 'yolopv2', (32,32))
        road = np.zeros((1,2,32,32), np.float32)
        road[:,1,t.top:t.top+t.resized_height] = 1
        lane = road[:,1:2].copy()
        masks = decode(road,lane,t,'yolopv2')
        self.assertEqual(masks.shape,(2,9,31))
        self.assertTrue(masks.all())

    def test_lossless_mask_storage_nonbyte_width(self):
        masks = np.random.default_rng(10).integers(0,2,(2,9,31)).astype(bool)
        np.testing.assert_array_equal(unpack(pack(masks),31,9)[0], masks)

    def test_nonfinite_or_wrong_head_rejected(self):
        t = Transform(32,32,32,32,0,0,32,32)
        road = np.zeros((1,2,32,32), np.float32)
        with self.assertRaises(ValueError): decode(road,road,t,'yolopv2')
        road[0,0,0,0] = np.nan
        with self.assertRaises(ValueError): decode(road,road,t,'yolop')

    def test_invalid_model_and_input_rejected(self):
        image = np.zeros((32,32,3),np.uint8)
        with self.assertRaises(ValueError): prepare(image,'other')
        with self.assertRaises(ValueError): prepare(image.astype(float),'yolop')
        with self.assertRaises(ValueError): prepare(image,'yolop',(31,32))

    def test_candidate_spacing_avoids_repeating_same_moment(self):
        from .road_report import candidates
        frames=[{'index':i,'difference':1-i/1000} for i in range(1000)]
        result=candidates(frames,20,8)
        self.assertEqual([x['index'] for x in result],list(range(0,480,60)))

    def test_model_agreement_is_not_ground_truth(self):
        from .road_report import mask_iou
        a=np.zeros((10,10),bool)
        b=a.copy()
        self.assertEqual(mask_iou(a,b),1)
        a[5:]=True
        self.assertEqual(mask_iou(a,b),0)


if __name__=='__main__':
    unittest.main()
