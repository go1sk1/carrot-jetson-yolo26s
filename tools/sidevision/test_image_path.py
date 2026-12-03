"""Recognition-preserving image path regressions for CPU latency changes."""
import unittest
import cv2
import numpy as np

from . import native_trt,road


class ImagePathTests(unittest.TestCase):
    def test_every_uint8_value_matches_original_normalization_exactly(self):
        channel=np.tile(np.arange(256,dtype=np.uint8),(256,1))
        bgr=np.stack([channel,np.flipud(channel.T),255-channel],axis=-1)
        rgb=bgr[:,:,::-1].astype(np.float32)/255.
        value,_=native_trt.prepare(bgr,256)
        np.testing.assert_array_equal(value,np.ascontiguousarray(rgb.transpose(2,0,1)[None]))
        for model in ('yolop','yolopv2'):
            expected=rgb
            if model=='yolop':expected=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            tensor,_=road.prepare(bgr,model,(256,256))
            np.testing.assert_array_equal(tensor,np.ascontiguousarray(expected.transpose(2,0,1)[None]))

    def test_direct_buffers_match_allocated_path_after_resize_and_padding(self):
        image=np.random.default_rng(5).integers(0,256,(91,123,3),dtype=np.uint8)
        for model in ('detector','yolop','yolopv2'):
            call=(lambda out=None:native_trt.prepare(image,128,out=out)) if model=='detector' else (lambda out=None:road.prepare(image,model,(96,128),out=out))
            expected,transform=call()
            storage=np.full_like(expected,np.nan)
            actual,actual_transform=call(storage)
            self.assertIs(actual,storage)
            self.assertEqual(transform,actual_transform)
            np.testing.assert_array_equal(actual,expected)
            with self.assertRaises(ValueError):call(storage.astype(np.float16))
            with self.assertRaises(ValueError):call(storage[:,:,:,:-1])
            storage.flags.writeable=False
            with self.assertRaises(ValueError):call(storage)

    def test_two_class_masks_match_argmax_with_padding_resize_and_ties(self):
        rng=np.random.default_rng(42)
        for dtype in (np.float16,np.float32):
            t=road.Transform(93,61,32,22,0,5,32,32)
            logits=rng.normal(size=(1,2,32,32)).astype(dtype)
            logits[:,:,12:15]=.5
            restored=np.stack([cv2.resize(c.astype(np.float32),(93,61),interpolation=cv2.INTER_LINEAR) for c in logits[0,:,5:27]])
            expected=restored.argmax(0)==1
            masks=road.decode(logits,logits,t,'yolop')
            np.testing.assert_array_equal(masks,np.stack([expected,expected]))
        tied=np.ones((1,2,32,32),np.float32)
        self.assertFalse(road.decode(tied,tied,t,'yolop').any())


if __name__=='__main__':unittest.main()
