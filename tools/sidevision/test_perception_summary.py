import unittest
import numpy as np
from .perception_summary import summarize,SCHEMA

class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.boxes=np.zeros((1,300,6),np.float32);self.road=np.zeros((1,2,416,640),np.float32)
    def test_raw_category_kept_before_profile_filter(self):
        self.boxes[0,0]=[0,0,640,640,.8,0]
        r=summarize(self.boxes,self.road,self.road);self.assertEqual(r['schema'],SCHEMA)
        np.testing.assert_allclose(r['values'][:6],[.1,.5,.5,1.,1.,.8],atol=1e-7)
        self.assertFalse(r['vehicle_control_enabled']);self.assertEqual(len(r['values']),164)
    def test_mask_logits_retained_instead_of_boolean_mask(self):
        self.road[:,0]=.3;self.road[:,1]=.7
        values=summarize(self.boxes,self.road,self.road)['values']
        np.testing.assert_allclose(values[36:],.4,atol=1e-6)
    def test_nonfinite_or_wrong_shape_rejected(self):
        self.boxes[0,0,0]=np.nan
        with self.assertRaises(ValueError):summarize(self.boxes,self.road,self.road)
        with self.assertRaises(ValueError):summarize(np.zeros((1,4,6)),self.road[:,:,::2],self.road)

if __name__=='__main__':unittest.main()
