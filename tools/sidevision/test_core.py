import unittest
from .core import Tracker, percentile


def det(x=0, cls=2):
    return {'box':[x,0,x+100,100], 'class_id':cls, 'confidence':.9, 'label':'car'}


class TrackingTest(unittest.TestCase):
    def test_motion_gap_and_expiry(self):
        t=Tracker()
        a=t.update([det()],0)[0]
        b=t.update([det(10)],.1)[0]
        self.assertEqual(a['track_id'],b['track_id'])
        self.assertEqual(b['first_seen_s'],0)
        self.assertEqual(t.update([], .2), [])
        self.assertNotEqual(t.update([det(10)],1)[0]['track_id'],a['track_id'])

    def test_class_and_one_to_one(self):
        t=Tracker()
        a=t.update([det()],0)[0]
        b=t.update([det(1),det(2),det(0,7)],.1)
        self.assertEqual(len({x['track_id'] for x in b}),3)
        self.assertNotEqual(b[2]['track_id'],a['track_id'])

    def test_percentile(self):
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([10],.95),10)
        self.assertEqual(percentile([0,100],.95),95)


if __name__=='__main__': unittest.main()
