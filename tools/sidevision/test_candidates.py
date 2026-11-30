import copy
import unittest
from .candidates import suggest_candidates


def detection(track=1,kind=2,confidence=.9):
    return {'track_id':track,'class_id':kind,'confidence':confidence,'box':[10,10,30,30]}


class CandidateTest(unittest.TestCase):
    def frames(self):
        return [{'index':i*2,'source_time_s':i/20,'image_name':None,'detections':[]} for i in range(6)]

    def test_flash_and_no_mutation(self):
        frames=self.frames();frames[2]['detections']=[detection()];before=copy.deepcopy(frames)
        result=suggest_candidates(frames)
        self.assertEqual(result[0]['frame_index'],4)
        self.assertIn('잠깐 나타났다 사라짐',result[0]['reasons'])
        self.assertEqual(before,frames)

    def test_low_confidence_and_class_change(self):
        frames=self.frames();frames[1]['detections']=[detection()]
        frames[2]['detections']=[detection(2,7,.3)]
        result=next(c for c in suggest_candidates(frames) if c['frame_index']==4)
        self.assertIn('겹치는 위치에서 종류 변경',result['reasons'])
        self.assertIn('낮은 신뢰도',result['reasons'])

    def test_stable_track_not_flash(self):
        frames=self.frames()
        for frame in frames:frame['detections']=[detection()]
        self.assertEqual(suggest_candidates(frames),[])

    def test_sparse_sampling_and_stills_not_temporal(self):
        for mode in ['sparse','still']:
            frames=self.frames();frames[2]['detections']=[detection()]
            for i,frame in enumerate(frames):
                if mode=='sparse':frame['source_time_s']=i
                else:frame['image_name']=f'{i}.png'
            self.assertEqual(suggest_candidates(frames),[])
