import unittest
from .shadow import candidates, lead_probability, observations


def frame(index, detections=(), model=True, prob=.9, car=None):
    return {'time':index/20, 'index':index,'detections':list(detections),
        'comma':{'model':{'leadsV3':[{'prob':prob,'probTime':0},{'prob':1.,'probTime':2}]} if model else None,
            'car':car or {'vEgo':10,'aEgo':0,'steeringAngleDeg':0}}}


def det(track=1,cls=2,box=None):
    return {'track_id':track,'class_id':cls,'label':'car' if cls==2 else 'truck',
        'confidence':.9,'box':box or [100,100,150,150]}


class ShadowTests(unittest.TestCase):
    def test_only_current_lead_not_future_hypotheses(self):
        self.assertEqual(lead_probability(frame(0,prob=.1)['comma']),.1)
        self.assertIsNone(lead_probability(frame(0,model=False)['comma']))

    def test_missing_model_is_not_yolo_only_evidence(self):
        events=candidates([frame(i,[det()],model=False) for i in range(25)],526,20)
        self.assertEqual({e['kind'] for e in events},{'sync_gap'})

    def test_context_difference_requires_persistence(self):
        events=candidates([frame(i,[det()] if i<5 else [],prob=.1) for i in range(40)],526,20)
        self.assertNotIn('yolo_context',{e['kind'] for e in events})
        events=candidates([frame(i,[det()],prob=.1) for i in range(40)],526,20)
        self.assertEqual([e['kind'] for e in events],['yolo_context'])

    def test_low_confidence_visible_box_is_described_as_weak(self):
        low={**det(),'confidence':.28}
        events=candidates([frame(i,[low]) for i in range(20)],526,20)
        weak=next(e for e in events if e['kind']=='comma_context')
        self.assertIn('확신 낮음',weak['label'])
        self.assertIn('25~35%',weak['detail'])

    def test_review_ids_do_not_depend_on_other_event_order(self):
        rows=[frame(i,[det()],prob=.1) for i in range(40)]
        original=next(e for e in candidates(rows,526,20) if e['kind']=='yolo_context')
        for row in rows: row['comma']['car']['aEgo']=-2
        changed=next(e for e in candidates(rows,526,20) if e['kind']=='yolo_context')
        self.assertEqual(original['id'],changed['id'])

    def test_clipped_tracks_not_false_fleeting_candidates(self):
        frames=[frame(i,[det()] if i<4 or i>35 else [det(2)] if 15<=i<=17 else []) for i in range(40)]
        events=candidates(frames,526,20)
        self.assertEqual([e['track_id'] for e in events if e['kind']=='short_track'],[2])

    def test_class_overlap_and_valid_car_gate(self):
        frames=[frame(i,[det(),det(2,7)]) for i in range(20)]
        self.assertIn('class_overlap',{e['kind'] for e in candidates(frames,526,20)})
        frames=[frame(i,car={'vEgo':0,'aEgo':-2,'steeringAngleDeg':300}) for i in range(20)]
        events=candidates(frames,526,20)
        self.assertFalse({'braking','steering'} & {e['kind'] for e in events})

    def test_sparse_frames_do_not_become_persistent_event(self):
        events=candidates([frame(i,[det()],prob=.1) for i in (0,20,40)],526,20)
        self.assertNotIn('yolo_context',{e['kind'] for e in events})

    def test_turning_excludes_lateral_motion_suggestion(self):
        def rows(angle):
            return [frame(i,[det(box=[80+i*5,100,140+i*5,150])],
                car={'vEgo':10,'steeringAngleDeg':angle}) for i in range(36)]
        self.assertIn('lateral_motion',{e['kind'] for e in candidates(rows(0),526,20)})
        self.assertNotIn('lateral_motion',{e['kind'] for e in candidates(rows(30),526,20)})

    def test_looped_or_reordered_inference_rejected(self):
        class Log:
            def at(self,index): return {}
        base={'index':0,'cycle':0,'source_time_s':0,'processing_ms':1,'detections':[]}
        with self.assertRaises(ValueError): observations([base,base],Log())
        with self.assertRaises(ValueError): observations([{**base,'cycle':1}],Log())


if __name__=='__main__': unittest.main()
