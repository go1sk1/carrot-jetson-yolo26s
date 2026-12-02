import copy
import unittest

from .fusion import Associator, ConsecutiveTracker, episodes, linked_metrics
from .fusion_geometry import GEOMETRY_COMMIT, GeometryLog, interpolate_path, project


def fixture(t=0, class_id=2):
    geometry={'valid':True,'rpy':[0,0,0],'height_m':1.2,'width':526,'height':330}
    p=project([30,0,1.2],geometry)
    detection={'class_id':class_id,'confidence':.9,'box':[p[0]-30,p[1]-80,p[0]+30,p[1]],'label':'car','track_id':7}
    record={'index':round(t*20),'time':t,'detections':[detection]}
    state={'frame_id':123,'model':{'mono':100_000_000,'position':{'x':[0,30,100],'y':[0,0,0],'z':[0,0,0]},
           'leadsV3':[{'x':[30],'y':[0],'xStd':[1],'yStd':[.1],'prob':.99,'probTime':0}]},
           'radar':{'mdMonoTime':100_000_000,'leadOne':{'status':True,'dRel':28.48,'yRel':0,'vRel':-2,'radar':True}},
           'alignment':{'radar':'same_model','radar_mono_ns':110_000_000}}
    return record,state,geometry


class FusionTests(unittest.TestCase):
    def frame(self, a, t=0):
        r,s,g=fixture(t)
        return a.frame(r,s,g,526,330)

    def test_projection_axes_and_behind_camera(self):
        g=fixture()[2]
        self.assertEqual(project([10,0,0],g),[263,165])
        self.assertGreater(project([10,1,1],g)[0],263)
        self.assertGreater(project([10,1,1],g)[1],165)
        self.assertIsNone(project([-1,0,0],g))
        g['rpy']=[0,0,.05]
        self.assertGreater(project([10,0,0],g)[0],263)

    def test_no_path_extrapolation_or_non_monotonic_repair(self):
        p={'x':[0,10],'y':[0,2],'z':[0,1]}
        self.assertEqual(interpolate_path(p,5),[1,.5])
        self.assertIsNone(interpolate_path(p,20))
        p['x']=[10,0]
        self.assertIsNone(interpolate_path(p,5))

    def test_confirmation_and_metric_provenance(self):
        a=Associator()
        rows=[self.frame(a,n*.05) for n in range(4)]
        self.assertTrue(all(r['metrics'] is None for r in rows[:3]))
        self.assertEqual(rows[-1]['reason'],'associated')
        self.assertAlmostEqual(rows[-1]['metrics']['gap_over_closing_speed_s'],14.24)
        self.assertFalse(rows[-1]['metrics']['is_independent_yolo_measurement'])
        self.assertFalse(rows[-1]['hypothesis']['identity_confirmed'])

    def test_gap_and_missing_detection_revoke_metrics(self):
        a=Associator()
        for n in range(4): self.frame(a,n*.05)
        r=self.frame(a,.30)
        self.assertEqual(r['reason'],'confirming')
        self.assertIsNone(r['metrics'])
        r,s,g=fixture(.35);r['detections']=[]
        self.assertIsNone(a.frame(r,s,g,526,330)['metrics'])

    def test_duplicate_boxes_abstain(self):
        r,s,g=fixture();r['detections'].append(copy.deepcopy(r['detections'][0]))
        self.assertEqual(Associator().frame(r,s,g,526,330)['reason'],'ambiguous_boxes')

    def test_current_lead_only(self):
        r,s,g=fixture();s['model']['leadsV3'][0]['probTime']=2
        self.assertEqual(Associator().frame(r,s,g,526,330)['reason'],'no_current_lead')

    def test_uncertainty_and_clipped_boxes_abstain(self):
        r,s,g=fixture();s['model']['leadsV3'][0]['yStd']=[2]
        self.assertEqual(Associator().frame(r,s,g,526,330)['reason'],'lead_uncertain')
        r,s,g=fixture();r['detections'][0]['box'][0]=0
        self.assertEqual(Associator().frame(r,s,g,526,330)['reason'],'no_box_match')

    def test_radar_must_explicitly_link_same_model(self):
        r,s,g=fixture();s['radar']['mdMonoTime']=10
        self.assertIsNone(linked_metrics(s,30,0)[0])
        r,s,g=fixture();s['alignment']['radar']='preceding'
        self.assertIsNone(linked_metrics(s,30,0)[0])
        r,s,g=fixture();s['alignment']['radar_mono_ns']=90_000_000
        self.assertIsNone(linked_metrics(s,30,0)[0])

    def test_radar_sign_offset_and_disagreement(self):
        r,s,g=fixture();s['radar']['leadOne']['yRel']=-1
        self.assertIsNotNone(linked_metrics(s,30,1)[0])
        self.assertIsNone(linked_metrics(s,30,-1)[0])
        self.assertIsNone(linked_metrics(s,50,1)[0])

    def test_closing_reference_absent_for_receding_vehicle(self):
        r,s,g=fixture();s['radar']['leadOne']['vRel']=2
        self.assertIsNone(linked_metrics(s,30,0)[0]['gap_over_closing_speed_s'])

    def test_label_change_preserves_only_unique_observation(self):
        a=Associator()
        first=self.frame(a)
        r,s,g=fixture(.05,7)
        changed=a.frame(r,s,g,526,330)
        self.assertEqual(first['hypothesis']['track_id'],changed['hypothesis']['track_id'])
        self.assertEqual(changed['detections'][0]['class_id'],7)

    def test_competing_track_assignments_start_new_ids(self):
        tracker=ConsecutiveTracker();d=fixture()[0]['detections'][0]
        old=tracker.update([d],0)[0]['fusion_track_id']
        ds=tracker.update([d,copy.deepcopy(d)],.05)
        self.assertTrue(all(x['fusion_track_id']!=old for x in ds))
        self.assertNotEqual(ds[0]['fusion_track_id'],ds[1]['fusion_track_id'])

    def test_model_jump_resets_confirmation(self):
        a=Associator()
        for n in range(4): self.frame(a,n*.05)
        r,s,g=fixture(.2);s['model']['leadsV3'][0]['x']=[35]
        f=a.frame(r,s,g,526,330)
        self.assertNotEqual(f['reason'],'associated')
        self.assertIsNone(f['metrics'])

    def test_geometry_gate_preceding_and_invalid_revocation(self):
        log=GeometryLog.__new__(GeometryLog)
        log.commit=GEOMETRY_COMMIT;log.device_type='tizi'
        log.cameras={1:{'valid':True,'sensor':'ox03c10','timestamp':1_100_000_000}}
        log.calibrations=[(1_000_000_000,{'valid':True,'status':'calibrated','rpy':[0,0,0],'height_values':[1.2]})]
        log.times=[1_000_000_000]
        self.assertTrue(log.at(1,1_100_000_000,526,330)['valid'])
        self.assertFalse(log.at(1,900_000_000,526,330)['valid'])
        log.calibrations.append((1_050_000_000,{'valid':False,'status':'invalid','rpy':[0,0,0],'height_values':[1.2]}))
        log.times.append(1_050_000_000)
        self.assertFalse(log.at(1,1_100_000_000,526,330)['valid'])
        log.commit='unknown'
        self.assertFalse(log.at(1,1_100_000_000,526,330)['valid'])

    def test_episode_closes_when_association_disappears(self):
        a=Associator();rows=[self.frame(a,n*.05) for n in range(8)]
        r,s,g=fixture(.4);r['detections']=[];rows.append(a.frame(r,s,g,526,330))
        es=episodes(rows)
        self.assertEqual(len(es),1)
        self.assertEqual(es[0]['frames'],5)
        self.assertAlmostEqual(es[0]['end'],.35)


if __name__=='__main__':
    unittest.main()
