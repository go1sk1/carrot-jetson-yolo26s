import unittest
from .research_sampling import ResearchSampler
from .perception_summary import SCHEMA

def row(i,brake=False,route='r',**car):
    packet=dict(available=True,vehicle_control_enabled=False,frame_id=i,route_id=route,epoch='e',
                state={'car':dict(vEgo=10.,brakePressed=brake,gasPressed=False,**car)})
    return dict(received_monotonic_s=i*.2,source_frame_id=i,session='s',route_id=route,
        perception_features={'schema':SCHEMA,'available':True,'values':[0.]*164,'vehicle_control_enabled':False},
        shadow_decision={'vehicle_control_enabled':False,'source_context':packet})

class SamplingTests(unittest.TestCase):
    def test_periodic_normal_examples_are_bounded(self):
        s=ResearchSampler(True);events=[]
        for i in range(1601):
            if 'research_normal_reference' in s.update(row(i)):events.append(i*.2)
        self.assertEqual(events,[10.,310.])
    def test_driver_input_is_a_context_example_not_a_false_positive(self):
        s=ResearchSampler(True);self.assertEqual(s.update(row(0)),[])
        self.assertEqual(s.update(row(1,True)),['research_driver_input_context'])
        s.update(row(2));self.assertEqual(s.update(row(3,True)),[])
    def test_no_invented_steering_override_when_field_absent(self):
        s=ResearchSampler(True);s.update(row(0,steeringAngleDeg=0))
        self.assertEqual(s.update(row(1,steeringAngleDeg=30)),[])
    def test_no_edge_on_first_packet_or_gap(self):
        s=ResearchSampler(True);self.assertEqual(s.update(row(0,True)),[])
        s.update(row(1));self.assertEqual(s.update(row(20,True)),[])
    def test_missing_frame_route_or_features_does_not_sample(self):
        for kind in ('route','frame','features'):
            s=ResearchSampler(True);s.update(row(0));r=row(1,True)
            if kind=='route':r['route_id']=None
            elif kind=='frame':r['shadow_decision']['source_context']['frame_id']=999
            else:r['perception_features']=None
            self.assertEqual(s.update(r),[])
    def test_disabled_is_noop(self):
        s=ResearchSampler();s.update(row(0));self.assertEqual(s.update(row(1,True)),[])
    def test_gpu_gaps_do_not_starve_reference_sampling(self):
        s=ResearchSampler(True);s.update(row(0))
        self.assertEqual(s.update(row(20,True)),[])
        self.assertEqual(s.update(row(50,True)),['research_normal_reference'])
    def test_invalid_feature_values_do_not_sample(self):
        s=ResearchSampler(True);s.update(row(0));r=row(50)
        r['perception_features']['values'][0]=float('nan')
        self.assertEqual(s.update(r),[])
    def test_new_route_starts_new_reference_interval(self):
        s=ResearchSampler(True);s.update(row(0));self.assertEqual(s.update(row(50,route='new')),[])
        self.assertEqual(s.update(row(100,route='new')),['research_normal_reference'])

if __name__=='__main__':unittest.main()
