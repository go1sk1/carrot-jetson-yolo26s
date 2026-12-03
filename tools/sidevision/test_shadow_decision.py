import copy
import unittest
import numpy as np
from .shadow_model import smooth_plan, TIMES
from .shadow_decision import verify_context, compare
from .control_replay import native_functions
from .learning_events import CandidateRules


def fixture():
    series=lambda x:{'t':TIMES.tolist(),'x':np.asarray(x).tolist(),'y':[0.]*33,'z':[0.]*33}
    model={'timestamp':1_000_000_000,'mono':1_050_000_000,'position':series(TIMES*10),
           'velocity':series(np.ones(33)*10),'acceleration':series(np.zeros(33)),
           'orientation':series(np.zeros(33)),'orientationRate':series(np.zeros(33)),
           'action':{'desiredAcceleration':0.,'desiredCurvature':0.,'desiredVelocity':10.,'shouldStop':False}}
    car={'vEgo':10.,'aEgo':0.,'steeringAngleDeg':0.,'gasPressed':False,'brakePressed':False,
         'leftBlinker':False,'rightBlinker':False}
    packet={'schema':'sidevision-shadow-context-v1','vehicle_control_enabled':False,'available':True,
      'epoch':'abc','route_id':'route-a','frame_id':7,'timestamp_ns':1_000_000_000,'source_now_ns':1_150_000_000,
      'source_valid':{s:True for s in ('carState','modelV2','roadCameraState','liveCalibration')},
      'calibration':{'valid':True,'rpy':[0.,0.,0.],'height_m':1.2,'sensor':'ar0231'},
      'state':{'frame_id':7,'timestamp':1_000_000_000,'model':model,'car':car,
               'alignment':{'model':'same_frame','model_publish_delay_ms':50.,'car_age_ms':20.}}}
    row={'source_frame_id':7,'route_id':'route-a','source_timestamp_eof_ns':1_000_000_000,
         'session':'session','width':40,'height':24,'detections':[],'received_monotonic_s':1.}
    return packet,row


class ShadowTests(unittest.TestCase):
    def test_zero_residual_exact_identity(self):
        base=np.stack([TIMES*10,np.sin(TIMES),np.ones(33)*10],-1).astype(np.float32)
        np.testing.assert_array_equal(smooth_plan(base,np.zeros(8)),base)

    def test_stationary_and_initial_conditions(self):
        base=np.zeros((33,3),np.float32)
        result=smooth_plan(base,-np.ones(8))
        self.assertTrue(np.isfinite(result).all());self.assertTrue((result[:,2]>=0).all())
        np.testing.assert_array_equal(result[0],base[0])

    def test_model_shape_and_nonfinite_rejected(self):
        base=np.zeros((33,3),np.float32)
        for c in (np.zeros(7),np.full(8,np.nan),np.full(8,2.)):
            with self.assertRaises(ValueError):smooth_plan(base,c)

    def test_context_source_identity(self):
        p,r=fixture();self.assertEqual(verify_context(p,r),150.)
        for key,value in [('frame_id',8),('route_id','other'),('timestamp_ns',0),('vehicle_control_enabled',True),('source_now_ns',2_000_000_000)]:
            bad=copy.deepcopy(p);bad[key]=value
            with self.assertRaises(ValueError,msg=key):verify_context(bad,r)
        p['source_valid']['modelV2']=False
        with self.assertRaises(ValueError):verify_context(p,r)

    def test_native_context_is_required(self):
        for group in ('acceleration','orientation','orientationRate'):
            p,r=fixture();p['state']['model'][group]['z']=[0.]
            with self.assertRaises(ValueError):verify_context(p,r)
        p,r=fixture();p['state']['model']['velocity']['t'][4]+=1
        with self.assertRaises(ValueError):verify_context(p,r)

    def test_real_native_helpers_and_no_source_mutation(self):
        class Fake:
            sha256='fake'
            def predict(self,values):
                c=np.array([.2]*4+[.1]*4,dtype=np.float32)
                return smooth_plan(values['base_plan'],c),c
        p,r=fixture();before=copy.deepcopy(p)
        result=compare(Fake(),p,r,np.zeros((2,24,40),bool),native_functions())
        self.assertTrue(result['candidate_compared'])
        self.assertFalse(result['vehicle_control_enabled'])
        self.assertGreater(abs(result['delta']['acceleration_mps2']),.001)
        self.assertGreater(abs(result['delta']['curvature_per_m']),1e-7)
        self.assertEqual(p,before)

    def test_review_reason_is_not_driver_override(self):
        _,row=fixture();row['context']={'carState':{'value':{'steeringPressed':True}}}
        self.assertEqual(CandidateRules().update(row),[])
        row['shadow_decision']={'vehicle_control_enabled':False,'review_reasons':['fusion_persistent_decision_disagreement','made_up']}
        self.assertEqual(CandidateRules().update(row),['fusion_persistent_decision_disagreement'])


if __name__=='__main__':unittest.main()
