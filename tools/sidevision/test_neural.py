import unittest
from unittest.mock import patch
import numpy as np
from .neural_features import (CausalHistory, INPUT_SHAPES, SCHEMA, TIMES, candidate_plan, frame_features)
from .neural_data import MotionTargets


def inputs():
    return {k: np.zeros(v, np.float32) for k, v in INPUT_SHAPES.items()}


def pose(yaw=0, speed=10):
    def xyz(x, y, z):
        return dict(x=x, y=y, z=z, xStd=.01, yStd=.01, zStd=.01, valid=True)
    return {'inputsOK': True, 'sensorsOK': True, 'posenetOK': True,
            'orientationNED': xyz(0, 0, yaw), 'velocityDevice': xyz(speed, 0, 0)}


class NeuralTest(unittest.TestCase):
    def test_history_resets_gap_and_duplicate(self):
        h = CausalHistory()
        f = {k: v[0] if k != 'base_plan' else v for k, v in inputs().items()}
        for i in range(3):
            self.assertIsNone(h.push(i*2, i*100_000_000, f))
        self.assertIsNotNone(h.push(6, 300_000_000, f))
        self.assertIsNone(h.push(6, 300_000_000, f))
        self.assertIsNone(h.push(12, 600_000_000, f))

    def test_pose_target_straight_and_world_rotation(self):
        for yaw in (0, 1.2):
            samples = [(i*50_000_000, pose(yaw)) for i in range(202)]
            target = MotionTargets(samples).at(0, [0, 0, 0])
            np.testing.assert_allclose(target[:, 0], TIMES*10, atol=1e-5)
            np.testing.assert_allclose(target[:, 1], 0, atol=1e-5)
            np.testing.assert_allclose(target[:, 2], 10, atol=1e-5)

    def test_positive_yaw_is_right_in_frd(self):
        samples = [(i*50_000_000, pose(i*.05*.1)) for i in range(202)]
        result = MotionTargets(samples).at(0, [0, 0, 0])
        self.assertGreater(result[-1, 1], 40)
        self.assertGreater(result[-1, 0], 80)

    def test_future_pose_gap_invalid_and_missing_horizon(self):
        samples = [(i*50_000_000, pose()) for i in range(202)]
        for broken in (samples[:50]+samples[54:], samples[:150]):
            with self.assertRaises(ValueError):
                MotionTargets(broken).at(0, [0, 0, 0])
        samples[100][1]['sensorsOK'] = False
        with self.assertRaisesRegex(ValueError, 'quality'):
            MotionTargets(samples).at(0, [0, 0, 0])

    def test_candidate_never_enables_control_and_rejects_stale_version(self):
        base = np.stack([TIMES*10, TIMES*0, TIMES*0+10], axis=1)
        delta = np.zeros_like(base)
        good = candidate_plan(base, delta, 1, 10, 100, 'a', 'a')
        self.assertTrue(good['candidate_available'])
        self.assertFalse(good['control_enabled'])
        self.assertNotIn('action', good)
        self.assertFalse(candidate_plan(base, delta, 1, 10, 300_000_010, 'a', 'a')['candidate_available'])
        self.assertFalse(candidate_plan(base, delta, 1, 10, 100, 'a', 'b')['candidate_available'])
        self.assertFalse(candidate_plan(base, delta, 1, 100, 10, 'a', 'a')['candidate_available'])
        delta[3, 2] = np.nan
        self.assertFalse(candidate_plan(base, delta, 1, 10, 100, 'a', 'a')['candidate_available'])

    def test_future_context_rejected(self):
        state = {'alignment': {'model': 'same_frame', 'car_age_ms': -1, 'model_publish_delay_ms': 0}, 'car': {}}
        geometry = {'valid': True, 'width': 10, 'height': 10}
        with self.assertRaisesRegex(ValueError, 'future'):
            frame_features(state, [], np.zeros((2, 10, 10)), geometry, 10, 10)

    def test_shadow_missing_mismatched_inputs_and_slow_inference(self):
        from .neural_runtime import ShadowAdapter
        adapter=ShadowAdapter(lambda _:np.zeros((33,3),np.float32),'a')
        f={k:v[0] if k!='base_plan' else v for k,v in inputs().items()}
        f['base_plan'][:,2]=10
        def observe(i):
            t=1_000_000_000+i*100_000_000
            return adapter.observe(route='drive',frame_id=i*2,timestamp_ns=t,now_ns=t+10_000_000,
                state={'frame_id':i*2,'timestamp':t},detections=[],masks=None,geometry={},width=10,height=10,
                perception_fingerprint='a',yolo_frame_id=i*2,road_frame_id=i*2)
        with patch('tools.sidevision.neural_runtime.frame_features',return_value=f):
            for i in range(3):self.assertFalse(observe(i)['candidate_available'])
            with patch('tools.sidevision.neural_runtime.time.monotonic_ns',side_effect=[0,300_000_000]):
                self.assertEqual(observe(3)['reason'],'stale_or_future_frame')
        with patch('tools.sidevision.neural_runtime.frame_features',side_effect=KeyError('missing')):
            self.assertEqual(observe(4)['reason'],'fusion_unavailable')
        result=adapter.observe(route='drive',frame_id=0,timestamp_ns=0,now_ns=0,state={'frame_id':0,'timestamp':0},
            detections=[],masks=None,geometry={},width=10,height=10,perception_fingerprint='a',yolo_frame_id=1,road_frame_id=0)
        self.assertEqual(result['reason'],'frame_identity_mismatch')

    def test_network_identity_then_perception_gradients(self):
        from .neural_train import _torch, tensor_inputs, predict
        from .neural_model import FusionNetwork
        torch = _torch()
        torch.manual_seed(2)
        model = FusionNetwork()
        source = {k: np.ones((2, *shape), np.float32)*.1 for k, shape in INPUT_SHAPES.items()}
        source['targets'] = source['base_plan']+1
        args = tensor_inputs(torch, source, slice(None))
        p, delta = model(*args)
        self.assertTrue(torch.equal(p, args[-1]))
        self.assertTrue(torch.equal(delta, torch.zeros_like(delta)))
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        for _ in range(2):
            loss = (model(*args)[0]-1).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertGreater(float(model.objects[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.road[0].weight.grad.abs().sum()), 0)
        before = source['objects'].copy()
        predict(model.eval(), source, torch, 'objects')
        np.testing.assert_array_equal(source['objects'], before)


if __name__ == '__main__':
    unittest.main()
