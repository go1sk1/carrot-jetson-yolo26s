import copy
from pathlib import Path
import unittest
import numpy as np
from .control_adapter import adapt, base_plan, SCHEMA, TIMES
from .control_replay import native_functions


class ControlAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = native_functions()

    def setUp(self):
        plan = np.zeros((1, 33, 15)); plan[0, :, 0] = 10 * TIMES; plan[0, :, 3] = 10
        self.output = {'plan': plan, 'action': np.zeros((1, 2)), 'other': object()}
        self.packet = {'schema': SCHEMA, 'frame_id': 10, 'timestamp_ns': 100,
            'perception_fingerprint': 'test', 'base_plan': base_plan(plan[0]).tolist(),
            'plan': base_plan(plan[0]).tolist()}
        self.kw = dict(simulation=True, frame_id=10, timestamp_ns=100, now_ns=100,
            fingerprint='test', v_ego=10, lat_action_t=.25, long_action_t=.5, stopping_speed=.05,
            get_accel=self.native['get_accel_from_plan'], get_curvature=self.native['get_curvature_from_plan'])

    def candidate(self):
        p = np.array(self.packet['plan']); p[:, 1] += .01 * TIMES ** 2
        p[:, 2] -= .05 * TIMES
        self.packet['plan'] = p.tolist()

    def test_zero_residual_is_exact_identity(self):
        result, status = adapt(self.output, self.packet, **self.kw)
        self.assertIs(result, self.output); self.assertEqual(status['reason'], 'zero_residual')

    def test_vehicle_mode_never_applies_even_with_valid_packet(self):
        self.candidate(); self.kw['simulation'] = False
        result, status = adapt(self.output, self.packet, **self.kw)
        self.assertIs(result, self.output); self.assertFalse(status['vehicle_control_enabled'])
        self.assertEqual(status['reason'], 'vehicle_policy_not_released')

    def test_native_action_and_plan_both_receive_residual(self):
        self.candidate(); before = self.output['plan'].copy()
        result, status = adapt(self.output, self.packet, **self.kw)
        self.assertTrue(status['replay_applied']); self.assertIs(result['other'], self.output['other'])
        self.assertGreater(result['action'][0, 0], 0); self.assertLess(result['action'][0, 1], 0)
        np.testing.assert_array_equal(before, self.output['plan'])
        np.testing.assert_array_equal(self.output['action'], np.zeros((1, 2)))
        from types import SimpleNamespace
        prev = SimpleNamespace(desiredAcceleration=0, desiredCurvature=0, desiredVelocity=10)
        action = self.native['get_action_from_model'](result, prev, .25, .5, 10, 0, .05)
        self.assertGreater(action.desiredCurvature, 0); self.assertLess(action.desiredAcceleration, 0)

    def test_plan_only_model_also_changes_both_decisions(self):
        self.output.pop('action'); self.candidate()
        result, status = adapt(self.output, self.packet, **self.kw)
        self.assertTrue(status['replay_applied'])
        self.assertGreater(self.native['get_curvature_from_plan'](result['plan'][0,:,11], result['plan'][0,:,14], TIMES, 10, .25), 0)
        self.assertLess(self.native['get_accel_from_plan'](result['plan'][0,:,3], result['plan'][0,:,6], TIMES, .5)[0], 0)

    def test_future_turn_is_not_misclassified_as_reverse(self):
        self.output['plan'][0,:,0] = 20 * np.sin(TIMES/2)
        self.output['plan'][0,:,1] = 20 * (1 - np.cos(TIMES/2))
        self.packet['base_plan'] = base_plan(self.output['plan'][0]).tolist()
        self.packet['plan'] = copy.deepcopy(self.packet['base_plan'])
        self.packet['plan'][-1][2] += .1
        _, status = adapt(self.output, self.packet, **self.kw)
        self.assertTrue(status['replay_applied'])

    def test_invalid_packets_fall_back_without_mutation(self):
        self.candidate()
        mutations = [dict(frame_id=9), dict(timestamp_ns=101), dict(perception_fingerprint='wrong'),
                     dict(plan=[[0]]), dict(plan=[[float('nan')]*3]*33)]
        for update in mutations:
            with self.subTest(update=list(update)):
                result, status = adapt(self.output, {**self.packet, **update}, **self.kw)
                self.assertIs(result, self.output); self.assertFalse(status['replay_applied'])
        for now in (99, 200_000_101):
            result, _ = adapt(self.output, self.packet, **{**self.kw, 'now_ns': now})
            self.assertIs(result, self.output)

    def test_wrong_base_negative_speed_and_missing_payload(self):
        for mutation in ('base', 'negative', 'missing'):
            packet = copy.deepcopy(self.packet)
            if mutation == 'base': packet['base_plan'][1][0] += 1
            elif mutation == 'negative': packet['plan'][0][2] = -1
            else: packet = None
            result, status = adapt(self.output, packet, **self.kw)
            self.assertIs(result, self.output); self.assertFalse(status['replay_applied'])

    def test_small_position_jitter_does_not_become_large_steering_request(self):
        # First horizon interval is only 9.8 ms: centimetre jitter is not a
        # harmless path correction once differentiated into yaw rate.
        p=np.array(self.packet['plan']);p[1,1]=.02;self.packet['plan']=p.tolist()
        for with_action in (True,False):
            output=self.output if with_action else {'plan':self.output['plan']}
            result,status=adapt(output,self.packet,**self.kw)
            self.assertIs(result,output)
            self.assertEqual(status['reason'],'initial_heading_rate_discontinuity')

    def test_excessive_braking_residual_reverts_whole_output(self):
        p=np.array(self.packet['plan']);p[:,2]-=np.minimum(TIMES,2.)
        self.packet['plan']=p.tolist()
        result,status=adapt(self.output,self.packet,**self.kw)
        self.assertIs(result,self.output)
        self.assertEqual(status['reason'],'decision_delta_out_of_replay_bounds')


if __name__ == '__main__': unittest.main()
