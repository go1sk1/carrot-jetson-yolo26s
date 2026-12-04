import unittest
from tools.sidevision import mobile_manager as manager
NONCE='b'*32

def facts():
    return {'schema': 'sidevision-maintenance-v1', 'nonce': NONCE, 'device': {'is_onroad': True, 'is_offroad': False}, 'services': {name: {'seen': True, 'valid': True, 'alive': True, 'receive_age_ms': 10.0, 'event_age_ms': 12.0, 'values': values} for name, values in {'carState': {'vEgo': 0.0, 'gearShifter': 'drive', 'standstill': True, 'gasPressed': False}, 'selfdriveState': {'enabled': False, 'active': False}, 'carControl': {'enabled': False, 'latActive': False, 'longActive': False}}.items()}}

def car(body):
    return body['services']['carState']['values']

class PolicyTests(unittest.TestCase):

    def blocked(self, body, code=None):
        with self.assertRaises(manager.UpdateBlocked) as caught:
            manager.maintenance_facts(body, NONCE)
        if code:
            self.assertEqual(caught.exception.code, code)

    def test_zero_speed_onroad_does_not_require_park(self):
        for gear in ['drive', 'neutral', 'reverse', 'unknown', None]:
            b = facts()
            car(b)['gearShifter'] = gear
            self.assertEqual(manager.maintenance_facts(b, NONCE), 'stationary_speed')

    def test_zero_speed_not_dependent_on_separate_standstill_flag(self):
        for flag in [False, None, True]:
            b = facts()
            car(b)['standstill'] = flag
            self.assertEqual(manager.maintenance_facts(b, NONCE), 'stationary_speed')

    def test_park_with_zero_or_missing_speed(self):
        for speed in [0.0, None]:
            b = facts()
            car(b).update(gearShifter='park', vEgo=speed)
            self.assertEqual(manager.maintenance_facts(b, NONCE), 'parked_gear')

    def test_missing_speed_park_requires_corresponding_stopped_flag(self):
        for flag in [False, None, 1]:
            b = facts()
            car(b).update(gearShifter='park', vEgo=None, standstill=flag)
            self.blocked(b, 'stationary_unconfirmed')

    def test_park_never_overrides_positive_or_reverse_motion(self):
        for speed in [0.01, -0.01, 0.1, -1.0, 30.0]:
            b = facts()
            car(b).update(gearShifter='park', vEgo=speed)
            self.blocked(b, 'vehicle_moving')

    def test_zero_tolerance_preserved(self):
        for speed in [0.0, 0.009999, -0.009999]:
            b = facts()
            car(b)['vEgo'] = speed
            self.assertEqual(manager.maintenance_facts(b, NONCE), 'stationary_speed')

    def test_malformed_speed_not_converted_to_zero(self):
        for value in [True, False, '0', float('nan'), float('inf')]:
            for gear in ['park', 'drive']:
                b = facts()
                car(b).update(vEgo=value, gearShifter=gear)
                self.blocked(b, 'invalid_vehicle_speed')

    def test_unknown_speed_without_park_rejected(self):
        for gear in [None, 'unknown', 'P', 1, True, 'neutral']:
            b = facts()
            car(b).update(vEgo=None, gearShifter=gear)
            self.blocked(b, 'stationary_unconfirmed')

    def test_onroad_flags_do_not_override_original_vehicle_facts(self):
        for mode in [{}, {'is_onroad': True, 'is_offroad': True}, {'is_onroad': False, 'is_offroad': False}, None]:
            b = facts()
            b['device'] = mode
            self.assertEqual(manager.maintenance_facts(b, NONCE), 'stationary_speed')
            car(b)['vEgo'] = 2.0
            self.blocked(b, 'vehicle_moving')

    def test_explicit_offroad_remains_available_without_car_messages(self):
        b = facts()
        b.update(device={'is_offroad': True, 'is_onroad': False}, services={})
        self.assertEqual(manager.maintenance_facts(b, NONCE), 'offroad')

    def test_park_does_not_relax_any_service_health_flag(self):
        for name in facts()['services']:
            for key in ['seen', 'valid', 'alive']:
                for value in [False, None, 1]:
                    b = facts()
                    car(b)['gearShifter'] = 'park'
                    b['services'][name][key] = value
                    self.blocked(b, 'stale_vehicle_state')

    def test_park_does_not_relax_original_age_limits(self):
        for name in facts()['services']:
            for key in ['receive_age_ms', 'event_age_ms']:
                for value in [250.0, -1.0, None, True, float('nan'), float('inf')]:
                    b = facts()
                    car(b)['gearShifter'] = 'park'
                    b['services'][name][key] = value
                    self.blocked(b, 'stale_vehicle_state')

    def test_accelerator_must_be_explicitly_released(self):
        for value in [True, None, 0]:
            b = facts()
            car(b).update(gearShifter='park', gasPressed=value)
            self.blocked(b, 'accelerator_pressed')

    def test_all_assistance_flags_must_be_explicitly_disengaged(self):
        for name in ['selfdriveState', 'carControl']:
            for key in facts()['services'][name]['values']:
                for value in [True, None, 0]:
                    b = facts()
                    car(b)['gearShifter'] = 'park'
                    b['services'][name]['values'][key] = value
                    self.blocked(b, 'assistance_engaged')

    def test_nonce_schema_and_malformed_values_rejected(self):
        for key in ['nonce', 'schema']:
            b = facts()
            b[key] = 'bad'
            self.blocked(b, 'invalid_vehicle_state')
        for name in facts()['services']:
            b = facts()
            b['services'][name]['values'] = None
            self.blocked(b)

    def test_stop_hold_restarts_after_motion_or_stale_sample(self):
        for code in ['vehicle_moving', 'stale_vehicle_state', 'assistance_engaged']:
            now = [0.0]
            calls = []

            def sample():
                calls.append(now[0])
                if now[0] >= 1:
                    raise manager.UpdateBlocked(code, 'injected')
                return 'stationary_speed'
            gate = manager.MaintenanceGate(sample, lambda: now[0], lambda d: now.__setitem__(0, now[0] + d))
            with self.assertRaises(manager.UpdateBlocked):
                gate()
            self.assertIsNone(gate.last)
            gate.sample = lambda: 'parked_gear'
            start = now[0]
            gate()
            self.assertGreaterEqual(now[0] - start, 3.0)

if __name__=='__main__':unittest.main()
