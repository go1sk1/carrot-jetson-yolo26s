import asyncio
import time
import unittest

from tools.sidevision.wifi_view import Preview
from .test_wifi_view import frame


class LatestFrameTests(unittest.IsolatedAsyncioTestCase):
    async def test_waiting_browser_wakes_for_new_result_without_fixed_delay(self):
        p = Preview()
        p.publish(frame(received=time.monotonic()), b'one')
        state = lambda: {'state': 'receiving', 'session': 'one'}
        pending = asyncio.create_task(p.next_snapshot(state, 'one:1'))
        await asyncio.sleep(.02)
        self.assertFalse(pending.done())
        published = time.monotonic()
        p.publish(frame(index=2, received=published), b'two')
        reply = await asyncio.wait_for(pending, .1)
        self.assertEqual(reply['frame']['index'], 2)
        self.assertLess(time.monotonic() - published, .1)
        self.assertGreaterEqual(reply['server_wait_ms'], 10)

    async def test_slow_browser_gets_only_latest_image_with_matching_boxes(self):
        p = Preview()
        state = lambda: {'state': 'receiving', 'session': 'one'}
        for i in range(20):
            record = frame(index=i, received=time.monotonic())
            record['detections'][0]['box'][0] = i
            p.publish(record, str(i).encode())
        reply = await p.next_snapshot(state, 'one:0')
        self.assertEqual(reply['frame']['index'], 19)
        self.assertEqual(reply['frame']['detections'][0]['box'][0], 19)
        self.assertEqual(reply['frame']['jpeg'], 'MTk=')

    async def test_idle_heartbeat_omits_jpeg_and_keeps_original_age(self):
        p = Preview()
        p.publish(frame(received=time.monotonic() - .1), b'one')
        reply = await p.next_snapshot(lambda: {'state': 'receiving', 'session': 'one'}, 'one:1')
        self.assertTrue(reply['unchanged'])
        self.assertTrue(reply['fresh'])
        self.assertIsNone(reply['frame'])
        self.assertGreaterEqual(reply['age_ms'], 300)

    async def test_state_is_rechecked_after_wait(self):
        p = Preview()
        p.publish(frame(received=time.monotonic()), b'one')
        state = {'state': 'receiving', 'session': 'one'}
        pending = asyncio.create_task(p.next_snapshot(lambda: state, 'one:1'))
        await asyncio.sleep(.01)
        state['state'] = 'camera_waiting'
        reply = await pending
        self.assertFalse(reply['fresh'])
        self.assertIsNone(reply['frame'])

    async def test_cancelled_browser_does_not_affect_other_waiters(self):
        p = Preview()
        p.publish(frame(received=time.monotonic()), b'one')
        state = lambda: {'state': 'receiving', 'session': 'one'}
        one = asyncio.create_task(p.next_snapshot(state, 'one:1'))
        two = asyncio.create_task(p.next_snapshot(state, 'one:1'))
        await asyncio.sleep(.01)
        one.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await one
        p.publish(frame(index=2, received=time.monotonic()), b'two')
        self.assertEqual((await two)['frame']['index'], 2)

    async def test_new_session_cannot_reuse_old_frame(self):
        p = Preview()
        p.publish(frame(received=time.monotonic()), b'old')
        reply = await p.next_snapshot(lambda: {'state': 'receiving', 'session': 'two'}, 'one:0')
        self.assertIsNone(reply['frame'])
