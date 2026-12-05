"""CPU-only regressions against the device's actual pinned aiortc dependency."""
import asyncio
import random
import sys
import time
import unittest
import aiortc
from aiortc import RTCPeerConnection
from aiortc.rate import RateCounter, RemoteBitrateEstimator
from aiohttp import ClientSession, web

# The caller loads the reviewed guard module without installing dependencies.
from tools.sidevision.webrtc_rate_guard import install_rate_guard

ORIGINAL = RateCounter._erase_old


class ReferenceCounter(RateCounter):
    _erase_old = ORIGINAL


def state(counter):
    return (counter._origin_ms, counter._origin_index,
            counter._total.count, counter._total.value,
            [(b.count, b.value) for b in counter._buckets])


class GuardTests(unittest.TestCase):
    def setUp(self):
        RateCounter._erase_old = ORIGINAL

    def tearDown(self):
        RateCounter._erase_old = ORIGINAL

    def test_original_clock_jump_reproduces_unbounded_work(self):
        counter = ReferenceCounter(1000)
        counter.add(500, 10000)
        steps = 0
        def trace(frame, event, arg):
            nonlocal steps
            if frame.f_code is ORIGINAL.__code__ and event == 'line':
                steps += 1
                if steps > 10000:
                    raise RuntimeError('unbounded expiry reproduced')
            return trace
        sys.settrace(trace)
        try:
            with self.assertRaisesRegex(RuntimeError, 'unbounded expiry'):
                counter.rate(10000 + 466 * 86400000)
        finally:
            sys.settrace(None)
        self.assertEqual(steps, 10001)

    def test_random_traces_identical_to_upstream(self):
        install_rate_guard()
        for window in (1, 2, 7, 1000):
            rng = random.Random(813 + window)
            old, new = ReferenceCounter(window), RateCounter(window)
            now = 100000
            for i in range(350):
                now += rng.choice((0, 1, 2, window - 1, window, window * 3 + 7))
                if rng.random() < .7:
                    value = rng.randrange(1501)
                    old.add(value, now); new.add(value, now)
                self.assertEqual(old.rate(now), new.rate(now))
                self.assertEqual(state(old), state(new))

    def test_long_jump_preserves_ring_index_and_subsequent_rates(self):
        install_rate_guard()
        for window in (1, 7, 1000):
            old, new = ReferenceCounter(window), RateCounter(window)
            for counter in (old, new):
                counter.add(900, 10000)
                counter.add(1200, 10000 + window + 3)
            short_jump = 2 * window + 5
            extra = window * 40_000_000
            old_now = 10000 + window + 3 + short_jump
            new_now = old_now + extra
            started = time.monotonic()
            self.assertIsNone(new.rate(new_now))
            self.assertLess(time.monotonic() - started, .25)
            self.assertIsNone(old.rate(old_now))
            for delta in (0, 1, 10, window + 1):
                old.add(500, old_now + delta); new.add(500, new_now + delta)
                self.assertEqual(old.rate(old_now+delta), new.rate(new_now+delta))
                self.assertEqual(state(old)[1:], state(new)[1:])
                self.assertEqual(old._origin_ms + extra, new._origin_ms)

    def test_backward_clock_retains_existing_semantics(self):
        install_rate_guard()
        old, new = ReferenceCounter(1000), RateCounter(1000)
        for now in (2000, 2010, 1000, 1010, 2050, 5000):
            old.add(800, now); new.add(800, now)
            self.assertEqual(old.rate(now), new.rate(now))
            self.assertEqual(state(old), state(new))

    def test_idempotent_and_does_not_change_clock(self):
        from aiortc import clock
        before = (clock.current_ms, clock.current_ntp_time, clock.current_datetime)
        install_rate_guard(); installed = RateCounter._erase_old
        install_rate_guard()
        self.assertIs(installed, RateCounter._erase_old)
        self.assertEqual(before, (clock.current_ms, clock.current_ntp_time, clock.current_datetime))

    def test_incompatible_version_is_rejected(self):
        version = aiortc.__version__
        try:
            aiortc.__version__ = 'untested'
            with self.assertRaisesRegex(RuntimeError, 'tested aiortc'):
                install_rate_guard()
            self.assertIs(RateCounter._erase_old, ORIGINAL)
        finally:
            aiortc.__version__ = version

    def test_real_receiver_and_http_survive_time_jump(self):
        async def exercise():
            install_rate_guard()
            peer = RTCPeerConnection()
            receiver = peer.addTransceiver('video', direction='recvonly').receiver
            estimators = [v for v in vars(receiver).values() if isinstance(v, RemoteBitrateEstimator)]
            self.assertEqual(len(estimators), 1)
            estimator = estimators[0]
            app = web.Application()
            async def health(request):
                return web.json_response({'ok': True})
            app.router.add_get('/', health)
            runner = web.AppRunner(app); await runner.setup()
            site = web.TCPSite(runner, '127.0.0.1', 0); await site.start()
            port = site._server.sockets[0].getsockname()[1]
            try:
                async with ClientSession() as client:
                    now = 10000
                    for i in range(12):
                        if i == 4:
                            now += 466 * 86400000
                        estimator.add(now, (i * 21845) & 0xffffff, 1200, 42)
                        now += 83
                        async with client.get(f'http://127.0.0.1:{port}/') as response:
                            self.assertEqual(response.status, 200)
                            self.assertTrue((await response.json())['ok'])
            finally:
                await runner.cleanup(); await peer.close()
        asyncio.run(asyncio.wait_for(exercise(), timeout=5))


if __name__ == '__main__':
    unittest.main(verbosity=2)
