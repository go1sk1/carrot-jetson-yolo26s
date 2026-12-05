"""Keep aiortc 1.15.0's rate-window expiry bounded after a wall-clock jump.

Only the observer process installs this compatibility adapter. It preserves the
upstream counter state, rates, RTP timestamps and NTP clock. No dependency files
are edited. A gap beyond a full ring expires every bucket in one bounded pass.
"""


def install_rate_guard():
    import aiortc
    from aiortc.rate import RateCounter

    if aiortc.__version__ != '1.15.0':
        raise RuntimeError('Rate-window adapter requires tested aiortc 1.15.0')
    original = RateCounter._erase_old
    if getattr(original, '_sidevision_bounded_expiry', False):
        return

    def erase_old(counter, now_ms):
        new_origin = now_ms - counter._window_size + 1
        origin = counter._origin_ms
        if origin is not None and new_origin - origin >= counter._window_size:
            # Exactly equivalent to repeatedly clearing the ring, including its
            # resulting index. Work is O(window), not O(elapsed milliseconds).
            for bucket in counter._buckets:
                bucket.count = bucket.value = 0
            counter._total.count = counter._total.value = 0
            counter._origin_index = (
                counter._origin_index + new_origin - origin
            ) % counter._window_size
            counter._origin_ms = new_origin
        else:
            original(counter, now_ms)

    erase_old._sidevision_bounded_expiry = True
    RateCounter._erase_old = erase_old
