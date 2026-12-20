"""Network fault injection: wraps a transport and loses, duplicates or delays messages."""
from __future__ import annotations

import random
import time

from .client import http_transport


class FlakyTransport:
    """Each call may lose the request (server never sees it), lose the reply (server processed
    it, client times out), deliver the request twice, or be delayed. Counts what it did."""

    def __init__(self, drop_request=0.0, drop_reply=0.0, duplicate=0.0, delay=0.0, seed=0, inner=http_transport):
        self.p = dict(drop_request=drop_request, drop_reply=drop_reply, duplicate=duplicate)
        self.delay, self.inner, self.rng = delay, inner, random.Random(seed)
        self.counts = dict(calls=0, drop_request=0, drop_reply=0, duplicate=0)

    def __call__(self, method, url, body, timeout):
        self.counts["calls"] += 1
        if self.delay:
            time.sleep(self.rng.uniform(0, self.delay))
        if self.rng.random() < self.p["drop_request"]:
            self.counts["drop_request"] += 1
            raise TimeoutError("injected: request lost")
        if self.rng.random() < self.p["duplicate"]:
            self.counts["duplicate"] += 1
            self.inner(method, url, body, timeout)
        result = self.inner(method, url, body, timeout)
        if self.rng.random() < self.p["drop_reply"]:
            self.counts["drop_reply"] += 1
            raise TimeoutError("injected: reply lost")
        return result
