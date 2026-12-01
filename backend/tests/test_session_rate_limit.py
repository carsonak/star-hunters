"""Tests for signed anonymous session tokens and the layered cold-miss limiter."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.services.backend_service import (
    DEFAULT_COLD_MISS_RATE_LIMIT_PER_MIN,
    DEFAULT_GLOBAL_COLD_MISS_RATE_LIMIT_PER_MIN,
    DEFAULT_IP_AGGREGATE_COLD_MISS_RATE_LIMIT_PER_MIN,
    ColdMissRateLimiter,
)
from app.services.session_token import SESSION_HEADER, SessionTokenSigner


class SessionTokenTests(unittest.TestCase):
    def test_roundtrip_tamper_and_expiry(self) -> None:
        signer = SessionTokenSigner(secret=b"k" * 32, ttl_seconds=100)
        token = signer.mint(now=1000)
        sid = signer.verify(token, now=1050)
        self.assertIsNotNone(sid)
        self.assertIn(sid, token)
        self.assertIsNone(signer.verify(token, now=1200))  # expired
        self.assertIsNone(signer.verify(token[:-1] + ("0" if token[-1] != "0" else "1"), now=1050))
        self.assertIsNone(signer.verify(None))
        self.assertIsNone(signer.verify("garbage"))
        other = SessionTokenSigner(secret=b"z" * 32)
        self.assertIsNone(other.verify(token, now=1050))  # foreign key


class LayeredLimiterTests(unittest.TestCase):
    def test_default_limits_are_strictly_nested(self) -> None:
        self.assertLess(
            DEFAULT_COLD_MISS_RATE_LIMIT_PER_MIN, DEFAULT_IP_AGGREGATE_COLD_MISS_RATE_LIMIT_PER_MIN
        )
        self.assertLess(
            DEFAULT_IP_AGGREGATE_COLD_MISS_RATE_LIMIT_PER_MIN,
            DEFAULT_GLOBAL_COLD_MISS_RATE_LIMIT_PER_MIN,
        )

    def test_nat_room_sessions_do_not_starve_each_other(self) -> None:
        limiter = ColdMissRateLimiter(2, ip_aggregate_limit_per_min=100)
        for sid in ("a", "b", "c"):
            self.assertTrue(limiter.allow("1.1.1.1", session_id=sid)[0])
            self.assertTrue(limiter.allow("1.1.1.1", session_id=sid)[0])
            self.assertFalse(limiter.allow("1.1.1.1", session_id=sid)[0])

    def test_tokenless_clients_use_strict_ip_bucket(self) -> None:
        limiter = ColdMissRateLimiter(2, ip_aggregate_limit_per_min=100)
        self.assertTrue(limiter.allow("2.2.2.2")[0])
        self.assertTrue(limiter.allow("2.2.2.2")[0])
        allowed, retry = limiter.allow("2.2.2.2")
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry, 1.0)
        self.assertTrue(limiter.allow("3.3.3.3")[0])

    def test_session_rotation_hits_ip_aggregate_ceiling(self) -> None:
        limiter = ColdMissRateLimiter(2, ip_aggregate_limit_per_min=5)
        results = [limiter.allow("4.4.4.4", session_id=f"s{i}")[0] for i in range(8)]
        self.assertEqual(results.count(True), 5)

    def test_global_cap_still_applies_to_sessions(self) -> None:
        limiter = ColdMissRateLimiter(10, global_limit_per_min=2, ip_aggregate_limit_per_min=50)
        self.assertTrue(limiter.allow("5.5.5.5", session_id="a")[0])
        self.assertTrue(limiter.allow("6.6.6.6", session_id="b")[0])
        self.assertFalse(limiter.allow("7.7.7.7", session_id="c")[0])


class DefaultOrderingTests(unittest.TestCase):
    def test_ip_aggregate_default_sits_below_global_cap(self) -> None:
        from app.services import backend_service as bs

        self.assertLess(
            bs.DEFAULT_IP_AGGREGATE_COLD_MISS_RATE_LIMIT_PER_MIN,
            bs.DEFAULT_GLOBAL_COLD_MISS_RATE_LIMIT_PER_MIN,
        )
        self.assertGreater(
            bs.DEFAULT_IP_AGGREGATE_COLD_MISS_RATE_LIMIT_PER_MIN,
            bs.DEFAULT_COLD_MISS_RATE_LIMIT_PER_MIN,
        )


class SessionMiddlewareTests(unittest.TestCase):
    def test_server_mints_then_accepts_token(self) -> None:
        from app.main import create_app

        with TestClient(create_app()) as client:
            first = client.get("/api/v1/earth-to-sky", params={"lat": 0, "lon": 0})
            token = first.headers.get(SESSION_HEADER)
            self.assertTrue(token and token.startswith("v1."))
            second = client.get(
                "/api/v1/earth-to-sky",
                params={"lat": 0, "lon": 0},
                headers={SESSION_HEADER: token},
            )
            self.assertNotIn(SESSION_HEADER, second.headers)


if __name__ == "__main__":
    unittest.main()
