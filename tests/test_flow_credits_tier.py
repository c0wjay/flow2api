"""Unit tests for nzlxg paygate tier decoding in FlowClient.get_credits()."""

import unittest
from unittest.mock import AsyncMock

from src.services.flow_client import FlowClient


class FlowCreditsTierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FlowClient(proxy_manager=None)

    async def _run_get_credits(self, payload):
        self.client._current_rpc = AsyncMock(return_value=payload)
        return await self.client.get_credits("flow-frontend-cookie", token_id=1)

    async def test_decodes_ultra_tier_from_nzlxg_paygate_enum(self):
        result = await self._run_get_credits(
            [25050, 2, 3, 3, None, 25050, [1798797367]]
        )
        self.assertEqual(result["credits"], 25050)
        self.assertEqual(result["userPaygateTier"], "PAYGATE_TIER_TWO")
        self.assertEqual(result["frontendRpc"], "nzlxg")

    async def test_decodes_pro_and_free_tiers_from_nzlxg_paygate_enum(self):
        pro = await self._run_get_credits([1000, 1, 2, 2])
        self.assertEqual(pro["credits"], 1000)
        self.assertEqual(pro["userPaygateTier"], "PAYGATE_TIER_ONE")

        free_with_credits = await self._run_get_credits([100, 3, 1, 1])
        self.assertEqual(free_with_credits["credits"], 100)
        self.assertEqual(free_with_credits["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")

        free_zero = await self._run_get_credits([0, 3, 1, 1])
        self.assertEqual(free_zero["credits"], 0)
        self.assertEqual(free_zero["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")

    async def test_falls_back_to_service_tier_when_paygate_enum_missing_or_unspecified(
        self,
    ):
        ultra = await self._run_get_credits([25050, None, None, 3])
        self.assertEqual(ultra["userPaygateTier"], "PAYGATE_TIER_TWO")

        pro = await self._run_get_credits([1000, 0, None, 2])
        self.assertEqual(pro["userPaygateTier"], "PAYGATE_TIER_ONE")

        free = await self._run_get_credits([50, None, None, 1])
        self.assertEqual(free["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")

    async def test_accepts_explicit_string_tier_enum(self):
        result = await self._run_get_credits([500, "PAYGATE_TIER_TWO"])
        self.assertEqual(result["userPaygateTier"], "PAYGATE_TIER_TWO")

    async def test_falls_back_to_credit_presence_for_minimal_or_invalid_payloads(self):
        minimal_paid = await self._run_get_credits([1000])
        self.assertEqual(minimal_paid["userPaygateTier"], "PAYGATE_TIER_ONE")

        minimal_zero = await self._run_get_credits([0])
        self.assertEqual(minimal_zero["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")

        empty = await self._run_get_credits([])
        self.assertEqual(empty["credits"], 0)
        self.assertEqual(empty["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")

        booleans = await self._run_get_credits([True, True, None, True])
        self.assertEqual(booleans["credits"], 0)
        self.assertEqual(booleans["userPaygateTier"], "PAYGATE_TIER_NOT_PAID")


if __name__ == "__main__":
    unittest.main()
