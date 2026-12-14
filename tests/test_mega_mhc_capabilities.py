"""Public MegaMHC admission and MegaGate handoff contracts used by SGLang."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import deep_gemm
import torch


class TestMegaMhcCapabilities(unittest.TestCase):
    def test_sm90_and_sm100_advertised_by_public_callable(self):
        self.assertTrue(callable(deep_gemm.mega_mhc))
        self.assertEqual(deep_gemm.mega_mhc.supported_architectures, (9, 10))


class TestMegaGateInterfaces(unittest.TestCase):
    def test_pre_dispatch_buffers_keep_their_native_argument_order(self):
        ids, weights, quant_x, quant_sf = (object() for _ in range(4))
        native = Mock(return_value=(object(), object()))
        with patch.object(deep_gemm, "_C", SimpleNamespace(bf16_mega_gate=native)):
            result = deep_gemm.bf16_mega_gate(
                object(), object(), 6, False, 0, 1.5, 0,
                out=(ids, weights), pre_dispatch_out=(quant_x, quant_sf))
        self.assertEqual(result, (ids, weights))
        self.assertEqual(native.call_args.args[-4:], (ids, weights, quant_x, quant_sf))

    def test_native_schema_exposes_both_output_buffer_pairs(self):
        schema = torch.ops.deep_gemm.bf16_mega_gate.default._schema
        self.assertEqual([arg.name for arg in schema.arguments][-4:],
                         ["out_idx", "out_weights", "pre_dispatch_x", "pre_dispatch_sf"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for device config")
    def test_config_probe_is_public_and_accepts_keyword_arguments(self):
        config = deep_gemm.get_bf16_mega_gate_config(
            num_tokens=32, hidden=5120, num_routed_experts=384, num_topk=6)
        for key in ("block_tokens", "num_split_k", "num_expert_groups", "num_sms"):
            self.assertIn(key, config)
            self.assertGreater(config[key], 0)


if __name__ == "__main__":
    unittest.main()
