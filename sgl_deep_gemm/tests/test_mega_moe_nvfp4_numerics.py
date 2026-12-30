"""Single-GPU checks for independent NVFP4 SiTU input and routing options."""

import unittest

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import transform_ue4m3_sf_into_required_layout
from deep_gemm.utils.dist import init_dist


class TestNVFP4Numerics(unittest.TestCase):
    hidden = 2048
    intermediate = 1024
    num_tokens = 257
    num_experts = 8

    @classmethod
    def setUpClass(cls):
        _, _, group = init_dist(0, 1)
        cls.addClassCleanup(dist.destroy_process_group)
        cls.buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            group, cls.num_experts, 1024, 2, cls.hidden, cls.intermediate,
            mma_type='nvfp4xnvfp4', activation='situ')
        cls.addClassCleanup(cls.buffer.destroy)

        def ones(n, k):
            # Each byte holds two E2M1 ones. The four E4M3 scales per word are also one.
            w = torch.full((cls.num_experts, n, k // 2), 0x22, dtype=torch.int8, device='cuda')
            sf = torch.ones((cls.num_experts, n, k // 16), device='cuda')
            return w, transform_ue4m3_sf_into_required_layout(sf, n)

        l1 = ones(2 * cls.intermediate, cls.hidden)
        l2 = ones(cls.hidden, cls.intermediate)
        l2[0][1].fill_(0x44)  # Expert 1 has twice the down-projection weight.
        cls.l1, cls.l2 = deep_gemm.transform_weights_for_mega_moe(l1, l2, 'situ', 'nvfp4xnvfp4')

    def launch(self, gate=1.0, up=1.0, weight=1.0, second_weight=None, **options):
        buf = self.buffer
        buf.x[:self.num_tokens].fill_(0x22)
        buf.x_sf[:self.num_tokens].fill_(0x38383838)
        buf.topk_idx.fill_(-1)
        buf.topk_weights.zero_()
        buf.topk_idx[:self.num_tokens, 0].zero_()
        buf.topk_weights[:self.num_tokens, 0].fill_(weight)
        if second_weight is not None:
            buf.topk_idx[:self.num_tokens, 1].fill_(1)
            buf.topk_weights[:self.num_tokens, 1].fill_(second_weight)
        alphas = torch.tensor([gate, up], dtype=torch.float32, device='cuda') / self.hidden
        y = torch.empty((self.num_tokens, self.hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.nvfp4_mega_moe(y, self.l1, self.l2, buf, activation='situ',
                                l1_alphas=alphas.repeat(self.num_experts, 1), **options)
        return y

    def test_default_behavior(self):
        default = self.launch(gate=0.619, weight=0.375)
        explicit = self.launch(gate=0.619, weight=0.375, use_fp32_activation_input=False,
                               apply_router_weight_after_fc2=False)
        self.assertTrue(torch.equal(default, explicit))

    def test_fp32_activation_input(self):
        # These projections straddle an E4M3 scale boundary after SiTU, not a BF16 tie.
        for gate, up in ((0.619, 1.0), (1.0, 0.8845)):
            inputs = torch.tensor([gate, up], dtype=torch.float32, device='cuda')
            projected = (inputs / self.hidden) * self.hidden
            for fp32 in (False, True):
                g, u = projected if fp32 else projected.bfloat16().float()
                act = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)
                # All FC2 inputs equal the block maximum: E2M1 value 6 times its rounded scale.
                scale = (act / 6).to(torch.float8_e4m3fn).float()
                expected = (6 * scale * self.intermediate).bfloat16()
                y = self.launch(gate, up, use_fp32_activation_input=fp32)
                torch.testing.assert_close(y, expected.expand_as(y), rtol=0, atol=0)

    def test_router_weight_after_fc2(self):
        # Quantizing 0.375 * SiTU(1, 1) before FC2 yields 264; weighting 720 after yields 270.
        for after, value in ((False, 264), (True, 270)):
            y = self.launch(weight=0.375, apply_router_weight_after_fc2=after)
            torch.testing.assert_close(y, torch.full_like(y, value), rtol=0, atol=0)

    def test_combined_options(self):
        # The FP32 projection yields 432 before weighting, versus 384 with BF16 rounding.
        y = self.launch(gate=0.619, weight=0.375, use_fp32_activation_input=True,
                        apply_router_weight_after_fc2=True)
        torch.testing.assert_close(y, torch.full_like(y, 432 * 0.375), rtol=0, atol=0)

    def test_weighted_combine(self):
        # These weights distinguish FP32 accumulation from rounding each product to BF16.
        for fp32 in (False, True):
            y = self.launch(weight=1 / 64, second_weight=63 / 64, use_fp32_activation_input=fp32,
                            apply_router_weight_after_fc2=True)
            expected = torch.full_like(y, (720 + 63 * 1440) / 64)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
