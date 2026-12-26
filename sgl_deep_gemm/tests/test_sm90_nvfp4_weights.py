"""CPU contracts for SM90 NVFP4 weight preparation."""

import unittest

import torch

from deep_gemm.mega import mxfp4, nvfp4


class NVFP4WeightContracts(unittest.TestCase):
    @staticmethod
    def weights(experts=2, hidden=512, intermediate=512):
        def pair(rows, k):
            packed = (
                torch.arange(experts * rows * k // 2).remainder(251).to(torch.uint8).reshape(experts, rows, k // 2)
            )
            scales = (
                torch.arange(experts * rows * k // 16).remainder(127).to(torch.uint8).reshape(experts, rows, k // 16)
            )
            return packed, scales

        return pair(2 * intermediate, hidden), pair(hidden, intermediate)

    @staticmethod
    def restore(weights, gate_up):
        packed, sf, global_scale = weights
        packed = mxfp4._restore_mxfp4_sign_bits_from_sm90(mxfp4._untile_mxfp4_weights_from_sm90(packed))
        experts, rows, groups = sf.shape
        sf = sf.view(experts, groups // 8, rows, 8).permute(0, 2, 1, 3).contiguous().view(sf.shape)
        if gate_up:
            packed = packed.view(experts, rows // 16, 2, 8, -1).permute(0, 2, 1, 3, 4).contiguous().view(packed.shape)
            sf = sf.view(experts, rows // 16, 2, 8, -1).permute(0, 2, 1, 3, 4).contiguous().view(sf.shape)
        return packed.view(torch.uint8), sf, global_scale

    def test_tiled_weight_and_scale_order(self):
        inputs = self.weights()
        processed = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs)
        for i, (original, transformed) in enumerate(zip(inputs, processed)):
            with self.subTest(projection=i):
                restored = self.restore(transformed, i == 0)
                self.assertTrue(torch.equal(restored[0], original[0]))
                self.assertTrue(torch.equal(restored[1], original[1]))
                self.assertEqual(tuple(transformed[0].shape), (2, 4 if i == 0 else 2, 4, 16384))
                self.assertTrue(torch.equal(transformed[2], torch.ones((2, 2) if i == 0 else (2,))))

    def test_kperm64_both_projections(self):
        inputs = self.weights()
        processed = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, kperm64=True)
        p = torch.arange(64)
        order = 16 * (p // 4 % 4) + 8 * (p // 32) + 4 * (p // 16 % 2) + p % 4
        for i, ((raw, scales), (weight, sf, gain)) in enumerate(zip(inputs, processed)):
            e, n, half_k = raw.shape
            self.assertEqual(sf.shape, (e, half_k // 64, n, 8))
            packed, groups, _ = self.restore((weight, sf.view_as(scales), gain), i == 0)
            if i == 0:
                rows = (torch.arange(n // 64)[:, None] * 64 + order).flatten()
                raw, scales = raw[:, rows], scales[:, rows]
            expected = raw.view(-1, 32)[:, order[::2] // 2].view_as(raw)
            self.assertTrue(torch.equal(packed, expected))
            self.assertTrue(torch.equal(groups, scales))
        plain = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs)
        with self.assertRaisesRegex(ValueError, 'layouts must match'):
            nvfp4.validate_nvfp4_mega_moe_weights(processed[0], plain[1])

    def test_global_scales_and_dequantized_reference(self):
        inputs = self.weights()
        globals = (torch.tensor([[2.0, 3.0], [4.0, 5.0]]), torch.tensor([0.5, 1.5]))
        processed = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, *globals)
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

        def decode(packed, sf, global_scale, gate_up):
            codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
            groups = sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
            if gate_up:
                global_scale = global_scale.repeat_interleave(packed.size(1) // 2, dim=1)
            else:
                global_scale = global_scale[:, None]
            # The SM90 decoder rounds to FP8 after dividing by eight; the
            # kernel restores eight and the global scale before activation/output.
            return ((values[codes] * groups / 8).to(torch.float8_e4m3fn).float() * 8) * global_scale[..., None]

        for i, (original, transformed) in enumerate(zip(inputs, processed)):
            restored = self.restore(transformed, i == 0)
            torch.testing.assert_close(
                decode(*restored, i == 0), decode(*original, globals[i], i == 0), rtol=0, atol=0
            )
        shared = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, globals[1], globals[1])
        self.assertTrue(torch.equal(shared[0][2], globals[1][:, None].expand(2, 2)))

    def test_group_scale_encodings(self):
        codes = torch.arange(127, dtype=torch.uint8)
        fp8 = codes.view(torch.float8_e4m3fn)
        for sf in (codes, fp8, fp8.float()):
            self.assertTrue(torch.equal(nvfp4._normalize_nvfp4_scales(sf), codes))
        for value in (127, 128, 255):
            with self.subTest(code=value), self.assertRaisesRegex(ValueError, 'finite nonnegative'):
                nvfp4._normalize_nvfp4_scales(torch.tensor([value], dtype=torch.uint8))
        for value in (-1.0, float('nan'), float('inf'), 0.1, 449.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                nvfp4._normalize_nvfp4_scales(torch.tensor([value]))

    def test_zero_group_scales(self):
        inputs = tuple((w, torch.zeros_like(sf)) for w, sf in self.weights())
        processed = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs)
        self.assertTrue(all(torch.count_nonzero(weights[1]) == 0 for weights in processed))

    def test_invalid_globals_and_shapes(self):
        inputs = self.weights()
        for value in (0.0, -1.0, float('inf'), float('nan'), torch.finfo(torch.float32).max):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite and positive'):
                nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, torch.full((2, 2), value))
        boundary = torch.full((2,), torch.finfo(torch.float32).max / 8)
        processed = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, boundary, boundary)
        self.assertTrue(torch.equal(processed[1][2], boundary))
        with self.assertRaisesRegex(ValueError, 'shape'):
            nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, torch.ones(2, 1))
        with self.assertRaisesRegex(TypeError, 'FP32'):
            nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs, torch.ones(2, 2, dtype=torch.float16))
        for shape in ((0, 512, 256), (2, 512, 128)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(
                    (torch.empty(shape, dtype=torch.uint8), inputs[0][1]), inputs[1]
                )
        small_l1 = (torch.zeros((1, 512, 256), dtype=torch.uint8), torch.zeros((1, 512, 32), dtype=torch.uint8))
        small_l2 = (torch.zeros((1, 512, 128), dtype=torch.uint8), torch.zeros((1, 512, 16), dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, '512 <= intermediate <= 4096'):
            nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(small_l1, small_l2)

    def test_intermediate_size_limit(self):
        inputs = self.weights(experts=1, intermediate=4096)
        prepared = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*inputs)
        self.assertEqual(tuple(prepared[0][0].shape), (1, 32, 4, 16384))
        self.assertEqual(tuple(prepared[1][0].shape), (1, 2, 32, 16384))
        with self.assertRaisesRegex(ValueError, '512 <= intermediate <= 4096'):
            nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*self.weights(experts=1, intermediate=4352))

    def test_prepared_validation(self):
        prepared = nvfp4.transform_weights_for_fp8_nvfp4_mega_moe_sm90(*self.weights())
        for slot, tensor in enumerate(prepared[0][:2]):
            l1 = list(prepared[0])
            l1[slot] = tensor.new_empty((tensor.numel() + 1,))[1:].view_as(tensor).copy_(tensor)
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, '16-byte alignment'):
                nvfp4.validate_nvfp4_mega_moe_weights(tuple(l1), prepared[1])
        for index in (0, 1):
            weights = [tuple(t.clone() for t in part) for part in prepared]
            for invalid in (127, 128, 255):
                weights[index][1].flatten()[0] = invalid
                with (
                    self.subTest(projection=index, scale=invalid),
                    self.assertRaisesRegex(ValueError, 'finite nonnegative'),
                ):
                    nvfp4.validate_nvfp4_mega_moe_weights(*weights)
            # Metadata validation deliberately does not read mutable contents.
            nvfp4._validate_processed_nvfp4_kernel_weights(*weights)
        weights = [prepared[0], (prepared[1][0], prepared[1][1], torch.full((2,), torch.finfo(torch.float32).max))]
        with self.assertRaisesRegex(ValueError, 'representable in FP32'):
            nvfp4.validate_nvfp4_mega_moe_weights(*weights)
        weights = [prepared[0], (prepared[1][0], prepared[1][1][:, :, :-1], prepared[1][2])]
        with self.assertRaisesRegex(ValueError, 'logical shape'):
            nvfp4._validate_processed_nvfp4_kernel_weights(*weights)


if __name__ == '__main__':
    unittest.main()
