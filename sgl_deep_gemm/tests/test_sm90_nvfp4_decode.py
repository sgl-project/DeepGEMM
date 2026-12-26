"""Device-level NVFP4 lookup and scale-restoration contracts."""

import pathlib
import unittest

import torch


def build_extension(fast_math):
    import deep_gemm
    from torch.utils.cpp_extension import load

    root = pathlib.Path(__file__).resolve().parents[2]
    name = f'sm90_nvfp4_decode_test_fm{int(fast_math)}'
    build_directory = root / 'build' / name
    build_directory.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(pathlib.Path(__file__).with_name('sm90_nvfp4_decode_test.cu'))],
        extra_include_paths=[str(pathlib.Path(deep_gemm.__file__).parent / 'include')],
        extra_cuda_cflags=['-O2', '-std=c++17', '-arch=sm_90a',
                          *(['--use_fast_math'] if fast_math else [])],
        build_directory=str(build_directory),
    )


class NVFP4DecodeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise unittest.SkipTest('Requires SM90')
        cls.extensions = [build_extension(fast_math) for fast_math in (False, True)]

    def test_all_legal_scale_and_fp4_codes(self):
        output = torch.empty((127, 16, 8), device='cuda', dtype=torch.uint8)
        scales = torch.arange(127, device='cuda', dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        codes = torch.arange(16, device='cuda')
        magnitudes = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], device='cuda')
        values = magnitudes[codes & 7]
        values = torch.where((codes & 8) != 0, -values, values)
        low = (scales[:, None] * values[None, :] / 8).to(torch.float8_e4m3fn).view(torch.uint8)
        high = low.roll(-1, dims=0)
        expected = torch.cat((low[..., None].expand(-1, -1, 4),
                              high[..., None].expand(-1, -1, 4)), dim=-1)
        # Bytes matter here: this is the decoder's discrete lookup contract,
        # including signed zero, rather than a model-output accuracy gate.
        for fast_math, extension in enumerate(self.extensions):
            with self.subTest(fast_math=fast_math):
                extension.decode(output.data_ptr(), torch.cuda.current_stream().cuda_stream)
                torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def test_scale_restoration_extreme_ranges_and_graph(self):
        cases = torch.tensor([
            [25690112., 2. ** 110, 2. ** -126],  # FP32 acc * activation overflows
            [2. ** -12, 2. ** 100, 2. ** 30],  # FP32 combined scales overflow
            [2. ** 20, 2. ** 120, 2. ** -149],  # Subnormal global under fast math
            [2. ** -149, 2. ** 100, 1.],  # Subnormal accumulator is not zero
            [2. ** -120, 2. ** -30, 2. ** 120],  # Intermediate underflow, finite result
            [2. ** 100, 2. ** -120, 2. ** -60],  # Combined scales underflow
            [-25690112., 2. ** 110, 2. ** -126],
            [0., 2. ** 127, 2. ** 120],
            [1., 2. ** -126, 2. ** -26],  # Final result is a FP32 subnormal
            [1.25, 0.5, 0.375],
        ], device='cuda', dtype=torch.float32)
        expected = (cases.double().prod(dim=1) * 8).float()
        output = torch.empty(cases.size(0), device='cuda')

        for fast_math, extension in enumerate(self.extensions):
            with self.subTest(fast_math=fast_math):
                def restore():
                    extension.restore(cases.data_ptr(), output.data_ptr(), cases.size(0),
                                      torch.cuda.current_stream().cuda_stream)

                restore()
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    restore()
                for factor in (1., -1., 1.):
                    cases[:, 0].copy_(cases[:, 0].abs() * factor)
                    output.fill_(float('nan'))
                    graph.replay()
                    expected = (cases.double().prod(dim=1) * 8).float()
                    torch.testing.assert_close(output, expected, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
