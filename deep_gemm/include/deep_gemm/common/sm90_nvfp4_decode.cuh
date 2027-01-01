// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cutlass/cutlass.h>

namespace deep_gemm {

// Restore the activation scale and the NVFP4 q * s / 8 expansion's global scale.
// Use FP64 if a partial product is zero, subnormal or nonfinite, or if the final FP32 product overflows.
// This guards the final restoration, not the preceding WGMMA accumulation.
CUTLASS_DEVICE float sm90_nvfp4_restore_scale(float accum, float activation_scale, float global_scale) {
    if ((__float_as_uint(accum) & 0x7fffffffu) == 0)
        return accum;

    float scaled_accum, scaled_global;
    // Explicit non-FTZ operations also preserve subnormal scales under fast-math.
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled_accum) : "f"(accum), "f"(activation_scale));
    asm("mul.rn.f32 %0, %1, 0f41000000;" : "=f"(scaled_global) : "f"(global_scale));
    const uint32_t accum_exponent = __float_as_uint(scaled_accum) & 0x7f800000u;
    const uint32_t global_exponent = __float_as_uint(scaled_global) & 0x7f800000u;
    if (accum_exponent != 0 and accum_exponent != 0x7f800000u and
        global_exponent != 0 and global_exponent != 0x7f800000u) {
        float result;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(scaled_accum), "f"(scaled_global));
        if ((__float_as_uint(result) & 0x7f800000u) != 0x7f800000u)
            return result;
    }

    // Three finite FP32 factors and eight fit the FP64 exponent range.
    // Convert without FTZ and round the FP64 product back to FP32.
    float result;
    asm("{\n\t"
        ".reg .f64 product, factor;\n\t"
        "cvt.f64.f32 product, %1;\n\t"
        "cvt.f64.f32 factor, %2;\n\t"
        "mul.rn.f64 product, product, factor;\n\t"
        "cvt.f64.f32 factor, %3;\n\t"
        "mul.rn.f64 product, product, factor;\n\t"
        "mul.rn.f64 product, product, 0d4020000000000000;\n\t"
        "cvt.rn.f32.f64 %0, product;\n\t"
        "}"
        : "=f"(result) : "f"(accum), "f"(activation_scale), "f"(global_scale));
    return result;
}

// NVFP4-to-FP8 lookup derived from deepseek-ai/DeepGEMM#454,
// lengrongfu/DeepGEMM@d5925deb53a26895efad49395831f0bcf30d13b1 (MIT).
// Rows 0..126 contain round_E4M3(E2M1_magnitude * E4M3_scale / 8). Row 127 is padding.
// Restore the factor of eight before the L1 activation or L2 BF16 cast.
static __device__ __constant__ __align__(16) const uint2 kSM90NVFP4E4M3Lookup[128] = {
    {0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u},
    {0x00000000u, 0x02010100u},
    {0x01000000u, 0x02020101u},
    {0x01000000u, 0x03020201u},
    {0x01010000u, 0x04020201u},
    {0x01010000u, 0x04030202u},
    {0x01010000u, 0x05040302u},
    {0x02010000u, 0x06040302u},
    {0x02010100u, 0x07040302u},
    {0x02010100u, 0x08050402u},
    {0x02010100u, 0x08060403u},
    {0x02020100u, 0x09060403u},
    {0x02020100u, 0x0a060503u},
    {0x03020100u, 0x0a070504u},
    {0x03020100u, 0x0b080604u},
    {0x03020100u, 0x0c080604u},
    {0x03020100u, 0x0e090704u},
    {0x04020100u, 0x0f0a0805u},
    {0x04030100u, 0x100b0806u},
    {0x04030200u, 0x110c0906u},
    {0x05030200u, 0x120d0a06u},
    {0x05040200u, 0x120e0a07u},
    {0x06040200u, 0x130f0b08u},
    {0x06040200u, 0x14100c08u},
    {0x07040200u, 0x16110e09u},
    {0x08050200u, 0x17120f0au},
    {0x08060300u, 0x1813100bu},
    {0x09060300u, 0x1914110cu},
    {0x0a060300u, 0x1a15120du},
    {0x0a070400u, 0x1a16120eu},
    {0x0b080400u, 0x1b17130fu},
    {0x0c080400u, 0x1c181410u},
    {0x0e090400u, 0x1e191611u},
    {0x0f0a0500u, 0x1f1a1712u},
    {0x100b0600u, 0x201b1813u},
    {0x110c0600u, 0x211c1914u},
    {0x120d0600u, 0x221d1a15u},
    {0x120e0700u, 0x221e1a16u},
    {0x130f0800u, 0x231f1b17u},
    {0x14100800u, 0x24201c18u},
    {0x16110900u, 0x26211e19u},
    {0x17120a00u, 0x27221f1au},
    {0x18130b00u, 0x2823201bu},
    {0x19140c00u, 0x2924211cu},
    {0x1a150d00u, 0x2a25221du},
    {0x1a160e00u, 0x2a26221eu},
    {0x1b170f00u, 0x2b27231fu},
    {0x1c181000u, 0x2c282420u},
    {0x1e191100u, 0x2e292621u},
    {0x1f1a1200u, 0x2f2a2722u},
    {0x201b1300u, 0x302b2823u},
    {0x211c1400u, 0x312c2924u},
    {0x221d1500u, 0x322d2a25u},
    {0x221e1600u, 0x322e2a26u},
    {0x231f1700u, 0x332f2b27u},
    {0x24201800u, 0x34302c28u},
    {0x26211900u, 0x36312e29u},
    {0x27221a00u, 0x37322f2au},
    {0x28231b00u, 0x3833302bu},
    {0x29241c00u, 0x3934312cu},
    {0x2a251d00u, 0x3a35322du},
    {0x2a261e00u, 0x3a36322eu},
    {0x2b271f00u, 0x3b37332fu},
    {0x2c282000u, 0x3c383430u},
    {0x2e292100u, 0x3e393631u},
    {0x2f2a2200u, 0x3f3a3732u},
    {0x302b2300u, 0x403b3833u},
    {0x312c2400u, 0x413c3934u},
    {0x322d2500u, 0x423d3a35u},
    {0x322e2600u, 0x423e3a36u},
    {0x332f2700u, 0x433f3b37u},
    {0x34302800u, 0x44403c38u},
    {0x36312900u, 0x46413e39u},
    {0x37322a00u, 0x47423f3au},
    {0x38332b00u, 0x4843403bu},
    {0x39342c00u, 0x4944413cu},
    {0x3a352d00u, 0x4a45423du},
    {0x3a362e00u, 0x4a46423eu},
    {0x3b372f00u, 0x4b47433fu},
    {0x3c383000u, 0x4c484440u},
    {0x3e393100u, 0x4e494641u},
    {0x3f3a3200u, 0x4f4a4742u},
    {0x403b3300u, 0x504b4843u},
    {0x413c3400u, 0x514c4944u},
    {0x423d3500u, 0x524d4a45u},
    {0x423e3600u, 0x524e4a46u},
    {0x433f3700u, 0x534f4b47u},
    {0x44403800u, 0x54504c48u},
    {0x46413900u, 0x56514e49u},
    {0x47423a00u, 0x57524f4au},
    {0x48433b00u, 0x5853504bu},
    {0x49443c00u, 0x5954514cu},
    {0x4a453d00u, 0x5a55524du},
    {0x4a463e00u, 0x5a56524eu},
    {0x4b473f00u, 0x5b57534fu},
    {0x4c484000u, 0x5c585450u},
    {0x4e494100u, 0x5e595651u},
    {0x4f4a4200u, 0x5f5a5752u},
    {0x504b4300u, 0x605b5853u},
    {0x514c4400u, 0x615c5954u},
    {0x524d4500u, 0x625d5a55u},
    {0x524e4600u, 0x625e5a56u},
    {0x534f4700u, 0x635f5b57u},
    {0x54504800u, 0x64605c58u},
    {0x56514900u, 0x66615e59u},
    {0x57524a00u, 0x67625f5au},
    {0x58534b00u, 0x6863605bu},
    {0x59544c00u, 0x6964615cu},
    {0x5a554d00u, 0x6a65625du},
    {0x5a564e00u, 0x6a66625eu},
    {0x5b574f00u, 0x6b67635fu},
    {0x5c585000u, 0x6c686460u},
    {0x5e595100u, 0x6e696661u},
    {0x5f5a5200u, 0x6f6a6762u},
    {0x605b5300u, 0x706b6863u},
    {0x615c5400u, 0x716c6964u},
    {0x625d5500u, 0x726d6a65u},
    {0x625e5600u, 0x726e6a66u},
    {0x635f5700u, 0x736f6b67u},
    {0x64605800u, 0x74706c68u},
    {0x66615900u, 0x76716e69u},
    {0x67625a00u, 0x77726f6au},
    {0x68635b00u, 0x7873706bu},
    {0x69645c00u, 0x7974716cu},
    {0x6a655d00u, 0x7a75726du},
    {0x6a665e00u, 0x7a76726eu},
    {0x6a665e00u, 0x7a76726eu}
};

CUTLASS_DEVICE uint2 sm90_nvfp4_e4m3_lookup(const uint32_t scale) {
    return kSM90NVFP4E4M3Lookup[scale];
}

// Use the same sign permutation and tiled payload as the MXFP4 path.
// The halves use different K16 scales in the standard layout and the same scale after K64 permutation.
CUTLASS_DEVICE uint2 sm90_nvfp4_reordered_signs_e2m1x8_to_e4m3x8_bits(
    const uint32_t packed, const uint2 low_lookup, const uint2 high_lookup) {
    uint2 result;
    asm volatile(
        "{\n\t"
        ".reg .b32 temp0, temp1, out_lo;\n\t"
        "shl.b32 out_lo, %2, 4;\n\t"
        "and.b32 temp0, %2, 0x77777777;\n\t"
        "prmt.b32 temp1, %3, %4, temp0;\n\t"
        "lop3.b32 out_lo, out_lo, 0x80808080, temp1, 0xea;\n\t"
        "shr.u32 temp0, temp0, 16;\n\t"
        "prmt.b32 temp1, %5, %6, temp0;\n\t"
        "lop3.b32 %1, %2, 0x80808080, temp1, 0xea;\n\t"
        "mov.b32 %0, out_lo;\n\t"
        "}"
        : "=r"(result.x), "=r"(result.y)
        : "r"(packed), "r"(low_lookup.x), "r"(low_lookup.y),
          "r"(high_lookup.x), "r"(high_lookup.y));
    return result;
}

}  // namespace deep_gemm
