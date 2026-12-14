#pragma once
#include <deep_gemm/epilogue/mega_gate.cuh>

namespace deep_gemm::sm90_mega_gate_prefill_detail {

// Batcher merge network and lane-head selection follow SGLang route_warp.cuh
// (Apache-2.0). Keep contiguous lane ownership so lane ties also order expert ids.
template<uint32_t N>struct LaneSortNetwork {
    static constexpr uint32_t kCapacity=256;
    uint32_t first[kCapacity]{},second[kCapacity]{},size=0;
    constexpr LaneSortNetwork() {
        uint32_t power=1;while(power<N)power*=2;
        for(uint32_t p=1;p<power;p*=2)
            for(uint32_t k=p;k>=1;k/=2)
                for(uint32_t j=k%p;j+k<power;j+=2*k)
                    for(uint32_t i=0;i<k;++i) {
                        const uint32_t a=i+j,b=i+j+k;
                        if(b<N && a/(2*p)==b/(2*p)) {
                            first[size]=a;second[size]=b;++size;
                        }
                    }
    }
};

template<uint32_t kScoringType,uint32_t kWaves,uint32_t kTopK,bool kApplyScoring=true>
CUTLASS_DEVICE void route(float (&scores)[kWaves*4],const float* bias,
                         float* stash,uint32_t lane,int& selected,float& value) {
    constexpr uint32_t N=kWaves*4,E=N*32,M=cute::min(N,kTopK);
    auto* original_keys=reinterpret_cast<uint32_t*>(stash+E+4);
    if constexpr (kApplyScoring) epilogue::mega_gate::apply_scoring<kScoringType>(scores);
    uint32_t keys[N];
    #pragma unroll
    for(uint32_t i=0;i<N/4;++i) {
        const uint32_t base=lane*N+i*4;
        const float4 b=bias?*reinterpret_cast<const float4*>(bias+base):float4{};
        *reinterpret_cast<float4*>(stash+base)=*reinterpret_cast<float4*>(scores+i*4);
        #pragma unroll
        for(uint32_t j=0;j<4;++j) {
            float biased=scores[i*4+j]+reinterpret_cast<const float*>(&b)[j];
            biased=biased==biased?biased+0.0f:-cute::numeric_limits<float>::infinity();
            const uint32_t u=__float_as_uint(biased);
            keys[i*4+j]=u^(static_cast<uint32_t>(static_cast<int32_t>(u)>>31)|0x80000000u);
            original_keys[base+j]=keys[i*4+j];
        }
    }
    constexpr LaneSortNetwork<N> network{};
    static_assert(network.size<=network.kCapacity);
    #pragma unroll
    for(uint32_t i=0;i<network.size;++i) {
        const uint32_t a=network.first[i],b=network.second[i];
        const uint32_t hi=cute::max(keys[a],keys[b]),lo=cute::min(keys[a],keys[b]);
        keys[a]=hi;keys[b]=lo;
    }
    uint32_t my_key=0,my_lane=0,my_run=0,prev_key=0,prev_lane=32,run=0;
    #pragma unroll
    for(uint32_t slot=0;slot<kTopK;++slot) {
        const uint32_t best=__reduce_max_sync(0xffffffffu,keys[0]);
        const uint32_t winner=__reduce_min_sync(0xffffffffu,keys[0]==best?lane:32u);
        const bool pop=lane==winner;
        #pragma unroll
        for(uint32_t i=0;i+1<M;++i)keys[i]=pop?keys[i+1]:keys[i];
        keys[M-1]=pop?0:keys[M-1];
        run=best==prev_key && winner==prev_lane?run+1:0;
        prev_key=best;prev_lane=winner;
        if(lane==slot){my_key=best;my_lane=winner;my_run=run;}
    }
    __syncwarp();
    selected=-1;value=0;
    if(lane<kTopK) {
        uint32_t hits=0;
        #pragma unroll
        for(uint32_t j=0;j<N;++j)hits|=(original_keys[my_lane*N+j]==my_key?1u:0u)<<j;
        for(uint32_t repeat=0;repeat<my_run;++repeat)hits&=hits-1;
        const uint32_t j=__ffs(hits)-1;
        selected=my_lane*N+j;
        value=stash[selected];
    }
}

} // namespace deep_gemm::sm90_mega_gate_prefill_detail
