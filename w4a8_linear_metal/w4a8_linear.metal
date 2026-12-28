// W4A8 linear for Apple M5: y = x @ W^T, W native INT4 (one fp16 scale per G columns), x quantized to INT8 per row on the fly.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr int G = 128;  // columns per weight scale
constant constexpr int BN = 64;  // output columns per threadgroup

// one threadgroup per row of x: find absmax, write int8 row and its scale
#define QUANT(NAME, T)                                                                  \
kernel void NAME(device char* q [[buffer(0)]], device float* rs [[buffer(1)]],          \
                 const device T* x [[buffer(2)]], constant uint& K [[buffer(3)]],       \
                 constant uint& L [[buffer(4)]],   /* real rows; rows >= L are padding */ \
                 uint row [[threadgroup_position_in_grid]],                             \
                 uint t [[thread_index_in_threadgroup]],                                \
                 uint n [[threads_per_threadgroup]],                                    \
                 uint sl [[thread_index_in_simdgroup]],                                 \
                 uint sg [[simdgroup_index_in_threadgroup]]) {                          \
    threadgroup float part[32];                                                         \
    const device T##4* src = (const device T##4*)(x + ulong(row) * K);                  \
    float4 mx = 0.0f;                                                                   \
    bool bad = false;   /* max() drops NaN, so look for non-finite values separately */  \
    if (row < L) for (uint i = t; i < K / 4; i += n) {                                  \
        const float4 v = float4(src[i]);                                                \
        mx = max(mx, abs(v));                                                           \
        bad = bad || !all(isfinite(v));                                                 \
    }                                                                                   \
    const float m = simd_max(bad ? INFINITY : max(max(mx.x, mx.y), max(mx.z, mx.w)));   \
    if (sl == 0) part[sg] = m;                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    float a = 0.0f;                                                                     \
    for (uint i = 0; i < n / 32; i++) a = max(a, part[i]);                              \
    const bool finite = isfinite(a);                                                    \
    const float d = finite && a > 0.0f ? a : 1.0f;                                      \
    if (t == 0) rs[row] = finite ? d / 127.0f : NAN;                                    \
    device char4* dst = (device char4*)(q + ulong(row) * K);                            \
    for (uint i = t; i < K / 4; i += n)                                                 \
        dst[i] = row < L && finite ? char4(rint(float4(src[i]) / d * 127.0f)) : char4(0);                \
}
QUANT(quant_half, half)
QUANT(quant_bfloat, bfloat)

#define GEMM(NAME, T)                                                                   \
kernel void NAME(device T* y [[buffer(0)]], device signed char* x [[buffer(1)]],        \
                 device uchar* w [[buffer(2)]], const device half* s [[buffer(3)]],     \
                 const device float* rs [[buffer(4)]], constant uint& M [[buffer(5)]],  \
                 constant uint& N [[buffer(6)]], constant uint& K [[buffer(7)]],        \
                 uint2 tg [[threadgroup_position_in_grid]],                             \
                 uint tid [[thread_index_in_threadgroup]]) {                            \
    auto tX = tensor<device signed char, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M))); \
    auto tW = tensor<device int4b_format, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(int(K), int(N))); \
    constexpr auto d = matmul2d_descriptor(64, BN, G, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<d, execution_simdgroups<4>> op;                                            \
    auto A0 = tX.slice<G, 64>(0, tg.y * 64);                                            \
    auto B0 = tW.slice<G, BN>(0, tg.x * BN);                                            \
    auto Tc = op.get_destination_cooperative_tensor<decltype(A0), decltype(B0), int>(); \
    auto C = op.get_destination_cooperative_tensor<decltype(A0), decltype(B0), float>(); \
    for (ushort i = 0; i < C.get_capacity(); ++i) C[i] = 0.0f;                          \
    for (uint k0 = 0; k0 < K; k0 += G) {                                                \
        auto A = tX.slice<G, 64>(int(k0), tg.y * 64);                                   \
        auto B = tW.slice<G, BN>(int(k0), tg.x * BN);                                   \
        op.run(A, B, Tc);                                                               \
        const device half* sc = s + k0 / G;                                             \
        for (ushort i = 0; i < C.get_capacity(); ++i)                                   \
            C[i] += float(Tc[i]) * float(sc[(tg.x * BN + C.get_multidimensional_index(i)[0]) * (K / G)]); \
    }                                                                                   \
    for (ushort i = 0; i < C.get_capacity(); ++i)                                       \
        C[i] *= rs[tg.y * 64 + C.get_multidimensional_index(i)[1]];                     \
    threadgroup float R[64 * BN];                                                       \
    auto tR = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(R, dextents<int, 2>(BN, 64)); \
    C.store(tR);                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    for (uint i = tid; i < 64 * BN / 4; i += 128) {                                     \
        const uint r = i / (BN / 4), c = (i % (BN / 4)) * 4;                            \
        *(device T##4*)(y + ulong(tg.y * 64 + r) * N + tg.x * BN + c) = T##4(*(threadgroup float4*)(R + r * BN + c)); \
    }                                                                                   \
}
GEMM(gemm_half, half)
GEMM(gemm_bfloat, bfloat)
