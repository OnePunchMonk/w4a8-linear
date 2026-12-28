#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#error "EMBEDDED_METALLIB_HEADER not defined"
#endif

namespace {

constexpr int64_t kGroup = 128;  // must match G in the .metal file
constexpr int64_t kBN = 64;      // must match BN
constexpr int64_t kBM = 64;

id<MTLComputePipelineState> pipeline(const std::string &name) {
  static std::mutex mutex;
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  static id<MTLLibrary> library = nil;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;

  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  NSError *error = nil;
  if (!library) {
    library = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
    TORCH_CHECK(library, "Failed to create Metal library: ",
                error.localizedDescription.UTF8String);
  }
  id<MTLFunction> func = [library newFunctionWithName:@(name.c_str())];
  TORCH_CHECK(func, "Missing Metal function ", name);
  id<MTLComputePipelineState> pso =
      [device newComputePipelineStateWithFunction:func error:&error];
  TORCH_CHECK(pso, error.localizedDescription.UTF8String);
  cache.emplace(name, pso);
  return pso;
}

void bind(id<MTLComputeCommandEncoder> enc, const torch::Tensor &t, int index) {
  [enc setBuffer:__builtin_bit_cast(id<MTLBuffer>, t.storage().data())
          offset:t.storage_offset() * t.element_size()
         atIndex:index];
}

}  // namespace

// y[M,N] = x[M,K] @ W[N,K]^T. weight: uint8 [N,K/2] two's-complement INT4, low nibble first.
// scales: float16 [N,K/128]. x is quantized to INT8 per row inside the op.
torch::Tensor w4a8_linear(torch::Tensor const &input, torch::Tensor const &weight,
                          torch::Tensor const &scales) {
  TORCH_CHECK(input.device().is_mps() && weight.device().is_mps() && scales.device().is_mps(),
              "all tensors must be MPS tensors");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && scales.dim() == 2, "all tensors must be 2D");
  const auto dtype = input.scalar_type();
  TORCH_CHECK(dtype == at::ScalarType::Half || dtype == at::ScalarType::BFloat16,
              "input must be float16 or bfloat16");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::Byte, "weight must be uint8");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Half, "scales must be float16");
  TORCH_CHECK(weight.is_contiguous() && scales.is_contiguous(), "weight and scales must be contiguous");

  const int64_t M = input.size(0), K = input.size(1), N = weight.size(0);
  TORCH_CHECK(N > 0 && K > 0, "N and K must be positive");
  TORCH_CHECK(weight.size(1) * 2 == K, "weight must be [N, K/2]");
  TORCH_CHECK(K % kGroup == 0, "K must be a multiple of 128");
  TORCH_CHECK(N % kBN == 0, "N must be a multiple of 64");
  TORCH_CHECK(scales.size(0) == N && scales.size(1) == K / kGroup, "scales must be [N, K/128]");

  const int64_t Mp = (M + kBM - 1) / kBM * kBM;
  const auto options = input.options();
  auto out = torch::empty({Mp, N}, options);
  if (M == 0) return out;
  // the kernel loads x as 4-element vectors, so a view starting mid-vector has to be copied
  auto x = input.contiguous();
  if (x.storage_offset() % 4 != 0) x = x.clone();
  auto w = weight.storage_offset() % 2 != 0 ? weight.clone() : weight;
  auto q = torch::empty({Mp, K}, options.dtype(at::kChar));
  auto row_scale = torch::empty({Mp}, options.dtype(at::kFloat));

  const std::string kind = dtype == at::ScalarType::Half ? "half" : "bfloat";
  auto quant = pipeline("quant_" + kind);
  auto gemm = pipeline("gemm_" + kind);
  const uint32_t uM = M, uMp = Mp, uN = N, uK = K;

  dispatch_sync(torch::mps::get_dispatch_queue(), ^() {
    @autoreleasepool {
      // torch >= 2.15 asserts that the command buffer is requested on this queue
      id<MTLCommandBuffer> cmd = torch::mps::get_command_buffer();
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:quant];
      bind(enc, q, 0);
      bind(enc, row_scale, 1);
      bind(enc, x, 2);
      [enc setBytes:&uK length:sizeof(uK) atIndex:3];
      [enc setBytes:&uM length:sizeof(uM) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(uMp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:gemm];
      bind(enc, out, 0);
      bind(enc, q, 1);
      bind(enc, w, 2);
      bind(enc, scales, 3);
      bind(enc, row_scale, 4);
      [enc setBytes:&uMp length:sizeof(uMp) atIndex:5];
      [enc setBytes:&uN length:sizeof(uN) atIndex:6];
      [enc setBytes:&uK length:sizeof(uK) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(uN / kBN, uMp / kBM, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      torch::mps::commit();
    }
  });
  return out.narrow(0, 0, M);
}
