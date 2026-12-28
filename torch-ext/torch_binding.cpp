#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("w4a8_linear(Tensor input, Tensor weight, Tensor scales) -> Tensor");
#if defined(METAL_KERNEL)
  ops.impl("w4a8_linear", torch::kMPS, w4a8_linear);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)