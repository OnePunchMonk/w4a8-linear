#pragma once

#include <torch/torch.h>

torch::Tensor w4a8_linear(torch::Tensor const &input, torch::Tensor const &weight,
                          torch::Tensor const &scales);
