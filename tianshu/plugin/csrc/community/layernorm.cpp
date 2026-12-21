// SPDX-License-Identifier: Apache-2.0
#include <torch/all.h>

#include "ops.h"

namespace vllm_iluvatar {

void rms_norm(torch::Tensor& result, torch::Tensor& input, torch::Tensor& weight,
              double epsilon) {
  auto values = input.to(at::kFloat);
  auto inverse_rms = at::rsqrt(values.square().mean(-1, true) + epsilon);
  result.copy_((values * inverse_rms) * weight);
}

}  // namespace vllm_iluvatar
