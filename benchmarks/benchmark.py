import torch

from kernels.benchmark import Benchmark


class W4a8LinearBenchmark(Benchmark):
    """Transformer-sized linear: 4352 tokens, 4608 -> 12288, bfloat16."""

    def setup(self):
        m, k, n = 4352, 4608, 12288
        torch.manual_seed(0)
        w = torch.randn(n, k) * 0.02
        self.x = torch.randn(m, k, dtype=torch.bfloat16).to(self.device)
        self.dense = w.to(self.device, torch.bfloat16)
        weight, scales = self.kernel.pack_weight(w)
        self.weight, self.scales = weight.to(self.device), scales.to(self.device)

    def benchmark_w4a8(self):
        self.kernel.w4a8_linear(self.x, self.weight, self.scales)

    def benchmark_dense_bf16(self):
        torch.mm(self.x, self.dense.T)
