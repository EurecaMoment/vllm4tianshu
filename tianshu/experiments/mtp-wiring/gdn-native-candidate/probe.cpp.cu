// A single-store device image to isolate CoreX launch and registration.
#include <cstdint>
#include <cuda_runtime.h>

extern "C" __global__ void corex_packaging_probe(int* output) {
  output[0] = 42;
}

extern "C" int corex_probe_lookup() {
  cudaFuncAttributes attributes{};
  return cudaFuncGetAttributes(&attributes, corex_packaging_probe);
}

extern "C" int corex_probe_run(uintptr_t output, uintptr_t stream) {
  corex_packaging_probe<<<1, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<int*>(output));
  return cudaGetLastError();
}

