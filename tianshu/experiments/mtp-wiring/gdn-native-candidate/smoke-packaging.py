"""Run the minimal GDN packaging controls in separate Python processes."""
import ctypes as C
import importlib.util
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parent


def check_runtime(libname):
    lib = C.CDLL(str(ROOT / libname))
    lib.corex_probe_lookup.restype = C.c_int
    lib.corex_probe_run.argtypes = [C.c_size_t, C.c_size_t]
    lib.corex_probe_run.restype = C.c_int
    output = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    lookup = lib.corex_probe_lookup()
    launch = lib.corex_probe_run(output.data_ptr(), stream)
    print(f"{libname}: lookup={lookup} launch={launch}", flush=True)
    assert (lookup, launch, output.item()) == (0, 0, 42)


def check_driver():
    cuda = C.CDLL("libcuda.so.1")
    cuda.cuModuleLoad.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]
    cuda.cuModuleLoad.restype = C.c_int
    cuda.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
    cuda.cuModuleGetFunction.restype = C.c_int
    cuda.cuLaunchKernel.argtypes = [C.c_void_p, *([C.c_uint] * 7), C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
    cuda.cuLaunchKernel.restype = C.c_int
    output = torch.zeros(1, dtype=torch.int32, device="cuda")
    module, func = C.c_void_p(), C.c_void_p()
    assert (status := cuda.cuModuleLoad(C.byref(module), bytes(ROOT / "probe_ivcore11.cubin"))) == 0, f"cuModuleLoad {status}"
    assert (status := cuda.cuModuleGetFunction(C.byref(func), module, b"corex_packaging_probe")) == 0, f"cuModuleGetFunction {status}"
    pointer = C.c_size_t(output.data_ptr())
    params = (C.c_void_p * 1)(C.cast(C.byref(pointer), C.c_void_p))
    stream = torch.cuda.current_stream().cuda_stream
    assert (status := cuda.cuLaunchKernel(func, 1, 1, 1, 64, 1, 1, 0, stream, params, None)) == 0, f"cuLaunchKernel {status}"
    assert output.item() == 42
    print("driver CUBIN launch PASS", flush=True)


def check_baseline(path):
    spec = importlib.util.spec_from_file_location("_C", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = torch.ones((1, 128), dtype=torch.bfloat16, device="cuda")
    weight = torch.ones(128, dtype=value.dtype, device=value.device)
    result = torch.empty_like(value)
    torch.ops._C.rms_norm(result, value, weight, 1e-5)
    assert result.float().mean().item() > 0.99
    print("baseline native RMS norm PASS", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--driver":
        check_driver()
    elif len(sys.argv) > 1 and sys.argv[1] == "--baseline":
        check_baseline(sys.argv[2])
    elif len(sys.argv) > 1:
        check_runtime(sys.argv[1])
    else:
        cases = [["probe_direct.so"], ["probe_plugin.so"], ["--driver"]]
        failures = [subprocess.run([sys.executable, __file__, *case]).returncode for case in cases]
        sys.exit(int(any(failures)))

