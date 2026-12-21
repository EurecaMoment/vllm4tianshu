import importlib.util
import torch
import ixformer

spec = importlib.util.spec_from_file_location("_C", "/work/build/vendor-on-legacy/_C.so")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
assert torch.cuda.device_count() == 1
torch.manual_seed(42)
for shape in [(1, 2560), (64, 2560), (2, 8, 2560)]:
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    for source in (x, x[..., ::2]):
        w = torch.randn(source.shape[-1], device="cuda", dtype=torch.bfloat16)
        result = torch.empty_like(source)
        torch.ops._C.rms_norm(result, source, w, 1e-6)
        ref = torch.nn.functional.rms_norm(source.float(), (w.numel(),), w.float(), 1e-6)
        torch.testing.assert_close(result, ref.bfloat16(), atol=0, rtol=0)
        print(tuple(source.shape), "strides", source.stride(), "BF16 exact", flush=True)
