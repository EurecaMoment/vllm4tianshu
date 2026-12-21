import torch
import vllm_iluvatar._C
from vllm.platforms import current_platform
from vllm.plugins import load_general_plugins

print(torch.__version__, current_platform, flush=True)
load_general_plugins()
from vllm_iluvatar.models.qwen4_exp.model import Qwen4ExpForConditionalGeneration
print(Qwen4ExpForConditionalGeneration, flush=True)

from vllm import ModelRegistry
model_cls = ModelRegistry.models["Qwen4ExpForConditionalGeneration"].load_model_cls()
assert model_cls is Qwen4ExpForConditionalGeneration
from vllm_iluvatar.models.qwen4_exp.model_state import Qwen4ExpModelState
print("CoreX model registry and V2 state", model_cls, Qwen4ExpModelState, flush=True)
