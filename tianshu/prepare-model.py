"""Expose the checkpoint to CoreX's Qwen4 implementation through config aliases."""
from pathlib import Path
import json
import shutil
import sys

source = Path(sys.argv[1]).resolve()
view = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(__file__).parent / "model"
view.mkdir(exist_ok=True)
config = json.loads((source / "config.json").read_text())
assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
assert config["model_type"] == "qwen4_moe"
assert config["text_config"]["model_type"] == "qwen4_moe_text"
assert config["vision_config"]["model_type"] == "qwen4_moe_vision"
config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
config["model_type"] = "qwen4_exp"
config["text_config"]["model_type"] = "qwen4_exp_text"
config["vision_config"]["model_type"] = "qwen4_exp"
(view / "config.json").write_text(json.dumps(config, indent=2) + "\n")

for name in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
    data = json.loads((source / name).read_text())
    assert data["processor_class"] == "Qwen4VLProcessor"
    data["processor_class"] = "Qwen3VLProcessor"
    data.pop("auto_map", None)
    (view / name).write_text(json.dumps(data, indent=2) + "\n")

for name in ("generation_config.json", "model.safetensors.index.json"):
    shutil.copyfile(source / name, view / name)
for path in (source / "tokenizer-compat").iterdir():
    if path.is_file():
        shutil.copyfile(path, view / path.name)

index = json.loads((source / "model.safetensors.index.json").read_text())
for shard in sorted(set(index["weight_map"].values())):
    assert (source / shard).is_file()
    link = view / shard
    if not link.is_symlink():
        link.symlink_to(source / shard)
print("Prepared", len(set(index["weight_map"].values())), "original weight shards")
