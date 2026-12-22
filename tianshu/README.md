# vLLM for Tianshu (CoreX 4.3)

This branch is based on upstream vLLM v0.31.0 (`db9527a46873454610df6dbedf79a36d6bf1a7f6`). The plugin source is derived from Deep-Spark/vllm-iluvatar commit `4abbacc741dad3f28250a44c825f8f16d54f3bdf` with the CoreX 4.3 compatibility changes. The transplanted vLLM and plugin files incorporate the accepted Qwen4 runtime overlays. See `production-overlays.json` for source provenance. The fork packages the long QSA and HC tail functions as sibling modules and splits the flat QSA indexer into indexing and TopK modules. The provenance map records source files and is separate from the live Docker bind configuration. The BF16 MoE tuning table is in `moe-configs/`.

## Runtime

The validated runtime used host driver 4.3.0, CoreX 1.2.0, Python 3.10, torch 2.7.1+corex.1.2.0, TG-V200 and the vendor image `vllm_corex_261013:261013`. Install the additional dependencies in `requirements-corex43.txt` into that environment. The bundled Transformers 5.17.0 compatibility source and plugin metadata are on the launcher PYTHONPATH. CoreX, the vendor torch/ixformer runtime, and checkpoint weights are external dependencies. Build the plugin with `bash tianshu/build-corex43.sh` inside the vendor development environment.

Prepare an original Qwen4-35B-A3B checkpoint view with `tianshu/prepare-model.py` (expects the original checkpoint and its `tokenizer-compat` assets). The checkpoint configuration aliases the Qwen4 MoE architecture to the matching Qwen4 Exp implementation. This preserves the original BF16 weight shards. Run `python3 tianshu/prepare-model.py /path/to/weights /path/to/model` to construct the model view and symlink the original shards.

Start one TP2 replica from the prepared model directory:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash tianshu/serve.sh /path/to/model --port 18038
```

The production configuration keeps 262144 context, 16 sequences, 4096 batched tokens, a one-token native MTP draft and target-model CUDA Graph. Additional replicas use distinct physical GPU pairs and ports. The vendor runtime is required, including its native extension and compiler. The consolidated repository launcher is a source reproduction entry point; it has not yet been deployed on the live service.

## Experiments

`experiments/` preserves candidate implementation sources for GDN, QSA, MoE, MTP and communication. They are not imported by the production launcher. Some candidates failed output parity, throughput or stability tests, so they must be revalidated before enabling them. The source-only regression scripts under `tests/` retain their original vendor-runtime assumptions.

The initial BF16 MoE tuning baseline on four TP2 replicas used 64 concurrent 1024-input/128-output requests, 426.69 output tokens/s aggregate and 8.03 s P95 TTFT, and passed the 262112-input-token multimodal fixture. Subsequent results are versioned against that runtime and use the same request shapes.
