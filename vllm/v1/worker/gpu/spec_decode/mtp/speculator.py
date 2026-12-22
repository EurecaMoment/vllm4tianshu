# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn

from vllm.config.compilation import CUDAGraphMode

from vllm.logger import init_logger

from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model


logger = init_logger(__name__)


class MTPSpeculator(AutoRegressiveSpeculator):
    share_mtp_topk_indices: bool = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if (self.vllm_config.additional_config or {}).get(
            "corex_qwen4_mtp_graph_canary", False
        ):
            # First validate capture of the target verifier. The drafter's
            # attention/workspace buffers are managed independently.
            cudagraph_mode = CUDAGraphMode.NONE
        super().init_cudagraph_manager(cudagraph_mode)

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        draft_cls = type(draft_model)
        if self.vllm_config.additional_config.get("corex_qwen4_mtp_canary"):
            if draft_cls.__module__ != "vllm_iluvatar.models.qwen4_exp.mtp":
                raise RuntimeError(
                    f"CoreX Qwen4 MTP requires its native draft, got "
                    f"{draft_cls.__module__}.{draft_cls.__name__}"
                )
            logger.info("Loaded CoreX Qwen4 draft: %s.%s",
                        draft_cls.__module__, draft_cls.__name__)
        set_verification_slots = getattr(
            draft_model.model, "set_verification_slots", None
        )
        if set_verification_slots is not None:
            # The generic drafter writes the index mapping in place before
            # proposal. Both initial and autoregressive calls see this buffer.
            set_verification_slots(self.idx_mapping)
        bind_prefill_rows = getattr(draft_model.model, "bind_prefill_rows", None)
        if bind_prefill_rows is not None:
            bind_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
