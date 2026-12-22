# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig

from .config import Qwen4ExpTextConfig
from .indexer_corex43 import (
    can_use_native_single_prefill,
    qwen_qsa_indexer_mqa_logits,
    qwen_qsa_indexer_prefill_topk_expand,
    qwen_qsa_indexer_topk_expand,
)
from .qsa_multimodal_rope import pool_paged_keys, rotate_qsa, store_compressed_keys
from .speculative_state import QSAVerificationHistory
from .qsa_cache import (
    QSACompressedKeyCache,
    QSAForwardMetadata,
)


@dataclass
class QSAPoolCarry:
    """Per-request partial sums of the QSA compression group being filled.

    A compression group spans ``compress_ratio`` consecutive positions, so it
    routinely straddles a chunked-prefill boundary and always straddles decode
    steps. Keeping the running fp32 sum here -- one row per (QSA layer,
    request-state slot) -- is what lets the indexer drop its paged ring of raw
    index keys. ``Qwen4ExpModelState`` allocates this and clears a row when a
    request takes the slot; ``Qwen4ExpModel.forward`` refreshes
    ``state_indices`` from its own arguments so it can never go stale.
    """

    acc: torch.Tensor
    """``[num_qsa_layers, max_num_reqs, indexer_head_dim]`` float32."""

    positions: torch.Tensor
    index_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    state_indices: torch.Tensor | None = None
    """Batch row -> state slot. ``None`` on dummy runs, which pool from a zero
    carry and skip the write-back so live rows stay untouched."""


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    ``prefix`` must be the checkpoint's indexer prefix, normally
    ``model.layers.N.self_attn.indexer``.  Consequently the trainable names are
    ``index_qk_proj``, ``q_layernorm`` and ``k_layernorm`` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.rope_sections = config.rope_parameters.get("mrope_section")
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA side cache.
        self.skip_topk = False
        options = vllm_config.additional_config or {}
        self.compact_native_prefill = bool(
            options.get("corex_qsa_compact_native_prefill", False)
        )
        self.serial_verify_topk = bool(options.get("corex_qsa_serial_verify_topk", False))
        self.serial_verify_index_logits = bool(
            options.get("corex_qsa_serial_verify_index_logits", False)
        )
        if (
            (self.serial_verify_topk or self.serial_verify_index_logits)
            and not options.get("corex_qsa_serial_verify_reduction")
        ):
            raise ValueError("Serial QSA index diagnostics require verification spans")

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # Assigned by Qwen4ExpModelState once the model is built: the shared
        # carry and this layer's row block within it.
        self.pool_carry: QSAPoolCarry | None = None
        self.pool_row = -1
        self.verification_history: QSAVerificationHistory | None = None
        self.verification_slots: torch.Tensor | None = None
        self.use_baseline_prefill_pool = False

        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def _rope_table(self, like: torch.Tensor) -> tuple[torch.Tensor, int, bool]:
        """The main attention's rotary table, matched to ``like``'s dtype.

        The indexer rotates the same 64 channels as the main heads and shares
        its table, so this reuses ``rotary_emb``'s own dtype cache instead of
        casting per call.
        """

        cache = self.rotary_emb._match_cos_sin_cache_dtype(like)  # noqa: SLF001
        return (
            cache,
            self.rotary_emb.rotary_dim,
            bool(getattr(self.rotary_emb, "is_neox_style", True)),
        )

    def _metadata(self) -> QSAForwardMetadata | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        return cast(QSAForwardMetadata, metadata[self.compressed_key_cache.prefix])

    def _ensure_workspace(
        self, device: torch.device, rows: int, cols: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.pool_carry is None:
            raise RuntimeError("QSA index workspace must be initialized with the model state")
        logits, request_ids, visible = self.pool_carry.index_workspace
        if logits.device != device or rows > logits.shape[0] or cols > logits.shape[1]:
            raise ValueError("QSA workspace is smaller than the scheduler batch")
        return logits[:rows, :max(cols, 1)], request_ids[:rows], visible[:rows]

    def _run_indexer(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        md: QSAForwardMetadata,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        rows = q.shape[0]
        width = self.output_width
        if out is None:
            out = torch.empty((rows, width), dtype=torch.int32, device=q.device)
        seq_lens = md.seq_lens
        pos = md.logical_positions
        t2r = md.token_to_req

        if md.prefill is not None:
            for chunk in md.prefill.chunks:
                sl = slice(chunk.token_start, chunk.token_end)
                t = chunk.token_end - chunk.token_start
                spans = []
                if self.serial_verify_topk or self.serial_verify_index_logits:
                    for start, end, verify in getattr(self, "serial_reduction_spans", ()):
                        lo = max(start, chunk.token_start) - chunk.token_start
                        hi = min(end, chunk.token_end) - chunk.token_start
                        if lo < hi:
                            spans.append((lo, hi, verify))
                logits_options = {}
                if self.serial_verify_index_logits:
                    decode_spans = tuple((lo, hi) for lo, hi, verify in spans if verify)
                    if decode_spans:
                        logits_options["serial_decode_rows"] = decode_spans
                logits_ws, req_ws, vis_ws = self._ensure_workspace(
                    q.device, t, chunk.max_context_len
                )
                compact = (
                    self.compact_native_prefill
                    and not logits_options
                    and not any(verify for _, _, verify in spans)
                    and logits_ws.stride(1) == 1
                    and can_use_native_single_prefill(
                        q[sl], cache, chunk.cu_seqlens_q, chunk.valid_lens,
                        req_ws, vis_ws, chunk.max_context_len,
                    )
                )
                if compact:
                    # Reuse the contiguous backing slab, changing only this
                    # chunk's logical row stride to match masked_fill's result.
                    logits_ws = logits_ws.as_strided(
                        (t, chunk.max_context_len), (chunk.max_context_len, 1)
                    )
                if compact:
                    logits_options["grouped_prefill_keys"] = True
                if chunk.max_context_len > 0:
                    logits = qwen_qsa_indexer_mqa_logits(
                        q[sl],
                        chunk.cu_seqlens_q,
                        chunk.cu_seq_lens,
                        cache,
                        chunk.block_table,
                        chunk.valid_lens,
                        logits=logits_ws[:t],
                        max_q_len=chunk.max_q_len,
                        max_kv_len=chunk.max_kv_len,
                        max_context_len=chunk.max_context_len,
                        req_ids=req_ws[:t],
                        vis_cap=vis_ws[:t],
                        backend="ixformer_native",
                        **logits_options,
                    )
                else:
                    logits = logits_ws[:t]
                if compact:
                    qwen_qsa_indexer_prefill_topk_expand(
                        logits, chunk.valid_lens, pos[sl], seq_lens, t2r[sl],
                        self.token_topk, self.compress_ratio, out[sl],
                    )
                    continue
                topk_spans = spans if self.serial_verify_topk else ()
                if not any(verify for _, _, verify in topk_spans):
                    topk_spans = ((0, t, False),)
                for lo, hi, verify in topk_spans:
                    local = slice(lo, hi)
                    token_rows = slice(chunk.token_start + lo, chunk.token_start + hi)
                    qwen_qsa_indexer_topk_expand(
                        logits[local],
                        chunk.valid_lens[local],
                        pos[token_rows],
                        seq_lens,
                        t2r[token_rows],
                        self.token_topk,
                        self.compress_ratio,
                        out[token_rows],
                        backend="ixformer_native",
                        stable_decode=verify,
                    )

        if md.num_decodes > 0 and md.decode is not None:
            d = md.decode
            t = md.num_decode_tokens
            logits_ws, req_ws, vis_ws = self._ensure_workspace(
                q.device, t, d.max_context_len
            )
            logits = qwen_qsa_indexer_mqa_logits(
                q[:t],
                d.cu_seqlens_q,
                d.cu_seqlens_kv,
                cache,
                d.block_table,
                d.valid_lens,
                logits=logits_ws[:t],
                max_q_len=d.max_q_len,
                max_kv_len=d.max_kv_len,
                max_context_len=d.max_context_len,
                req_ids=req_ws[:t],
                vis_cap=vis_ws[:t],
                backend="ixformer_native",
            )
            qwen_qsa_indexer_topk_expand(
                logits,
                d.valid_lens,
                pos[:t],
                seq_lens,
                t2r[:t],
                self.token_topk,
                self.compress_ratio,
                out[:t],
                backend="ixformer_native",
                stable_decode=True,
            )
        return out

    def _run_last_prefill_row(
        self,
        query: torch.Tensor,
        cache: torch.Tensor,
        metadata: QSAForwardMetadata,
        row: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        # One prefill request, possibly partitioned by the QSA workspace budget.
        # Its terminal query belongs to the final chunk. Preserve the full KV
        # sequence and the existing prefill scoring and TopK implementations.
        assert metadata.prefill is not None
        chunk = metadata.prefill.chunks[-1]
        offsets = torch.arange(2, device=query.device, dtype=chunk.cu_seqlens_q.dtype)
        compact_chunk = replace(
            chunk,
            token_start=0,
            token_end=1,
            cu_seqlens_q=offsets,
            valid_lens=chunk.valid_lens.index_select(0, row - chunk.token_start),
            max_q_len=1,
        )
        compact_metadata = replace(
            metadata,
            logical_positions=metadata.logical_positions.index_select(0, row),
            token_to_req=metadata.token_to_req.index_select(0, row),
            num_actual_tokens=1,
            num_prefill_tokens=1,
            prefill=replace(metadata.prefill, chunks=[compact_chunk]),
        )
        return self._run_indexer(query.index_select(0, row), cache, compact_metadata, out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        draft_last_row: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fixed-width request-relative token indices padded with ``-1``."""

        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result

        compressed_metadata = metadata
        num_tokens = compressed_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_tokens]
        positions = positions[..., :num_tokens]

        # Q/K projection
        projected_qk, _ = self.index_qk_proj(hidden_states)
        projected_q, raw_keys = projected_qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        compressed_key_cache = self.compressed_key_cache.kv_cache
        cos_sin_cache, rotary_dim, _ = self._rope_table(projected_qk)
        q = self.q_layernorm(
            projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
        )
        q = rotate_qsa(q, positions, cos_sin_cache, rotary_dim, self.rope_sections)
        carry = self.pool_carry
        if carry is None:
            raise RuntimeError("QSA compression requires per-request state")
        thw = positions if positions.ndim == 2 else positions.expand(3, -1)
        raw_keys = raw_keys.reshape(-1, self.index_head_dim)
        offsets = compressed_metadata.query_start_loc
        token_rows = compressed_metadata.token_to_req
        logical_positions = compressed_metadata.logical_positions
        history = self.verification_history
        slots = self.verification_slots
        if slots is None:
            slots = carry.state_indices
        if history is None or self.use_baseline_prefill_pool:
            pooled, group_thw = pool_paged_keys(
                raw_keys, thw, offsets, token_rows, logical_positions,
                carry.acc[self.pool_row], carry.positions[self.pool_row],
                carry.state_indices, self.compress_ratio,
            )
            if history is not None and slots is not None:
                # Speculative verification resumes from the original raw-key
                # journal. Keep it warm even when prefill uses the old pool.
                history.record(
                    raw_keys, thw, offsets, logical_positions,
                    slots[:offsets.numel() - 1],
                )
        else:
            if slots is None:
                slots = offsets.new_full((offsets.numel() - 1,), -1)
            pooled, group_thw = history.pool(
                raw_keys, thw, offsets, token_rows, logical_positions,
                slots[:offsets.numel() - 1], self.compress_ratio,
            )
        group_positions = group_thw if positions.ndim == 2 else group_thw[0]
        k = self.k_layernorm(pooled[:, None, :])
        k = rotate_qsa(k, group_positions, cos_sin_cache, rotary_dim, self.rope_sections)
        store_compressed_keys(k[:, 0], compressed_key_cache, compressed_metadata.slot_mapping)

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out

        if draft_last_row is not None:
            return self._run_last_prefill_row(
                q, compressed_key_cache, compressed_metadata, draft_last_row, out
            )
        return self._run_indexer(q, compressed_key_cache, compressed_metadata, out)


__all__ = ["QSAIndexer", "QSAPoolCarry"]
