# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PPU DeepSeek V3.2 and GLM DSA backbone, adapted from vLLM baf1dbed."""

from copy import copy
from itertools import islice

import torch
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_embed_norm import make_input_embedding
from vllm.model_executor.layers.fused_moe import RoutedScaleMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2MLAAttention,
    DeepseekV2MLP,
    DeepseekV2Model,
    DeepseekV2MoE,
    _get_llama_4_scaling,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    compute_skip_topk_layers,
    copy_pp_buffers,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    pp_topk_buffers,
)
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)


class DeepseekV32DecoderLayer(torch.nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder: SparseMLAIndexGroupBuilder | None = None,
    ) -> None:
        super().__init__()

        if config is None:
            config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)

        # This MLA wrapper calls the PPU-adapted Indexer and sparse CustomOp.
        self.self_attn = DeepseekV2MLAAttention(
            vllm_config=vllm_config,
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )

        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        ):
            # The next layer reduces the TP partial before its input norm.
            self.mlp = DeepseekV2MoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.mlp",
                routed_scale_mode=(
                    RoutedScaleMode.OUTPUT_FP16_GUARD
                    if vllm_config.model_config.dtype == torch.float16
                    else RoutedScaleMode.ROUTER
                ),
            )
        else:
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
                is_sequence_parallel=self.use_sequence_parallel,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_num_tokens = positions.shape[0]
        use_sequence_parallel = (
            self.use_sequence_parallel or hidden_states.shape[0] < full_num_tokens
        )

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            if not use_sequence_parallel:
                hidden_states = tensor_model_parallel_all_reduce(hidden_states)
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        # self_attn's o_proj runs reduce_results=False; reduce before RMSNorm.
        if use_sequence_parallel:
            # The shared MLA wrapper expects full token rows, including at TP > 1
            # when a one-token shard has the same shape as the unsharded input.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        hidden_states = self.self_attn(positions, hidden_states, llama_4_scaling)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states / self.routed_scaling_factor
            if self.layer_idx == 0:
                residual = residual / self.routed_scaling_factor
        if use_sequence_parallel:
            hidden_states = sp_reduce_scatter(hidden_states)
        else:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        if use_sequence_parallel and not self.use_sequence_parallel:
            # These MLP/expert weights retain their existing TP/EP layout.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            hidden_states = self.mlp(hidden_states)
            hidden_states = sp_reduce_scatter(hidden_states)
        elif self.use_sequence_parallel and isinstance(self.mlp, DeepseekV2MoE):
            hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
        else:
            hidden_states = self.mlp(hidden_states)
        if hidden_states.dtype == torch.float16 and isinstance(self.mlp, DeepseekV2MLP):
            hidden_states = hidden_states / self.routed_scaling_factor
        return hidden_states, residual


class DeepseekV32Model(torch.nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        from vllm.platforms import current_platform

        self.device = current_platform.device_type

        self.vocab_size = config.vocab_size
        parallel_config = vllm_config.parallel_config
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe
        # DSA is always sparse (has index_topk); allocate the shared top-k
        # buffer the indexer writes and the sparse MLA backend reads.
        self.is_v32 = True
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            self.topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = make_input_embedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
                tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Shared MLA reads index_topk_pattern. Use the same layer selection
        # as V3.2 PP buffer transport when GLM supplies explicit indexer_types.
        decoder_config = config
        if getattr(config, "indexer_types", None) is not None:
            decoder_config = copy(config)
            skip = compute_skip_topk_layers(config)
            decoder_config.index_topk_pattern = [
                "S" if i in skip else "F" for i in range(config.num_hidden_layers)
            ]
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV32DecoderLayer(
                vllm_config=vllm_config,
                config=decoder_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                index_group_builder=index_group_builder,
            ),
            prefix=f"{prefix}.layers",
        )
        speculative_config = vllm_config.speculative_config
        attention_config = vllm_config.attention_config
        self.residual_sp_min_tokens = envs.VLLM_RESIDUAL_SP_MIN_TOKENS
        # Preserve LoRA's global row mapping and auxiliary-state layouts.
        self.use_residual_sequence_parallel = (
            self.residual_sp_min_tokens > 0
            and parallel_config.tensor_parallel_size > 1
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
            and vllm_config.lora_config is None
            and attention_config.hisparse_config is None
            and (
                speculative_config is None
                or not speculative_config.uses_aux_hidden_states
            )
            and not envs.VLLM_BATCH_INVARIANT
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.pp_buffers = pp_topk_buffers(
            config, self.topk_indices_buffer, range(config.num_hidden_layers)
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size, self.pp_buffers
        )

        self.aux_hidden_state_layers = tuple[int, ...]()
        self.use_mha = False
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=parallel_config.enable_eplb
        )
        self.num_redundant_experts = parallel_config.eplb_config.num_redundant_experts

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        full_num_tokens = positions.shape[0]
        use_sequence_parallel = self.use_sequence_parallel or (
            self.use_residual_sequence_parallel
            and is_sequence_parallel_active(
                True, full_num_tokens, self.residual_sp_min_tokens
            )
        )
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            copy_pp_buffers(intermediate_tensors, self.pp_buffers)
        # Later PP stages receive the TP-reduced residual stream, like an embedding.
        residual = None

        if use_sequence_parallel:
            if (
                self.use_sequence_parallel
                and envs.VLLM_MOE_SKIP_PADDING
                and is_forward_context_available()
            ):
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)

        llama_4_scaling = None
        if (scaling := getattr(self.config, "llama_4_scaling", None)) is not None:
            llama_4_scaling = _get_llama_4_scaling(
                original_max_position_embeddings=scaling[
                    "original_max_position_embeddings"
                ],
                scaling_beta=scaling["beta"],
                positions=positions,
            )

        aux_hidden_states = []
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            if idx in self.aux_hidden_state_layers:
                # The preceding MLP's TP partial must be reduced before it
                # becomes an Eagle feature. The layer can normalize this stream
                # as it would the embedding at the start of a PP stage.
                if residual is not None:
                    if not use_sequence_parallel:
                        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
                    hidden_states = hidden_states + residual
                    residual = None
                # Fused residual norms in subsequent layers may write in place.
                aux_hidden_states.append(hidden_states.clone())
            hidden_states, residual = layer(
                positions, hidden_states, residual, llama_4_scaling
            )

        if not get_pp_group().is_last_rank:
            # PP send/recv needs full-token, TP-replicated tensors.
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states + residual)
                hidden_states = hidden_states[:full_num_tokens]
            else:
                hidden_states = residual + tensor_model_parallel_all_reduce(
                    hidden_states
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **{k: v[:full_num_tokens] for k, v in self.pp_buffers.items()},
                }
            )

        if not use_sequence_parallel:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        hidden_states, final_residual = self.norm(hidden_states, residual)
        if self.end_layer in self.aux_hidden_state_layers:
            aux_hidden_states.append(final_residual)
        if use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                packed_hidden_states = torch.cat(
                    [hidden_states, *aux_hidden_states], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)
                packed_hidden_states = packed_hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = packed_hidden_states.split(
                    hidden_size, dim=-1
                )
            else:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    # This loader handles separate indexer weights and scales, skipped indexer
    # layers, PP ownership and experts for the PPU MLA parameter layout.
    load_weights = DeepseekV2Model.load_weights


class DeepseekV32ForCausalLM(DeepseekV2ForCausalLM):
    """DSA causal LM — DeepSeek V2/V3 orchestration with the DSA backbone.

    Serves DeepSeek V3.2 and any architecture reusing DSA (e.g. GLM-5.2).
    """

    model_cls = DeepseekV32Model

    def set_moe_parameters(self):
        # Same as the base, but keyed on the MoE block type rather than the
        # decoder-layer type (DeepseekV32DecoderLayer is a plain nn.Module).
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, DeepseekV2MoE):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)
        self.extract_moe_parameters(example_moe)


class GlmMoeDsaForCausalLM(DeepseekV32ForCausalLM):
    """GLM DSA checkpoints share the V3.2 backbone and loader."""
