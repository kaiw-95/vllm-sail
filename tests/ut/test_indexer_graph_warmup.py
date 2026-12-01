# SPDX-License-Identifier: Apache-2.0
"""Short-context eager warmup must initialize the captured indexer path."""

from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch


@pytest.fixture
def harness(modules):
    graph_mode = NS(NONE="none", PIECEWISE="piecewise", FULL="full")
    state = NS(
        ppu=True,
        mode=graph_mode.NONE,
        capturing=False,
        ready=False,
        calls=0,
        fail=False,
        max_seq_len=1,
    )

    class Query:
        def view(self, *shape):
            return self

    class Indexer:
        k_cache = NS(prefix="cache")
        compress_ratio = 4
        topk_tokens = 512
        n_head = 64
        head_dim = 128

        def _wq_b_proj(self, qr, qr_scale):
            if state.capturing and not state.ready:
                raise RuntimeError("HGGC_ERROR_STREAM_CAPTURE_UNSUPPORTED")
            state.ready = True
            state.calls += 1
            if state.fail:
                raise ValueError("warmup failed")
            return Query()

        def _q_rope_quant(self, positions, q, rotary_emb, weights):
            return q, weights

        def forward(
            self,
            hidden,
            qr,
            kv,
            weights,
            positions,
            rope,
            qr_scale=None,
            skip_compressor=False,
        ):
            if state.max_seq_len // 4 <= 512 and not state.capturing:
                return None, None, None
            return self._wq_b_proj(qr, qr_scale)

    class Attention:
        def __init__(self):
            self.indexer = self._get_indexer_cls(None)()

    class Model:
        def __init__(self, *, vllm_config, prefix):
            self.indexer = attention_cls().indexer

        def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds):
            return self.indexer.forward(None, "qr", None, "weights", positions, "rope")

    class DefaultModelState:
        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            return {"positions": "dummy-pos"}

    modules(
        "torch",
        cuda=NS(is_current_stream_capturing=lambda: state.capturing),
        nn=NS(Module=object),
        Tensor=object,
    )
    modules("vllm.config", VllmConfig=object, CUDAGraphMode=graph_mode)
    modules("vllm.platforms", current_platform=NS(is_ppu=lambda: state.ppu))
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: NS(
            cudagraph_runtime_mode=state.mode,
            attn_metadata={"cache": NS(max_seq_len=state.max_seq_len)},
        ),
    )
    modules("vllm.models.deepseek_v4.attention", DeepseekV4Indexer=Indexer)
    modules(
        "vllm.models.deepseek_v4.nvidia.flashmla", DeepseekV4FlashMLAAttention=Attention
    )
    modules("vllm.models.deepseek_v4.nvidia.model", DeepseekV4ForCausalLM=Model)
    modules("vllm.model_executor.models.utils", WeightsMapper=object)
    modules(
        "vllm.v1.worker.gpu.model_states.default", DefaultModelState=DefaultModelState
    )

    base = "vllm_sail/models/deepseek_v4"
    indexer = load_patch(f"{base}/indexer.py")
    modules(
        "vllm_sail.models.deepseek_v4.indexer",
        GRAPH_WARMUP=indexer.GRAPH_WARMUP,
        DeepseekV4Indexer=indexer.DeepseekV4Indexer,
    )
    model_state = load_patch(f"{base}/model_state.py")
    modules(
        "vllm_sail.models.deepseek_v4.model_state",
        DeepseekV4ModelState=model_state.DeepseekV4ModelState,
    )
    modules(
        "vllm_sail.models.deepseek_v4.ops.o_proj",
        compute_fp8_einsum_recipe=lambda: (None, False),
        deep_gemm_fp8_channel_o_proj=None,
        deep_gemm_fp8_o_proj=None,
        deep_gemm_int8_o_proj=None,
    )
    attention_cls = load_patch(f"{base}/flashmla.py").DeepseekV4FlashMLAAttention
    model_cls = load_patch(f"{base}/model.py").DeepseekV4ForCausalLM
    config = NS(model_config=NS(hf_config=NS()))
    model = model_cls(vllm_config=config)
    dummy_inputs = model.get_model_state_cls()().prepare_dummy_inputs(1, 1)
    assert dummy_inputs["positions"] == "dummy-pos"

    def run():
        return model.forward(None, "pos")

    def capture(prepare=None, *, stream_capturing=True):
        model.forward(None, **dummy_inputs)
        if prepare is not None:
            prepare()
        state.mode = graph_mode.PIECEWISE
        state.capturing = stream_capturing
        try:
            return model.forward(None, **dummy_inputs)
        finally:
            state.capturing = False
            state.mode = graph_mode.NONE

    return state, capture, run


def test_short_context_projection_is_ready_before_capture(harness):
    state, capture, run = harness
    assert run() == (None, None, None)
    assert state.calls == 0
    capture()
    assert state.ready
    assert state.calls == 2
    run()
    assert state.calls == 2  # ordinary short-context inference stays cheap


def test_warmup_scope_restores_on_error(harness):
    state, capture, run = harness
    state.fail = True
    with pytest.raises(ValueError, match="warmup failed"):
        capture()
    state.fail = False
    before = state.calls
    run()
    assert state.calls == before


def test_warmup_scope_ends_before_capture_preparation(harness):
    state, capture, run = harness

    def prepare():
        assert run() == (None, None, None)
        assert state.calls == 1

    capture(prepare=prepare)
    assert state.calls == 2


def test_piecewise_forward_outside_capture_stream_does_not_prewarm(harness):
    state, capture, _ = harness
    capture(stream_capturing=False)
    assert state.calls == 1


def test_non_ppu_keeps_original_behavior(harness):
    state, capture, _ = harness
    state.ppu = False
    with pytest.raises(RuntimeError, match="STREAM_CAPTURE_UNSUPPORTED"):
        capture()
    assert state.calls == 0


def test_long_context_warmup_does_not_duplicate_projection(harness):
    state, capture, _ = harness
    state.max_seq_len = 8192
    capture()
    assert state.calls == 2
