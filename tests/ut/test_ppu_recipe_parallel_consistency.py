# SPDX-License-Identifier: Apache-2.0
"""Compare single-node CI policies after resolution. Run with -s to see deltas."""

import json
import os
from itertools import combinations
from pathlib import Path
from pprint import pformat

import pytest
import yaml

from scripts.ci import ppu_recipe as recipe
from scripts.ci.ppu_e2e_select import build_recipe_matrix

TP = "--tensor-parallel-size"
DP = "--data-parallel-size"
PP = "--pipeline-parallel-size"
EP = "--enable-expert-parallel"
ALL2ALL = "--all2all-backend"

# Deployment coverage on M890. Pin just the reviewed differences (TP -> DP),
# including side effects of the latency presets. None means absent.
TP4_TO_DP8 = {
    TP: (4, 1),
    DP: (1, 8),
    EP: (False, True),
    ALL2ALL: (None, "deepep_low_latency"),
    "ppu_count": (4, 8),
    "HGGC_EMBEDDED_COPY_THRESHOLD": (None, "0x10000"),
}
DEPLOYMENTS = {
    ("deepseek-v4-flash", "deepseek-v4-flash-dp-ep"): {
        **TP4_TO_DP8,
        "--seed": ("0", None),
        "--speculative-config": (
            None,
            {
                "method": "dspark",
                "draft_sample_method": "probabilistic",
                "num_speculative_tokens": 5,
            },
        ),
        "--compilation-config": (
            None,
            {"cudagraph_mode": "FULL_DECODE_ONLY", "custom_ops": ["all"]},
        ),
        "--max-model-len": (None, "-1"),  # auto
        "--max-num-batched-tokens": (None, "1024"),
        "--max-num-seqs": (None, "128"),
        "--distributed-timeout-seconds": (None, "3600"),
        "--cpu-distributed-timeout-seconds": (None, "3600"),
        "VLLM_ENGINE_READY_TIMEOUT_S": (None, "60000"),
    },
    ("qwen3.8-flash-next", "qwen3.8-flash-next-dp8-ep"): {
        **TP4_TO_DP8,
        "devices_per_node": (4, 8),
        "--gpu-memory-utilization": ("0.95", "0.9"),
        "--max-num-seqs": ("256", None),
        "--engram-config": (None, {"cpu_offload": True, "embedding_across_dp": True}),
        "VLLM_PLE_CPU_OFFLOAD": (None, "1"),
    },
}


def _serving(resolved, scheduled):
    # Include the endpoint flags from argv. Reuse the resolver's normalization
    # of --x=y, numeric units, auto/-1, and JSON (including nested objects).
    argv = resolved["argv"]
    assert argv[:3] == ["vllm", "serve", resolved["resolved_model"]]
    items, env = recipe._canonical_serving_signature({**resolved, "flags": argv[3:]})
    flags = {key: True if value is None else value for key, value in items}
    for key in recipe.JSON_FLAGS & flags.keys():
        flags[key] = json.loads(flags[key])
    for positive, *negative in recipe.INVERSE_BOOLEAN_GROUPS:
        for alias in negative:
            if alias in flags:
                del flags[alias]
                flags[positive] = False
    flags.setdefault(EP, False)
    for axis in (TP, DP, PP):
        flags[axis] = int(flags.get(axis, 1))

    # Single-node CI runs every DP rank locally. EP shares the ranks. The
    # topology is a capacity bound (DeepSeek TP4 runs on an eight-card node).
    assert resolved["topology"]["kind"] == "single_node"
    assert resolved["topology"]["nodes"] == 1
    assert flags[DP] == resolved["dp_size"] == resolved["dp_size_local"]
    pcp = int(flags.get("--prefill-context-parallel-size", 1))
    world = flags[TP] * flags[DP] * flags[PP] * pcp
    assert scheduled == resolved["ppu_count"] == world, "ppu_count vs parallel sizes"
    capacity = resolved["topology"]["devices_per_node"]
    assert world <= capacity, "parallel sizes exceed devices_per_node"
    return {
        **flags,
        **dict(env),
        "runtime_env": resolved["runtime_env"],
        "ppu_count": scheduled,
        "devices_per_node": capacity,
    }


def _case(policy_path: Path, tier: str, scheduled: int, root=recipe.REPO_ROOT):
    policy = yaml.safe_load(policy_path.read_text())
    resolved = recipe.resolve_recipe(
        root / policy["recipe"],
        policy_path=policy_path,
        base_dir=root,
        tier=tier,
        base_env={},
    )
    evaluation = None
    if tier == "model_sanity":
        # Presets select the shared server. Keep every other field of every stage.
        evaluation = policy["tiers"][tier]
        for stage in evaluation["stages"]:
            stage.pop("preset", None)
        evaluation["accuracy_gate"] = policy.get("accuracy_gate")
    return resolved, _serving(resolved, scheduled), evaluation


def _same_group(a, b):
    if any(a[k] != b[k] for k in ("model_id", "hardware", "precision")):
        return False
    # Distinct weight variants can have independent goldens. Variant aliases
    # sharing the checkpoint must still participate in the comparison.
    return not (
        a["variant"] != b["variant"]
        and a["hf_model_id"] != b["hf_model_id"]
        and a["golden_model_key"] != b["golden_model_key"]
    )


def _compare(pair, left, right, *, deployment=None, axes=None):
    a, before, evaluation = left
    b, after, other_evaluation = right
    for key in (
        "hf_model_id",
        "resolved_model",
        "golden_model_key",
        "draft_hf_model_id",
    ):
        assert a.get(key) == b.get(key), f"{pair} mismatched {key}"
    assert evaluation == other_evaluation, f"{pair} evaluation drift"
    delta = {
        key: (before.get(key), after.get(key))
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key)
    }
    report = f"{a['tier']} {pair[0]} -> {pair[1]}\n{pformat(delta)}"
    assert delta.keys() - {"devices_per_node"}, f"duplicate launch: {report}"
    if deployment is not None:
        print(report)
        assert delta == deployment, report
    elif axes is not None:
        # A controlled comparison keeps the same device budget and workload.
        assert axes <= {TP, DP, PP, EP, ALL2ALL, "--data-parallel-size-local"}
        assert axes & {TP, DP, PP, EP}
        assert delta.keys() == axes, report
    elif a["tier"] == "model_sanity":
        pytest.fail(f"Declare deployment differences or controlled axes for {report}")


@pytest.mark.parametrize("tier", ["fast_sanity", "model_sanity"])
def test_selected_parallel_policies(tier, monkeypatch):
    # Match a clean selector invocation even on hosts configured for serving.
    for key in list(os.environ):
        if key.startswith(("VLLM_", "PPU_", "CUDA_VISIBLE_DEVICES")):
            monkeypatch.delenv(key)
    rows = build_recipe_matrix("all", tier, hardware=None)["include"]
    cases = {
        row["key"]: _case(recipe.REPO_ROOT / row["policy_path"], tier, row["ppu_count"])
        for row in rows
    }

    seen = set()
    for pair in combinations(sorted(cases), 2):
        left, right = (cases[key] for key in pair)
        if not _same_group(left[0], right[0]):
            continue
        seen.add(pair)
        # Fast-only policies also cover independent feature paths. Check their
        # identity and uniqueness without imposing a common benchmark contract.
        _compare(pair, left, right, deployment=DEPLOYMENTS.get(pair))
    assert DEPLOYMENTS.keys() <= seen, "expected deployment pair missing or split"


CONTROL_AXES = {TP, DP, EP, ALL2ALL}


def _controls(tmp_path, *, args=(), env=None, parallel=None, scheduled=4):
    """Resolve two tiny policies through the same path as the selected rows."""
    alternate = [
        "--max-model-len=16K",
        '--compilation-config={"custom_ops":["all"],"mode":0}',
    ]
    if parallel is None:
        parallel = [TP, "1", DP, "4", EP, ALL2ALL, "deepep_low_latency"]
    alternate.extend(parallel)
    doc = {
        "schema_version": recipe.SERVING_SCHEMA,
        "ppu": {
            "framework": "vllm",
            "visibility": "public",
            "assets": {"model": "example", "tokenizer": "example"},
            "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 4},
        },
        "model": {
            "model_id": "Example/Model",
            "base_args": [
                TP,
                "4",
                "--compilation-config",
                '{"mode": 0, "custom_ops": ["all"]}',
                "--max-model-len",
                "16384",
            ],
        },
        "variants": {"default": {"precision": "bf16"}},
        "presets": {"decode": {"args": [*alternate, *args], "env": env or {}}},
    }
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(doc))
    cases = []
    for preset in (None, "decode"):
        stages = [
            {"kind": "sanity", "probe": {"max_tokens": 16}},
            {"kind": "evalscope", "generation": {"top_p": 0.95}},
            {"kind": "bench", "cache_mode": "sanity_throughput_guard"},
        ]
        for stage in stages:
            stage.update(id=stage["kind"], cache="enabled")
            if preset:
                stage["preset"] = preset
        policy = {
            "schema_version": recipe.POLICY_SCHEMA,
            "recipe": "recipe.yaml",
            "model_id": doc["model"]["model_id"],
            "hardware": "zhenwu_m890",
            "tiers": {"model_sanity": {"stages": stages}},
        }
        path = tmp_path / f"{preset or 'base'}.yaml"
        path.write_text(yaml.safe_dump(policy))
        cases.append(_case(path, "model_sanity", scheduled if preset else 4, tmp_path))
    return cases


def test_controlled_parallel_change(tmp_path):
    cases = _controls(tmp_path)
    _compare(("base", "decode"), *cases, axes=CONTROL_AXES)
    with pytest.raises(AssertionError, match="all2all-backend"):
        _compare(("base", "decode"), *cases, axes=CONTROL_AXES - {ALL2ALL})
    pipeline = _controls(tmp_path, parallel=[TP, "2", PP, "2"])
    _compare(("base", "decode"), *pipeline, axes={TP, PP})


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'),
        ("--compilation-config", '{"mode":1,"custom_ops":["all"]}'),
        ("--kv-cache-dtype", "fp8"),
        ("--engram-config", '{"cpu_offload":true}'),
        ("--max-model-len", "32K"),
        ("--max-num-batched-tokens", "1024"),
        ("--max-num-seqs", "128"),
    ],
)
def test_controlled_serving_drift(tmp_path, flag, value):
    cases = _controls(tmp_path, args=[flag, value])
    with pytest.raises(AssertionError, match=flag):
        _compare(("base", "decode"), *cases, axes=CONTROL_AXES)


def test_controlled_env_drift(tmp_path):
    cases = _controls(tmp_path, env={"VLLM_PLE_CPU_OFFLOAD": "1"})
    with pytest.raises(AssertionError, match="VLLM_PLE_CPU_OFFLOAD"):
        _compare(("base", "decode"), *cases, axes=CONTROL_AXES)


def test_duplicate_despite_preset_and_equivalent_spelling(tmp_path):
    cases = _controls(tmp_path, parallel=["--disable-expert-parallel", DP, "1"])
    with pytest.raises(AssertionError, match="duplicate launch"):
        _compare(("base", "decode"), *cases)


def test_parallelism_must_fit_schedule_and_topology(tmp_path):
    with pytest.raises(AssertionError, match="ppu_count"):
        _controls(tmp_path, scheduled=2)
    with pytest.raises(recipe.ValidationError, match="topology capacity"):
        _controls(tmp_path, parallel=[TP, "2", PP, "4"], scheduled=8)


@pytest.mark.parametrize("field", ["hf_model_id", "golden_model_key"])
def test_identity_drift_does_not_split_group(tmp_path, field):
    left, _ = _controls(tmp_path)
    path = tmp_path / "recipe.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["ppu"][field] = "Example/Other" if field == "hf_model_id" else "other"
    path.write_text(yaml.safe_dump(doc))
    right = _case(tmp_path / "decode.yaml", "model_sanity", 4, tmp_path)
    assert _same_group(left[0], right[0])
    with pytest.raises(AssertionError, match=field):
        _compare(("base", "decode"), left, right, axes=CONTROL_AXES)


@pytest.mark.parametrize(
    "stage,change",
    [
        (0, {"probe": {"max_tokens": 32}}),
        (1, {"generation": {"top_p": 0.9}}),
        (1, {"seed": 43, "eval_batch_size": 64}),
        (2, {"request_count_by_concurrency": {1: 8}}),
    ],
)
def test_stage_drift_after_removing_preset(tmp_path, stage, change):
    left, _ = _controls(tmp_path)
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    policy["tiers"]["model_sanity"]["stages"][stage].update(change)
    path.write_text(yaml.safe_dump(policy))
    right = _case(path, "model_sanity", 4, tmp_path)
    with pytest.raises(AssertionError, match="evaluation drift"):
        _compare(("base", "decode"), left, right, axes=CONTROL_AXES)


def test_shared_checkpoint_alias_and_independent_targets():
    path = recipe.DEFAULT_RECIPES_ROOT / "Qwen/Qwen3.8-27B.yaml"
    base = recipe.resolve_recipe(path, base_env={})
    alias = recipe.resolve_recipe(path, variant="tp1", base_env={})
    other_board = recipe.resolve_recipe(path, hardware="zhenwu_810e", base_env={})
    assert _same_group(base, alias)
    assert not _same_group(base, other_board)
    other_weights = dict(alias, hf_model_id="Example/Other", golden_model_key="other")
    assert not _same_group(base, other_weights)
