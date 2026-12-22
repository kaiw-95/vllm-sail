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
from tests.e2e.models import _accuracy_gate as gate

TP = "--tensor-parallel-size"
DP = "--data-parallel-size"
PP = "--pipeline-parallel-size"
EP = "--enable-expert-parallel"

# Guard against a policy disappearing from selection or switching groups.
# New pairs are discovered automatically, with no deployment allowlist.
NIGHTLY_PAIRS = {
    ("deepseek-v4-flash", "deepseek-v4-flash-dp-ep"),
    ("qwen3.8-flash-next", "qwen3.8-flash-next-dp8-ep"),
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


def _gsm8k(policy, root):
    """Match the inputs passed to EvalScope in run_model_sanity."""
    stages = policy["tiers"]["model_sanity"]["stages"]
    stage = next(s for s in stages if s["kind"] == "evalscope")
    dataset, version = stage["dataset"].split("@", 1)
    path = root / "tests/ppu/policy/datasets" / f"{dataset}.yaml"
    spec = yaml.safe_load(path.read_text())
    assert spec["id"] == dataset == gate.BENCHMARK_GSM8K
    assert str(spec["version"]) == version
    assert spec["scoring"] == "evalscope-default"
    assert type(stage["seed"]) is int
    assert type(stage["eval_batch_size"]) is int and stage["eval_batch_size"] > 0
    return {
        "dataset": stage["dataset"],
        "dataset_asset": spec["dataset_asset"],
        "subset_list": spec["subset_list"],
        "few_shot_num": spec["few_shot_num"],
        "few_shot_random": spec["few_shot_random"],
        "filters": spec["filters"],
        "num_expected": spec["num_expected"],
        "limit": stage.get("limit"),
        "seed": stage["seed"],
        "eval_batch_size": stage["eval_batch_size"],
        "generation": stage["generation"],
        "accuracy_gate": policy["accuracy_gate"],
    }


def _check_golden(resolved, evaluation):
    """Bind even shared dataset changes to the board's accuracy reference."""
    chip = {"zhenwu_m890": "890p", "zhenwu_810e": "810e"}[resolved["hardware"]]
    key = resolved["golden_model_key"]
    path = (
        recipe.REPO_ROOT / "tests/e2e/models/_golden" / gate.golden_filename(key, chip)
    )
    golden = gate.read_golden(path)
    assert golden["model"] == key
    assert gate.check_golden_identity(
        golden, chip=chip, checkpoint_tail=resolved["hf_model_id"]
    ) == (True, None)
    ok, reason = gate.check_generation_config(golden, evaluation["generation"])
    assert ok, reason
    for field in ("subset_list", "few_shot_num", "few_shot_random", "num_expected"):
        assert evaluation[field] == golden["dataset"][field], field
    accuracy = evaluation["accuracy_gate"]
    assert accuracy["method"] == "golden_band"
    assert accuracy["golden_band_abs"] == golden["tolerance"]["abs"]
    assert golden["tolerance"]["mode"] == "band"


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
        assert not resolved["dummy_weights"]
        evaluation = _gsm8k(policy, root)
    return resolved, _serving(resolved, scheduled), evaluation


def _same_group(a, b):
    if any(a[k] != b[k] for k in ("model_id", "hardware", "precision")):
        return False
    # A changed checkpoint cannot split a variant or golden group. Include
    # aliases that share weights even if their variant names differ.
    return any(
        a[key] == b[key] for key in ("variant", "golden_model_key", "hf_model_id")
    )


def _compare(pair, left, right):
    a, before, evaluation = left
    b, after, other_evaluation = right
    for key in ("hf_model_id", "resolved_model", "golden_model_key"):
        assert a[key] == b[key], f"{pair} mismatched {key}"
    assert before.get("--revision") == after.get("--revision"), f"{pair} revision"
    assert evaluation == other_evaluation, f"{pair} GSM8K drift"
    # Any distinct launch is valid. Report serving differences for review.
    delta = {
        key: (before.get(key), after.get(key))
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key)
    }
    report = f"{a['tier']} {pair[0]} -> {pair[1]}\n{pformat(delta)}"
    assert delta.keys() - {"devices_per_node"}, f"duplicate launch: {report}"
    print(report)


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
        _compare(pair, left, right)
    if tier == "model_sanity":
        assert NIGHTLY_PAIRS <= seen, "expected evaluation pair missing or split"
        for resolved, _, evaluation in cases.values():
            _check_golden(resolved, evaluation)


def _example(tmp_path, *, args=(), scheduled=4, checkpoint="Example/Model"):
    """Resolve two independent launches, sharing a real GSM8K policy by default."""
    policy_root = recipe.DEFAULT_POLICY_ROOT
    base = policy_root / "models/deepseek-v4-flash.yaml"
    policy = yaml.safe_load(base.read_text())
    datasets = tmp_path / "tests/ppu/policy/datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    dataset = (policy_root / "datasets/gsm8k.yaml").read_text()
    (datasets / "gsm8k.yaml").write_text(dataset)
    doc = {
        "schema_version": recipe.SERVING_SCHEMA,
        "ppu": {
            "framework": "vllm",
            "visibility": "public",
            "assets": {"model": "example", "tokenizer": "example"},
            "hf_model_id": checkpoint,
            "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 8},
        },
        "model": {"model_id": policy["model_id"], "base_args": [TP, "4"]},
        "variants": {"default": {"precision": "bf16"}},
        "presets": {"decode": {"args": list(args)}},
    }
    policy["recipe"] = "recipe.yaml"
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(doc))
    cases = []
    for preset in (None, "decode"):
        if preset:
            for stage in policy["tiers"]["model_sanity"]["stages"]:
                stage["preset"] = preset
        path = tmp_path / f"{preset or 'base'}.yaml"
        path.write_text(yaml.safe_dump(policy))
        cases.append(_case(path, "model_sanity", scheduled if preset else 4, tmp_path))
    return cases


@pytest.mark.parametrize(
    "args,scheduled",
    [
        ([TP, "8"], 8),
        (["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'], 4),
        (["--kv-cache-dtype", "fp8"], 4),
        (["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'], 4),
    ],
    ids=["device-count", "mtp", "kv-cache", "graph"],
)
def test_deployment_can_vary(tmp_path, args, scheduled):
    cases = _example(tmp_path, args=args, scheduled=scheduled)
    _compare(("base", "decode"), *cases)


def test_duplicate_despite_preset_and_equivalent_spelling(tmp_path):
    cases = _example(tmp_path, args=["--disable-expert-parallel", DP, "1", f"{TP}=4"])
    with pytest.raises(AssertionError, match="duplicate launch"):
        _compare(("base", "decode"), *cases)


def test_parallelism_must_fit_schedule_and_topology(tmp_path):
    with pytest.raises(AssertionError, match="ppu_count"):
        _example(tmp_path, scheduled=2)
    with pytest.raises(recipe.ValidationError, match="topology capacity"):
        _example(tmp_path, args=[TP, "4", PP, "4"], scheduled=16)


def test_checkpoint_drift_does_not_split_group(tmp_path):
    left, _ = _example(tmp_path)
    _, right = _example(
        tmp_path, args=[TP, "8"], scheduled=8, checkpoint="Example/Other"
    )
    assert _same_group(left[0], right[0])
    with pytest.raises(AssertionError, match="hf_model_id"):
        _compare(("base", "decode"), left, right)


def test_probe_bench_and_server_seed_are_independent(tmp_path):
    left, _ = _example(tmp_path, args=["--seed", "7"])
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    for stage in policy["tiers"]["model_sanity"]["stages"]:
        if stage["kind"] == "sanity":
            stage["probe"]["seed"] = 7
        elif stage["kind"] == "bench":
            stage["input"]["output_length"] += 1
    path.write_text(yaml.safe_dump(policy))
    _compare(("base", "decode"), left, _case(path, "model_sanity", 4, tmp_path))


def test_shared_few_shot_change_still_conflicts_with_golden():
    path = recipe.DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
    policy = yaml.safe_load(path.read_text())
    resolved = recipe.resolve_recipe(
        recipe.REPO_ROOT / policy["recipe"],
        policy_path=path,
        tier="model_sanity",
        base_env={},
    )
    evaluation = _gsm8k(policy, recipe.REPO_ROOT)
    evaluation["few_shot_num"] += 1
    with pytest.raises(AssertionError, match="few_shot_num"):
        _check_golden(resolved, evaluation)


def test_revision_is_part_of_main_weights(tmp_path):
    cases = _example(tmp_path, args=["--revision", "other"])
    with pytest.raises(AssertionError, match="revision"):
        _compare(("base", "decode"), *cases)


@pytest.mark.parametrize(
    "section,change",
    [
        ("dataset", {"version": "next"}),
        ("dataset", {"few_shot_num": 2}),
        ("dataset", {"few_shot_random": True}),
        ("dataset", {"filters": {}}),
        ("evalscope", {"seed": 43}),
        ("evalscope", {"eval_batch_size": 64}),
        ("evalscope", {"limit": 100}),
        ("generation", {"top_p": 0.9}),
        ("accuracy_gate", {"golden_band_abs": 0.05}),
    ],
)
def test_gsm8k_drift(tmp_path, section, change):
    left, _ = _example(tmp_path, args=[TP, "8"], scheduled=8)
    path = tmp_path / "decode.yaml"
    policy = yaml.safe_load(path.read_text())
    stages = policy["tiers"]["model_sanity"]["stages"]
    stage = next(s for s in stages if s["kind"] == "evalscope")
    if section == "dataset":
        spec_path = tmp_path / "tests/ppu/policy/datasets/gsm8k.yaml"
        spec = yaml.safe_load(spec_path.read_text())
        spec.update(change)
        spec_path.write_text(yaml.safe_dump(spec))
        stage["dataset"] = f"gsm8k@{spec['version']}"
    elif section == "accuracy_gate":
        policy["accuracy_gate"].update(change)
    elif section == "generation":
        stage["generation"].update(change)
    else:
        stage.update(change)
    path.write_text(yaml.safe_dump(policy))
    right = _case(path, "model_sanity", 8, tmp_path)
    with pytest.raises(AssertionError, match="GSM8K drift"):
        _compare(("base", "decode"), left, right)


def test_shared_checkpoint_alias_and_independent_targets():
    path = recipe.DEFAULT_RECIPES_ROOT / "Qwen/Qwen3.8-27B.yaml"
    base = recipe.resolve_recipe(path, base_env={})
    alias = recipe.resolve_recipe(path, variant="tp1", base_env={})
    other_board = recipe.resolve_recipe(path, hardware="zhenwu_810e", base_env={})
    assert _same_group(base, alias)
    assert not _same_group(base, other_board)
    other_weights = dict(alias, hf_model_id="Example/Other", golden_model_key="other")
    assert not _same_group(base, other_weights)
