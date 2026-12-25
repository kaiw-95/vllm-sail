# SPDX-License-Identifier: Apache-2.0
"""PPU operator CI regressions for isolation, node evidence, and fail-closed behavior using fake CPU-installed packages."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "tests/support/ppu_ci.py"
RUNNER = ROOT / "scripts/ci/ppu_pin_operator.py"


@pytest.fixture
def runner():
    assert RUNNER.is_file(), "Missing device runner"
    return load(RUNNER)


def test_runtime_preserves_strict_single_device_check(tmp_path):
    result, _ = run_case(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    torch_file = tmp_path / "site-packages/torch/__init__.py"
    torch_file.write_text(
        torch_file.read_text().replace(
            "device_count=lambda:1", "device_count=lambda:16"
        )
    )
    command = f"""
import sys
sys.path.insert(0, {str(tmp_path / "site-packages")!r})
from tests.support.ppu_ci import inspect_runtime
inspect_runtime({str(tmp_path / "isolated")!r}, {str(ROOT)!r}, [])
"""
    completed = subprocess.run(
        [sys.executable, "-c", command],
        cwd=tmp_path / "isolated",
        env={**os.environ, "VLLM_SAIL_USE_PLA": "1"},
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "ValueError:" in completed.stderr
    assert "inspect_runtime" in completed.stderr


def test_isolated_tree_and_environment(runner, tmp_path):
    isolated = tmp_path / "isolated"
    runner.copy_test_tree(ROOT, isolated)
    assert (isolated / "tests/support/ppu_ci.py").is_file()
    assert (isolated / "tests/__init__.py").is_file()
    assert (isolated / "pyproject.toml").read_bytes() == (
        ROOT / "pyproject.toml"
    ).read_bytes()
    assert not (isolated / "tests/ut").exists()
    assert not (isolated / "vllm_sail").exists()
    env = runner.clean_environment(
        {
            "PYTHONPATH": "bad",
            "PYTEST_ADDOPTS": "-k bad",
            "VLLM_VERSION": "bad",
            "VLLM_PPU_USE_PLA": "0",
            "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_SAIL": "bad",
        },
        ROOT,
        isolated,
    )
    for name in (
        "PYTHONPATH",
        "PYTEST_ADDOPTS",
        "VLLM_VERSION",
        "VLLM_PPU_USE_PLA",
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_SAIL",
    ):
        assert name not in env
    assert (
        env["VLLM_SAIL_USE_PLA"] == "1" and env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    )


@pytest.mark.parametrize(
    "damage", ["xml", "json", "empty", "wrong-board", "call-missing", "xml-skip"]
)
def test_incomplete_file_evidence_rejected(runner, tmp_path, damage):
    result, report = run_case(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    output = tmp_path / "results"
    for kind in ("logs", "nodes", "junit"):
        (output / kind).mkdir(parents=True)
    (output / "logs/sample.log").write_text(result.stdout)
    shutil.copyfile(tmp_path / "junit.xml", output / "junit/sample.xml")
    node_path = output / "nodes/sample.json"
    node_path.write_text(json.dumps(report))
    entry = json.loads((tmp_path / "config.json").read_bytes())["test_catalog"][0]
    runner.validate_file_evidence(output, entry, "ppu10")
    if damage == "xml":
        (output / "junit/sample.xml").rename(output / "junit/other.xml")
    elif damage == "json":
        node_path.rename(output / "nodes/other.json")
    elif damage == "empty":
        node_path.write_text("{}")
    elif damage == "xml-skip":
        path = output / "junit/sample.xml"
        path.write_text(
            path.read_text().replace("</testcase>", "<skipped/></testcase>")
            if "</testcase>" in path.read_text()
            else path.read_text().replace(" />", "><skipped/></testcase>", 1)
        )
    else:
        if damage == "wrong-board":
            report["board"] = "ppu15"
        else:
            report["nodes"][report["applicable"][0]].pop("call")
        node_path.write_text(json.dumps(report))
    with pytest.raises((ValueError, KeyError, OSError)):
        runner.validate_file_evidence(output, entry, "ppu10")


def test_file_failure_does_not_stop_remaining_files(runner, tmp_path):
    result, _ = run_case(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    isolated = tmp_path / "isolated"
    (isolated / "tests/e2e/test_first.py").write_text("def test_fail(): assert False\n")
    (isolated / "tests/e2e/test_second.py").write_text("def test_pass(): pass\n")
    entries = [
        {
            "id": n,
            "test": f"tests/e2e/test_{n}.py",
            "boards": ["ppu10"],
            "requires": ["torch", "vllm", "vllm_sail"],
            "board_overrides": {},
        }
        for n in ("first", "second")
    ]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"test_catalog": entries}))
    env = runner.clean_environment(os.environ, ROOT, isolated)
    # Only the fixture supplies fake installed packages.
    env["PYTHONPATH"] = str(tmp_path / "site-packages")
    ticks = iter(range(20))
    output = tmp_path / "results"
    output.mkdir()
    reports = runner.run_files(
        entries, "ppu10", config, isolated, output, env, clock=lambda: next(ticks)
    )
    assert [r["outcome"] for r in reports] == ["failure", "success"]
    assert all(r["duration_seconds"] == 1 for r in reports)
    assert (output / "nodes/second.json").is_file()


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_install(site):
    contents = {
        "torch/__init__.py": "from types import SimpleNamespace\n__version__='1'\ncuda=SimpleNamespace(is_available=lambda:True, device_count=lambda:1, get_device_capability=lambda i:(8,0))\n",
        "vllm/__init__.py": "",
        "vllm/platforms/__init__.py": "from types import SimpleNamespace\ncurrent_platform=SimpleNamespace(is_ppu=lambda:True)\n",
        "vllm_sail/__init__.py": "",
        "vllm_sail/envs.py": "import os\nVLLM_SAIL_USE_PLA=VLLM_PPU_USE_PLA=os.environ.get('VLLM_SAIL_USE_PLA')=='1'\n",
        "vllm_sail/native/__init__.py": "",
        "vllm_sail/native/extensions.py": "def import_kernels(*, strict=False):\n    assert strict\n    return ('fake-provider',)\n",
        "triton/__init__.py": "__version__='1'\n",
        "pla/__init__.py": "__version__='1'\n",
    }
    for name in ("_C", "_moe_C", "_upstream_C", "_upstream_moe_C", "_cumem_allocator"):
        contents[f"vllm_sail/{name}.py"] = ""
    for name, text in contents.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def run_case(
    tmp_path,
    text,
    *,
    overrides=None,
    board="ppu10",
    real_device=True,
    pla="1",
    shadow=False,
    extra_args=(),
):
    assert PLUGIN.is_file(), "Missing explicit pytest CI plugin"
    isolated, site = tmp_path / "isolated", tmp_path / "site-packages"
    for name in ("tests", "tests/support", "tests/e2e"):
        path = isolated / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "__init__.py").write_text("")
    shutil.copyfile(PLUGIN, isolated / "tests/support/ppu_ci.py")
    (isolated / "tests/conftest.py").write_text(f"HAS_REAL_DEVICE = {real_device!r}\n")
    file = "tests/e2e/test_sample.py"
    (isolated / file).write_text(text)
    (isolated / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath=["."]\n'
    )
    fake_install(isolated if shadow else site)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "test_catalog": [
                    {
                        "id": "sample",
                        "test": file,
                        "boards": ["ppu10", "ppu15"],
                        "board_overrides": overrides or {},
                        "requires": ["torch", "triton", "vllm", "vllm_sail"],
                    }
                ]
            }
        )
    )
    report = tmp_path / "nodes.json"
    args = [
        "-c",
        "pyproject.toml",
        "-p",
        "tests.support.ppu_ci",
        file,
        "--ppu-ci-config",
        str(config),
        "--ppu-ci-board",
        board,
        "--ppu-ci-report",
        str(report),
        "--junitxml",
        str(tmp_path / "junit.xml"),
        *extra_args,
    ]
    command = f"import sys; sys.path.insert(0, {str(site)!r}); import pytest; sys.exit(pytest.main({args!r}))"
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "VLLM_SAIL_USE_PLA": pla,
        "PPU_CI_CHECKOUT": str(ROOT),
        "PPU_CI_ISOLATED_ROOT": str(isolated),
    }
    env.pop("PYTHONPATH", None)
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=isolated,
        env=env,
        capture_output=True,
        text=True,
    )
    assert report.is_file(), result.stdout + result.stderr
    return result, json.loads(report.read_text())


@pytest.mark.parametrize(
    "text,success",
    [
        ("def test_ok(): pass\n", True),
        ("def test_bad(): assert False\n", False),
        (
            "import pytest\ndef test_mock(): pass\ndef test_numeric(): pytest.skip('missing SDK')\n",
            False,
        ),
        ("import pytest\npytest.skip('module', allow_module_level=True)\n", False),
        ("import pytest\npytest.importorskip('not_a_real_sdk_package')\n", False),
        ("import pytest\n@pytest.mark.xfail\ndef test_bad(): assert False\n", False),
        ("import pytest\n@pytest.mark.xfail\ndef test_ok(): pass\n", False),
        (
            "import pytest\n@pytest.fixture\ndef bad(): assert False\ndef test_bad(bad): pass\n",
            False,
        ),
        (
            "import pytest\n@pytest.fixture\ndef bad():\n yield\n assert False\ndef test_bad(bad): pass\n",
            False,
        ),
        ("", False),
        ("raise RuntimeError('collection')\n", False),
    ],
)
def test_pytest_node_guard(tmp_path, text, success):
    result, report = run_case(tmp_path, text)
    assert (result.returncode == 0) is success, result.stdout + result.stderr
    assert (report["status"] == "success") is success
    if success:
        assert report["applicable"] == ["tests/e2e/test_sample.py::test_ok"]
        assert report["nodes"][report["applicable"][0]]["call"]["outcome"] == "passed"
    if "missing SDK" in text:
        assert "missing SDK" in json.dumps(report)


@pytest.mark.parametrize("damage", ["missing", "source-path", "conftest-path", "pla"])
def test_node_evidence_rechecks_installation_paths(tmp_path, damage):
    result, report = run_case(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    runtime = report["runtime"]
    if damage == "missing":
        runtime["paths"].pop("vllm_sail._C")
    elif damage == "source-path":
        runtime["paths"]["vllm"] = str(ROOT / "vllm/__init__.py")
    elif damage == "conftest-path":
        runtime["paths"]["conftest"] = "/other/tests/conftest.py"
    else:
        runtime["runtime_env"]["VLLM_SAIL_USE_PLA"] = False
    entry = json.loads((tmp_path / "config.json").read_bytes())["test_catalog"][0]
    with pytest.raises(ValueError):
        load(PLUGIN).validate_node_report(report, entry, "ppu10")


def test_hardware_exclusion_is_not_pass(tmp_path):
    result, report = run_case(
        tmp_path,
        "def test_general(): pass\ndef test_fp8(): assert False\n",
        overrides={"test_fp8": ["ppu15"]},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(report["collected"]) == 2
    assert len(report["hardware_excluded"]) == 1
    assert len(report["applicable"]) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"overrides": {"test_typo": ["ppu15"]}},
        {"real_device": False},
        {"pla": "0"},
        {"shadow": True},
        {"extra_args": ("-k", "general")},
    ],
)
def test_runtime_or_collection_violation(tmp_path, options):
    result, report = run_case(
        tmp_path, "def test_general(): pass\ndef test_other(): pass\n", **options
    )
    assert result.returncode != 0
    assert report["status"] == "failure"
    assert report["errors"]


def test_test_local_pla_monkeypatch_does_not_invalidate_startup(tmp_path):
    result, report = run_case(
        tmp_path,
        "def test_toggle(monkeypatch):\n import vllm_sail.envs as envs\n monkeypatch.setattr(envs, 'VLLM_SAIL_USE_PLA', False)\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["status"] == "success"
