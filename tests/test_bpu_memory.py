"""`bllm.bpu_memory()` and `bllm-bpu-mem`: free BPU memory, and whether a model fits.

The pure-Python half (device-tree parsing, which .hbm files a model loads, the verdict) runs
anywhere; the module is loaded by path so it does not need the extension. The probe itself
runs on the board.

What matters on the board is that the probe gives everything back: a second probe finds
the same. (Its numbers are sizes it has just allocated, so they are real by construction.)
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_MOD = Path(__file__).resolve().parents[1] / "python" / "bllm" / "bpu_mem.py"
_spec = importlib.util.spec_from_file_location("bpu_mem", _MOD)
bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bm)

GiB, MiB = 1 << 30, 1 << 20


# ── device tree ──────────────────────────────────────────────────────────────

def _node(root: Path, name: str, addr: int, size: int) -> None:
    d = root / name
    d.mkdir()
    (d / "reg").write_bytes(struct.pack(">4I", addr >> 32, addr & 0xFFFFFFFF,
                                        size >> 32, size & 0xFFFFFFFF))


def test_ion_regions_reads_sizes_of_ion_nodes_only(tmp_path):
    (tmp_path / "#address-cells").write_bytes(struct.pack(">I", 2))
    (tmp_path / "#size-cells").write_bytes(struct.pack(">I", 2))
    _node(tmp_path, "ion_reserved@40c0000000", 0x40C0000000, 2 * GiB)
    _node(tmp_path, "ion_carveout@4140000000", 0x4140000000, 10 * GiB + 240 * MiB)  # > 32 bits
    _node(tmp_path, "bpu_region@4300000000", 0x4300000000, 1 * GiB)
    assert bm.ion_regions(tmp_path) == {"ion_carveout": 10 * GiB + 240 * MiB,
                                        "ion_reserved": 2 * GiB}


def test_ion_regions_is_empty_off_the_board(tmp_path):
    assert bm.ion_regions(tmp_path / "missing") == {}


# ── which graphs a model loads ───────────────────────────────────────────────

def _blob(p: Path, n: int) -> None:
    p.write_bytes(b"\0" * n)


def test_model_graphs_follows_the_manifest(tmp_path):
    _blob(tmp_path / "model.hbm", 300)
    _blob(tmp_path / "model_prefill.hbm", 200)
    _blob(tmp_path / "visual.hbm", 100)
    _blob(tmp_path / "stale.hbm", 999)           # not named by the manifest: not loaded
    (tmp_path / "embed_tokens.bin").write_bytes(b"\0" * 50)
    (tmp_path / "model.json").write_text(json.dumps({
        "hbm": "model.hbm", "hbm_prefill": "model_prefill.hbm", "visual": "visual.hbm",
        "embed": "embed_tokens.bin", "extra": {"same": "./model.hbm"}}))
    assert bm.model_graphs(tmp_path) == [("model.hbm", 300), ("model_prefill.hbm", 200),
                                         ("visual.hbm", 100)]


def test_model_graphs_reports_a_missing_graph(tmp_path):
    (tmp_path / "model.json").write_text(json.dumps({"hbm": "gone.hbm"}))
    with pytest.raises(FileNotFoundError, match="gone.hbm"):
        bm.model_graphs(tmp_path)


def test_model_graphs_without_manifest_takes_every_hbm(tmp_path):
    _blob(tmp_path / "Qwen3_language.hbm", 30)
    _blob(tmp_path / "Qwen3_vision.hbm", 20)
    assert bm.model_graphs(tmp_path) == [("Qwen3_language.hbm", 30), ("Qwen3_vision.hbm", 20)]
    assert bm.model_graphs(tmp_path / "Qwen3_vision.hbm") == [("Qwen3_vision.hbm", 20)]


# ── verdict ──────────────────────────────────────────────────────────────────

def _mem(largest, total):
    return {"largest_cached": largest, "total_cached": total,
            "largest_uncached": 0, "total_uncached": 0, "granularity": 16 * MiB}


def test_assess_one_graph_bigger_than_the_largest_block_does_not_fit():
    # An S600 with its ION regions at their cpu_first sizes: 4.6 GiB free, no block over 1.98 GiB.
    r = bm.assess([("model.hbm", 4 * GiB)], _mem(int(1.98 * GiB), int(4.6 * GiB)))
    assert r["verdict"] == "no" and r["too_big"] == ["model.hbm"]


def test_assess_graphs_that_each_fit_but_not_together():
    r = bm.assess([("a.hbm", GiB), ("b.hbm", GiB)], _mem(2 * GiB, int(1.5 * GiB)))
    assert r["verdict"] == "no" and r["too_big"] == []


def test_assess_tight_and_fits():
    g = [("a.hbm", GiB), ("b.hbm", GiB)]
    assert bm.assess(g, _mem(2 * GiB, 2 * GiB + 100 * MiB))["verdict"] == "tight"
    assert bm.assess(g, _mem(2 * GiB, 4 * GiB))["verdict"] == "fits"


def test_assess_quick_probe_checks_only_the_largest_block():
    assert bm.assess([("a.hbm", GiB), ("b.hbm", GiB)], _mem(2 * GiB, 0))["verdict"] == "fits"
    assert bm.assess([("a.hbm", 3 * GiB)], _mem(2 * GiB, 0))["verdict"] == "no"


# ── on the board ─────────────────────────────────────────────────────────────

def _bllm():
    bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")
    if not bllm._HAVE_NATIVE:
        pytest.skip("native runtime not built")
    return bllm


def test_quick_probe_measures_only_the_largest_blocks():
    m = _bllm().bpu_memory(total=False)
    print(m)
    assert m["granularity"] == 16 * MiB
    assert m["largest_cached"] >= 256 * MiB          # every S-series ION layout has more
    assert m["total_cached"] == m["total_uncached"] == 0


def test_probe_gives_everything_back():
    bllm = _bllm()
    a = bllm.bpu_memory()
    b = bllm.bpu_memory()
    print(a, b, sep="\n")
    assert a["total_cached"] >= a["largest_cached"] > 0
    for k in ("largest_cached", "total_cached", "total_uncached"):
        # Another process allocating in between moves these; a leak moves them every time.
        assert abs(a[k] - b[k]) <= 2 * a["granularity"], k


def _script():
    """The entry script, not `python -m bllm.bpu_mem`: importing bllm loads the runtime, which
    prints its log levels to stdout, and only the script keeps them out of the JSON. Python
    puts a script's own directory first on sys.path, so the one in this tree imports the bllm
    next to it — right when that is the bllm under test, but a source tree without a built
    extension when testing an installed package. Run the one that matches."""
    bllm = _bllm()
    tree = Path(__file__).resolve().parents[1] / "python"
    if tree in Path(bllm.__file__).resolve().parents:
        return tree / "bllm-bpu-mem"
    installed = Path(sys.prefix) / "bin" / "bllm-bpu-mem"
    if not installed.is_file():
        pytest.skip(f"bllm is installed ({bllm.__file__}) but {installed} is not")
    return installed


def test_cli_json(tmp_path):
    model = os.environ.get("BLLM_TEST_NATIVE_DIR")
    cmd = [sys.executable, str(_script()), "--json", "--quick"] + ([model] if model else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert p.returncode in (0, 1), p.stderr
    out = json.loads(p.stdout)
    print(json.dumps(out, indent=1))
    assert out["free"]["largest_cached"] > 0
    assert out["ion_regions"], "no ion_* nodes under /proc/device-tree/reserved-memory"
    if model:
        assert out["model"]["verdict"] in ("fits", "tight", "no")
        assert p.returncode == (1 if out["model"]["verdict"] == "no" else 0)


def test_cli_load_measures_more_than_the_graphs(tmp_path):
    """--load runs the model: what it takes includes the graphs' intermediate memory and
    BLLM's caches, so never less than the .hbm sizes the static check adds up."""
    model = os.environ.get("BLLM_TEST_NATIVE_DIR")
    if not model:
        pytest.skip("set BLLM_TEST_NATIVE_DIR")
    p = subprocess.run([sys.executable, str(_script()), "--json", "--load", model],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    m = json.loads(p.stdout)["model"]
    print(json.dumps(m, indent=1))
    assert m["verdict"] == "fits" and m["load"]["ok"]
    assert m["load"]["taken"] >= m["need"]
