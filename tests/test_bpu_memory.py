"""`bllm.bpu_memory()`, `bllm-bpu-mem` and `bputop`: BPU memory and load, read rather than
allocated.

The verdict and the model's graph list are pure Python and run anywhere (the module is loaded
by path, so it does not need the extension). Reading /proc and the device tree is C++; it is
tested against a fake /proc and device tree built here, then on the board itself.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_MOD = _ROOT / "python" / "bllm" / "bpu_mem.py"
_spec = importlib.util.spec_from_file_location("bpu_mem", _MOD)
bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bm)

GiB, MiB = 1 << 30, 1 << 20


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

def _mem(free, *, spans=True, largest=5 * GiB, complete=True):
    return {"free": free, "spans_regions": spans, "largest_region": largest,
            "complete": complete, "capacity": 15 * GiB, "used": 15 * GiB - free}


def test_assess_more_than_is_free_does_not_fit():
    r = bm.assess([("a.hbm", GiB), ("b.hbm", GiB)], _mem(int(1.5 * GiB)))
    assert r["verdict"] == "no" and r["too_big"] == []


def test_assess_a_graph_larger_than_any_region_cannot_load_where_regions_do_not_span():
    # An S600 with its ION regions at their cpu_first sizes: 2 GiB regions, a 4 GiB graph.
    g = [("model.hbm", 4 * GiB)]
    r = bm.assess(g, _mem(6 * GiB, spans=False, largest=2 * GiB))
    assert r["verdict"] == "no" and r["too_big"] == ["model.hbm"]
    # where one allocation can span regions (S100P) the same graph only needs the free total
    assert bm.assess(g, _mem(6 * GiB, spans=True, largest=2 * GiB))["verdict"] == "fits"


def test_assess_tight_and_fits():
    g = [("a.hbm", GiB), ("b.hbm", GiB)]
    assert bm.assess(g, _mem(2 * GiB + 100 * MiB))["verdict"] == "tight"
    assert bm.assess(g, _mem(4 * GiB))["verdict"] == "fits"


def test_assess_says_when_other_users_were_not_counted():
    r = bm.assess([("a.hbm", GiB)], _mem(4 * GiB, complete=False))
    assert r["verdict"] == "fits"
    assert any("sudo" in x for x in r["reasons"])


# ── a fake /proc and device tree ─────────────────────────────────────────────

def _region(root: Path, name: str, addr: int, size: int) -> None:
    d = root / name
    d.mkdir()
    (d / "reg").write_bytes(struct.pack(">4I", addr >> 32, addr & 0xFFFFFFFF,
                                        size >> 32, size & 0xFFFFFFFF))


def _device_tree(root: Path, *, s600: bool) -> Path:
    rm = root / "reserved-memory"
    rm.mkdir(parents=True)
    (rm / "#address-cells").write_bytes(struct.pack(">I", 2))
    (rm / "#size-cells").write_bytes(struct.pack(">I", 2))
    _region(rm, "ion_reserved@40c0000000", 0x40C0000000, 2 * GiB)
    _region(rm, "ion_carveout@4140000000", 0x4140000000, 10 * GiB + 240 * MiB)  # > 32 bits
    _region(rm, "bpu_region@4300000000", 0x4300000000, 1 * GiB)                # not ION
    if s600:
        _region(rm, "ion_uncache@4200000000", 0x4200000000, 2 * GiB)
        _region(rm, "ion_sram@4000000", 0x4000000, 24 * MiB)                  # on-chip
    (root / "model").write_bytes(b"Test Board\0")
    return root


def _fdinfo(ino: int, size: int, exporter: str) -> str:
    return (f"pos:\t0\nflags:\t02000002\nmnt_id:\t10\nino:\t{ino}\nsize:\t{size}\n"
            f"count:\t2\nexp_name:\t{exporter}\n")


def _process(proc: Path, pid: int, comm: str, fds: dict, maps: "list[int]" = ()) -> Path:
    """fds: {fd: ("dmabuf", ino, size, exporter) | ("dev", path)}"""
    d = proc / str(pid)
    (d / "fd").mkdir(parents=True)
    (d / "fdinfo").mkdir()
    (d / "comm").write_text(comm + "\n")
    for fd, what in fds.items():
        if what[0] == "dmabuf":
            os.symlink("/dmabuf:", d / "fd" / str(fd))
            (d / "fdinfo" / str(fd)).write_text(_fdinfo(*what[1:]))
        else:
            os.symlink(what[1], d / "fd" / str(fd))
            (d / "fdinfo" / str(fd)).write_text("pos:\t0\nflags:\t02\nmnt_id:\t22\nino:\t3\n")
    (d / "maps").write_text("".join(
        f"ffff8ce60000-ffff8ee60000 rw-s 00000000 00:09 {ino}                      /dmabuf:\n"
        for ino in maps) + "aaaab0000000-aaaab0001000 r-xp 00000000 103:02 1234 /usr/bin/x\n")
    return d


def _native():
    bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")
    if not bllm._HAVE_NATIVE:
        pytest.skip("native extension not built")
    from bllm import _bllm_native
    return _bllm_native


def test_reads_regions_and_counts_each_buffer_once(tmp_path):
    native = _native()
    dt = _device_tree(tmp_path / "dt", s600=False)
    proc = tmp_path / "proc"
    # 100 runs on the BPU: a 64 MiB buffer it shares with 200, one of its own, a non-ION
    # dma-buf, and a buffer it only has mapped (its fd closed) that 200 holds open
    _process(proc, 100, "bllm-serve", {
        3: ("dmabuf", 17888, 64 * MiB, "ion"), 4: ("dev", "/dev/bpu_core0"),
        5: ("dmabuf", 17890, 16 * MiB, "ion"), 6: ("dmabuf", 17891, 8 * MiB, "system")},
        maps=[17888, 17892, 99999])
    _process(proc, 200, "camera", {
        7: ("dmabuf", 17888, 64 * MiB, "ion"), 8: ("dmabuf", 17892, 32 * MiB, "ion")})
    _process(proc, 300, "idle", {9: ("dev", "/dev/null")})
    (proc / "self").mkdir()                                    # not a pid: skipped

    m = native.bpu_memory(str(proc), str(dt))
    assert m["regions"] == {"ion_carveout": 10 * GiB + 240 * MiB, "ion_reserved": 2 * GiB}
    assert m["capacity"] == 12 * GiB + 240 * MiB
    assert m["largest_region"] == 10 * GiB + 240 * MiB and m["spans_regions"]
    assert m["used"] == (64 + 16 + 32) * MiB                   # 17888 once; "system" not ION
    assert m["free"] == m["capacity"] - m["used"]
    assert m["complete"]
    users = {u["pid"]: u for u in m["users"]}
    assert set(users) == {100, 200}                             # 300 holds nothing
    assert users[100]["bytes"] == (64 + 16 + 32) * MiB and users[100]["buffers"] == 3
    assert users[100]["uses_bpu"] and users[100]["name"] == "bllm-serve"
    assert users[200]["bytes"] == (64 + 32) * MiB and not users[200]["uses_bpu"]
    assert [u["pid"] for u in m["users"]] == [100, 200]         # largest first

    assert native.bpu_memory_of(100, str(proc)) == (64 + 16) * MiB  # what it has open
    assert native.bpu_memory_of(999, str(proc)) == 0


def test_an_s600_layout_does_not_span_regions_and_leaves_sram_out(tmp_path):
    native = _native()
    dt = _device_tree(tmp_path / "dt", s600=True)
    (tmp_path / "proc").mkdir()
    m = native.bpu_memory(str(tmp_path / "proc"), str(dt))
    assert "ion_sram" in m["regions"] and "ion_uncache" in m["regions"]
    assert m["capacity"] == 2 * GiB + (10 * GiB + 240 * MiB) + 2 * GiB   # SRAM excluded
    assert m["largest_region"] == 10 * GiB + 240 * MiB                   # uncache excluded
    assert not m["spans_regions"]
    assert m["used"] == 0 and m["users"] == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any process's fds")
def test_a_process_that_cannot_be_inspected_makes_it_incomplete(tmp_path):
    native = _native()
    dt = _device_tree(tmp_path / "dt", s600=False)
    proc = tmp_path / "proc"
    d = _process(proc, 400, "other", {3: ("dmabuf", 1, MiB, "ion")})
    (d / "fd").chmod(0)
    try:
        m = native.bpu_memory(str(proc), str(dt))
    finally:
        (d / "fd").chmod(0o755)
    assert not m["complete"] and m["used"] == 0


def test_no_device_tree_no_regions(tmp_path):
    native = _native()
    (tmp_path / "proc").mkdir()
    m = native.bpu_memory(str(tmp_path / "proc"), str(tmp_path / "missing"))
    assert m["regions"] == {} and m["capacity"] == 0 and not m["spans_regions"]


# ── on the board ─────────────────────────────────────────────────────────────

def _bllm():
    bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")
    if not bllm._HAVE_NATIVE:
        pytest.skip("native extension not built")
    if not Path("/proc/device-tree/reserved-memory").is_dir():
        pytest.skip("not on a board")
    return bllm


def test_board_memory_is_consistent():
    m = _bllm().bpu_memory()
    print(json.dumps(m, indent=1))
    assert m["regions"], "no ion_* nodes under /proc/device-tree/reserved-memory"
    assert m["capacity"] >= 256 * MiB                     # every S-series ION layout has more
    assert m["used"] + m["free"] == max(m["capacity"], m["used"])
    assert m["used"] <= sum(u["bytes"] for u in m["users"])


def test_total_is_ignored_with_a_warning():
    bllm = _bllm()
    with pytest.warns(DeprecationWarning):
        m = bllm.bpu_memory(total=False)
    assert "free" in m


def _script():
    """The entry script, not `python -m bllm.bpu_mem`: importing bllm loads the runtime, which
    prints its log levels to stdout, and only the script keeps them out of the JSON. Python
    puts a script's own directory first on sys.path, so the one in this tree imports the bllm
    next to it — right when that is the bllm under test, but a source tree without a built
    extension when testing an installed package. Run the one that matches."""
    bllm = _bllm()
    tree = _ROOT / "python"
    if tree in Path(bllm.__file__).resolve().parents:
        return tree / "bllm-bpu-mem"
    installed = Path(sys.prefix) / "bin" / "bllm-bpu-mem"
    if not installed.is_file():
        pytest.skip(f"bllm is installed ({bllm.__file__}) but {installed} is not")
    return installed


def test_cli_json():
    model = os.environ.get("BLLM_TEST_NATIVE_DIR")
    cmd = [sys.executable, str(_script()), "--json"] + ([model] if model else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert p.returncode in (0, 1), p.stderr
    out = json.loads(p.stdout)
    print(json.dumps(out, indent=1))
    assert out["memory"]["capacity"] > 0 and out["memory"]["regions"]
    if model:
        assert out["model"]["verdict"] in ("fits", "tight", "no")
        assert p.returncode == (1 if out["model"]["verdict"] == "no" else 0)


def test_cli_still_accepts_quick():
    p = subprocess.run([sys.executable, str(_script()), "--json", "--quick"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    json.loads(p.stdout)


def test_cli_load_measures_more_than_the_graphs():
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


# ── bputop ───────────────────────────────────────────────────────────────────
# bpurt's: BLLM reads BPU memory and load through bpurt, whose package installs it.

def _bputop():
    p = Path(sys.prefix) / "bin" / "bputop"
    if p.is_file():
        return p
    found = shutil.which("bputop")
    if not found:
        pytest.skip("bputop not built")
    return Path(found)


def test_bputop_json():
    if not Path("/sys/devices/system/bpu").is_dir():
        pytest.skip("not on a board")
    p = subprocess.run([str(_bputop()), "--json"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    print(json.dumps(out, indent=1))
    assert out["cores"] and all(0 <= c["load"] <= 100 for c in out["cores"])
    assert 0 <= out["load"] <= 100
    assert out["memory"]["capacity"] > 0
    assert all(c["max_freq"] >= c["freq"] > 0 for c in out["cores"])


def test_bputop_once_without_a_terminal():
    if not Path("/sys/devices/system/bpu").is_dir():
        pytest.skip("not on a board")
    p = subprocess.run([str(_bputop())], capture_output=True, text=True, timeout=30,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr
    assert "BPU0" in p.stdout and "memory" in p.stdout
