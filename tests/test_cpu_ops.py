"""BLLM's CPU kernels (libbllm_cpu_ops.so): switched on without being asked, and harmless.

The kernels are libdnn's: models on bpurt (the default runtime) have kernels of their own. So
these cases load on libdnn (BLLM_RUNTIME=dnn), and one more compares bpurt with them. libdnn
picks its kernels up once per process, at the first model load, so every case here is a
process of its own. What has to hold:

  * loading a model turns the kernels on, and leaves HB_NN_CUSTOM_LIB_PATH as it was;
  * every way of not having them — switched off, not installed, another library loaded a
    model first — ends with the runtime's own kernels, a reason in runtime_info(), and a
    model that works;
  * they compute the same thing: same next token, log-probabilities within rounding;
  * bpurt computes exactly what libdnn with them does.

Board only. Point it at a Qwen3.5 package with a prefill graph:

    BLLM_TEST_HYBRID_VLM_DIR=/path/to/qwen3.5-0.8b python3 -m pytest tests/test_cpu_ops.py -q -s
"""

import json
import os
import subprocess
import sys

import pytest

bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")

MODEL = os.environ.get("BLLM_TEST_HYBRID_VLM_DIR") or os.environ.get("BLLM_TEST_NATIVE_DIR")

pytestmark = [
    pytest.mark.skipif(not bllm._HAVE_NATIVE, reason="native runtime not built"),
    pytest.mark.skipif(not MODEL, reason="no model dir"),
]

RUN = r"""
import ctypes, json, sys, time
import bllm
getenv = ctypes.CDLL(None).getenv
getenv.restype = ctypes.c_char_p
var = lambda: (getenv(b"HB_NN_CUSTOM_LIB_PATH") or b"").decode()
before = bllm.runtime_info()["cpu_ops"]
s = bllm.load(sys.argv[1], vision=False)
s.set_sampling(temp=0.0, logprobs=10)
text = "The board has six cores and a neural accelerator. " * 24 + "\nWhat does the board have?"
ttft = []
for _ in range(3):
    s.reset()
    t = time.perf_counter()
    for i, _chunk in enumerate(s.stream_chat(text, max_new=4)):
        if i == 0:
            ttft.append((time.perf_counter() - t) * 1e3)
lp = s.last_logprobs()[0]
print("RESULT" + json.dumps(dict(before=before, after=bllm.runtime_info()["cpu_ops"], env=var(),
                                 first=lp["id"], top=lp["top"], ttft=min(ttft))))
"""


def run(**env):
    e = {k: v for k, v in os.environ.items()
         if k not in ("HB_NN_CUSTOM_LIB_PATH", "BLLM_CPU_OPS", "BLLM_CPU_OPS_LIB")}
    e["BLLM_RUNTIME"] = "dnn"
    e.update(env)
    p = subprocess.run([sys.executable, "-c", RUN, MODEL], env=e, capture_output=True, text=True)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
    assert p.returncode == 0 and line, p.stdout[-2000:] + p.stderr[-2000:]
    return json.loads(line[len("RESULT"):])


@pytest.fixture(scope="module")
def ours():
    r = run()
    if r["after"].startswith("off: libbllm_cpu_ops.so not installed"):
        pytest.skip("built without libbllm_cpu_ops.so")
    if r["after"].startswith("off: not tested"):
        pytest.skip("this board's runtime is not one the kernels are enabled for")
    return r


@pytest.fixture(scope="module")
def stock():
    return run(BLLM_CPU_OPS="0")


@pytest.fixture(scope="module")
def bpurt():
    return run(BLLM_RUNTIME="bpurt")


def test_on_by_default_and_the_variable_is_put_back(ours):
    assert ours["before"] == "off: no model loaded on libdnn yet"
    assert ours["after"] == "on"
    assert ours["env"] == ""


def test_switched_off(stock):
    assert stock["after"] == "off: BLLM_CPU_OPS=0"


def test_not_installed():
    r = run(BLLM_CPU_OPS_LIB="/nonexistent/libbllm_cpu_ops.so")
    assert r["after"] == "off: libbllm_cpu_ops.so not installed"


def test_a_plugin_the_user_set_is_kept(ours):
    r = run(HB_NN_CUSTOM_LIB_PATH="/nonexistent/theirs.so")
    assert r["after"] == "on"
    assert r["env"] == "/nonexistent/theirs.so"


def test_same_result(ours, stock):
    assert ours["first"] == stock["first"]
    a, b = dict(map(tuple, ours["top"])), dict(map(tuple, stock["top"]))
    common = [k for k in a if k in b]
    assert len(common) >= 8
    worst = max(abs(a[k] - b[k]) for k in common)
    print(f"\n  TTFT {stock['ttft']:.0f} -> {ours['ttft']:.0f} ms; "
          f"first token's log-probabilities within {worst:.3f}")
    assert worst < 1.0


def test_bpurt_computes_what_the_kernels_do(ours, bpurt):
    """bpurt runs the CPU nodes on its own kernels, bit-identical to libdnn with ours: the
    same token and exactly the same log-probabilities. libdnn never loads the library."""
    assert bpurt["after"] == "off: no model loaded on libdnn yet"
    assert bpurt["first"] == ours["first"]
    assert bpurt["top"] == ours["top"]
    print(f"\n  TTFT libdnn + kernels {ours['ttft']:.0f} ms, bpurt {bpurt['ttft']:.0f} ms")


def test_kernel_against_the_runtimes_own():
    """Every layout the kernel does not handle must reach the runtime's own MatMul; 0.11.0 could
    not find that kernel and failed such a call (no shipped model hit it)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = os.path.join(root, "build", "cpu_ops_vs_stock")
    lib = os.path.join(root, "build", "lib", "libbllm_cpu_ops.so")
    if not (os.path.exists(exe) and os.path.exists(lib)):
        pytest.skip("cpu_ops_vs_stock is built in the build tree only")
    p = subprocess.run([exe, lib], capture_output=True, text=True)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr


def test_faster(ours, stock):
    if not json.load(open(os.path.join(MODEL, "model.json"))).get("arch") == "hybrid":
        pytest.skip("only the hybrid prefill graphs leave matrix products on the CPU")
    assert ours["ttft"] < 0.85 * stock["ttft"]
