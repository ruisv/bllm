"""Which BPU runtime runs a model: bpurt by default, libdnn with BLLM_RUNTIME=dnn or for a file
bpurt refuses — and the two give the same result.

Every case is a process of its own (the choice is made at load, and BLLM_RUNTIME is read
then). Board only; each case skips without the model it needs:

    BLLM_TEST_NATIVE_DIR      any model directory (model.json), e.g. a Qwen3.5 package
    BLLM_TEST_OFFICIAL_DIR    an official LLM 2.0 text package (the dense engine)
    BLLM_TEST_REFUSED_HBM     any .hbm, with BLLM_TEST_REFUSED_GRAPH its graph name: the test
                              has bpurt refuse it (BPURT_REFUSE, bpurt's hook for this)
    BLLM_TEST_OFFICIAL_VLM_DIR  an official LLM 2.0 package with a vision tower (for the
                              description check; the text package works too)
"""

import json
import os
import subprocess
import sys

import pytest

bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")

pytestmark = pytest.mark.skipif(not bllm._HAVE_NATIVE, reason="native runtime not built")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Greedy, with every token's log-probabilities and the whole cache state after the turn:
# a runtime that computed anything differently would show up in one of them.
RUN = r"""
import hashlib, json, sys
import bllm
s = bllm.load(sys.argv[1], vision=False)
s.set_sampling(temp=0.0, logprobs=4)
text = "The board has six cores and a neural accelerator. " * 12 + "\nWhat does the board have?"
reply = s.chat(text, max_new=12)
lp = [(t["id"], t["logprob"], t["top"]) for t in s.last_logprobs()]
info = bllm.runtime_info()
print("RESULT" + json.dumps(dict(
    runtime=info["runtime"], models=[(m["runtime"], m["reason"]) for m in info["models"]],
    reply=reply, logprobs=lp, state=hashlib.sha256(s.snapshot()).hexdigest())))
"""


def run(model, **env):
    e = dict(os.environ)
    e.pop("BLLM_RUNTIME", None)
    e.update(env)
    p = subprocess.run([sys.executable, "-c", RUN, model], env=e, capture_output=True,
                       text=True)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
    assert p.returncode == 0 and line, p.stdout[-2000:] + p.stderr[-2000:]
    return json.loads(line[len("RESULT"):])


def test_runtime_info_names_the_default():
    e = dict(os.environ)
    for value, want in (("", "bpurt"), ("bpurt", "bpurt"), ("dnn", "dnn")):
        e["BLLM_RUNTIME"] = value
        p = subprocess.run([sys.executable, "-c",
                            "import bllm; print('R=' + bllm.runtime_info()['runtime'])"],
                           env=e, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert f"R={want}" in p.stdout.splitlines(), (value, p.stdout)


@pytest.mark.parametrize("var", ["BLLM_TEST_NATIVE_DIR", "BLLM_TEST_OFFICIAL_DIR"])
def test_both_runtimes_give_the_same_tokens_and_state(var):
    model = os.environ.get(var)
    if not model:
        pytest.skip(f"set {var}")
    a = run(model, BLLM_RUNTIME="dnn")
    b = run(model)
    assert a["runtime"] == "dnn" and b["runtime"] == "bpurt"
    assert a["models"] and all(m == ["dnn", "BLLM_RUNTIME=dnn"] for m in a["models"])
    assert b["models"] and all(m == ["bpurt", ""] for m in b["models"]), b["models"]
    print(f"\n  {var}: {len(b['logprobs'])} tokens, state {b['state'][:16]}")
    assert b["reply"] == a["reply"]
    assert b["logprobs"] == a["logprobs"]
    assert b["state"] == a["state"]


def test_an_unknown_runtime_is_an_error():
    model = os.environ.get("BLLM_TEST_NATIVE_DIR")
    if not model:
        pytest.skip("set BLLM_TEST_NATIVE_DIR")
    e = dict(os.environ, BLLM_RUNTIME="cuda")
    p = subprocess.run([sys.executable, "-c", "import sys, bllm; bllm.load(sys.argv[1])", model],
                       env=e, capture_output=True, text=True)
    assert p.returncode != 0
    assert "BLLM_RUNTIME=cuda" in p.stderr


def test_a_refused_file_runs_on_libdnn():
    hbm = os.environ.get("BLLM_TEST_REFUSED_HBM")
    graph = os.environ.get("BLLM_TEST_REFUSED_GRAPH")
    probe = os.path.join(ROOT, "build", "examples", "bllm_graph_probe")
    if not (hbm and graph):
        pytest.skip("set BLLM_TEST_REFUSED_HBM and BLLM_TEST_REFUSED_GRAPH")
    if not os.path.exists(probe):
        pytest.skip("bllm_graph_probe is built in the build tree only")
    e = dict(os.environ, BPURT_REFUSE=hbm)   # bpurt refuses this file, whatever it holds
    e.pop("BLLM_RUNTIME", None)
    p = subprocess.run([probe, "--model", hbm, "--graph", graph], env=e, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    said = [l for l in p.stderr.splitlines() if "runs on libdnn: bpurt cannot run it" in l]
    print("\n  " + "\n  ".join(said))
    assert len(said) == 1
    assert ", on dnn" in p.stdout


def test_reading_an_official_description_loads_nothing():
    """read_hbm_desc() reads the description an official language .hbm carries from the file:
    the process holds no BPU memory before or after, and a tower file reads too."""
    pkg = os.environ.get("BLLM_TEST_OFFICIAL_VLM_DIR") or os.environ.get("BLLM_TEST_OFFICIAL_DIR")
    if not pkg:
        pytest.skip("set BLLM_TEST_OFFICIAL_VLM_DIR or BLLM_TEST_OFFICIAL_DIR")
    from bllm._modelmeta import find_official_package
    files = find_official_package(pkg)
    code = r"""
import json, os, sys
from bllm._bllm_native import bpu_memory_of, read_hbm_desc
pid = os.getpid()
before = bpu_memory_of(pid)
lang = read_hbm_desc(sys.argv[1])
tower = read_hbm_desc(sys.argv[2]) if sys.argv[2] else None
print("RESULT" + json.dumps(dict(before=before, after=bpu_memory_of(pid), keys=sorted(json.loads(lang)),
                                 size=len(lang), tower=tower)))
"""
    tower = str(files["vision"] or files["audio"] or "")
    p = subprocess.run([sys.executable, "-c", code, str(files["language"]), tower],
                       capture_output=True, text=True, timeout=120)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
    assert p.returncode == 0 and line, p.stdout[-2000:] + p.stderr[-2000:]
    r = json.loads(line[len("RESULT"):])
    print(f"\n  {r['size']} bytes of description; BPU memory held {r['before']} -> {r['after']}")
    assert r["before"] == 0 and r["after"] == 0
    assert "horizon" in r["keys"]
    if tower:
        assert isinstance(r["tower"], str)
