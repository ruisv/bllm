#!/usr/bin/env python3
"""How much BPU memory is in use, by whom, and whether a model fits in the rest.

BPU memory comes out of the ION regions the board's device tree reserves; the rest of system
memory is out of the BPU's reach, however much of it is free. The regions are resized with
`sudo hb_switch_ion.sh <balanced|bpu_first|cpu_first|default>` and a reboot.

Ships with the package, so `conda install bllm` puts it on PATH:

    bllm-bpu-mem                      # the ION regions, who holds BPU memory, what is free
    bllm-bpu-mem <model dir>          # ... and whether that model fits
    bllm-bpu-mem <model dir> --json   # the same as JSON
    bllm-bpu-mem <model dir> --load   # load it and run every graph once: what it really takes

Nothing is allocated to find out: every BPU buffer is an ION buffer, and the kernel lists the
ones each process holds. As a regular user only your own processes can be inspected, so run it
with sudo to count everybody's; buffers a kernel driver keeps for itself (camera, codecs) are
never seen. Either way "free" is an upper bound.

The .hbm sizes are only part of what a model takes. A graph also takes intermediate and
temporary memory when it first runs, and BLLM its caches: the S600 Qwen3.5-4B package is
8.4 GiB of graphs and 16 GiB running. So without --load "fits" means the graphs fit, which is
necessary, not sufficient; --load (tens of seconds for a large model) answers the question
itself, and measures exactly what this process took.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

GiB = 1 << 30
MiB = 1 << 20

# The graphs share the free memory with what the runtime allocates for them (KV cache,
# recurrent state, inputs and outputs). Less spare than this and the model is called tight.
SPARE = 512 * MiB


def model_graphs(path: "str | os.PathLike[str]") -> "list[tuple[str, int]]":
    """The .hbm files a model loads, as (name, bytes).

    A directory with a `model.json` loads every .hbm the manifest names; one without (an
    official release) loads the .hbm files in it; a .hbm file is a model of one graph.
    """
    p = Path(path).expanduser()
    if p.is_file():
        return [(p.name, p.stat().st_size)]
    if not p.is_dir():
        raise FileNotFoundError(f"{p}: no such model directory or .hbm file")
    manifest = p / "model.json"
    if not manifest.is_file():
        hbms = sorted(q for q in p.iterdir() if q.suffix == ".hbm" and q.is_file())
        if not hbms:
            raise FileNotFoundError(f"{p}: no model.json and no .hbm files")
        return [(q.name, q.stat().st_size) for q in hbms]

    names: list[str] = []

    def walk(v) -> None:
        if isinstance(v, str):
            if v.endswith(".hbm"):
                names.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(json.loads(manifest.read_text(encoding="utf-8")))
    out: list[tuple[str, int]] = []
    seen: set[Path] = set()
    for n in names:
        f = (p / n).resolve()
        if f in seen:
            continue
        seen.add(f)
        if not f.is_file():
            raise FileNotFoundError(f"{p}: model.json names {n}, which does not exist")
        out.append((n, f.stat().st_size))
    if not out:
        raise FileNotFoundError(f"{p}: model.json names no .hbm")
    return out


def assess(graphs: "list[tuple[str, int]]", mem: dict) -> dict:
    """Whether `graphs` fit in the memory `mem` describes (from `bllm.bpu_memory()`).

    Returns {"verdict": "fits" | "tight" | "no", "too_big": [names], "need": bytes,
    "reasons": [str]}.
    """
    free = mem["free"]
    need = sum(s for _, s in graphs)
    too_big: list[str] = []
    reasons: list[str] = []
    if not mem["spans_regions"]:
        for n, s in graphs:
            if s > mem["largest_region"]:
                too_big.append(n)
                reasons.append(f"{n} ({_gib(s)}) is larger than the largest ION region "
                               f"({_gib(mem['largest_region'])}); one allocation cannot span "
                               "regions on this board, so it cannot load at all")
    if need > free:
        reasons.append(f"its graphs need {_gib(need)}, more than the {_gib(free)} free")
    if reasons:
        verdict = "no"
        if need > free:
            reasons.append("free memory is what other processes leave: stop those holding "
                           "BPU memory (listed above) and check again")
        reasons.append("if it still does not fit, enlarge the ION regions: `sudo "
                       "hb_switch_ion.sh balanced` (or `bpu_first`, the most BPU memory) "
                       "and reboot")
    elif free - need < SPARE:
        verdict = "tight"
        reasons.append(f"only {_gib(free - need)} would be left for the runtime's buffers "
                       "(KV cache, recurrent state)")
    else:
        verdict = "fits"
    if verdict != "no":
        if not mem["spans_regions"]:
            reasons.append("each graph must fit inside one ION region, and which region the "
                           "memory in use sits in is not known: `--load` settles it")
        if not mem["complete"]:
            reasons.append("only your own processes were inspected, so others may hold more: "
                           "run with sudo to count every process")
        reasons.append("only the .hbm sizes are counted: running also takes each graph's "
                       "intermediate memory and BLLM's caches, several GiB for a large model "
                       "— `--load` measures it")
    return {"verdict": verdict, "too_big": too_big, "need": need, "reasons": reasons}


def measure_load(path: str) -> dict:
    """Load the model at `path`, run each of its graphs once, and say what that took.

    What this process holds is measured before and after feeding a prompt longer than one
    prefill chunk (with a picture when the model has a vision tower) and decoding a token, so
    the graphs' intermediate memory, allocated on their first run, is counted. A model that
    does not fit fails right here, which answers the question too. Returns {"ok": True,
    "taken": bytes, "free_after": bytes, "runtimes": [{path, runtime, reason}]} or
    {"ok": False, "error": str}; "runtimes" says which BPU runtime ran each graph file.
    """
    import gc

    import bllm
    import numpy as np
    from bllm._bllm_native import bpu_memory_of

    pid = os.getpid()
    before = bpu_memory_of(pid)
    session = None
    try:
        session = bllm.load(path)
        prompt = "The printing press spread across Europe within fifty years. " * 12
        if isinstance(session, bllm.NativeVlmSession):
            ramp = np.arange(320, dtype=np.uint8)
            img = np.stack([np.add.outer(ramp, ramp), np.add.outer(ramp, ramp[::-1]),
                            np.broadcast_to(ramp[:, None], (320, 320))], -1).astype(np.uint8)
            session.chat(prompt, images=[np.ascontiguousarray(img)], max_new=2)
        else:
            session.chat(prompt, max_new=2)
        taken = bpu_memory_of(pid) - before
        free_after = bllm.bpu_memory()["free"]
        runtimes = bllm.runtime_info()["models"]
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}
    finally:
        del session
        gc.collect()
    return {"ok": True, "taken": taken, "free_after": free_after, "runtimes": runtimes}


def board_name(device_tree: str = "/proc/device-tree") -> str:
    try:
        return Path(device_tree, "model").read_bytes().split(b"\0")[0].decode().strip()
    except OSError:
        return ""


def _gib(n: int) -> str:
    return f"{n / GiB:.2f} GiB"


def _flush_c_stdio() -> None:
    """Flush the C library's stdio buffers. The runtime logs with printf, and into a pipe C
    buffers that until exit, when it would land after our output whatever fd 1 is by then."""
    try:
        import ctypes
        ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):
        pass


@contextlib.contextmanager
def _silenced():
    """Send fds 1 and 2 to /dev/null: the runtime prints a log line on loading a model."""
    sys.stdout.flush()
    sys.stderr.flush()
    _flush_c_stdio()
    saved = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        _flush_c_stdio()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bllm-bpu-mem", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?",
                    help="model directory (model.json or an official release) or a .hbm")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--load", action="store_true",
                    help="load the model and run every graph once, to measure what it "
                         "really takes (tens of seconds for a large model)")
    ap.add_argument("--verbose", action="store_true",
                    help="keep the runtime's own log lines")
    # Older releases measured by allocating, and --quick skipped the slow totals.
    ap.add_argument("--quick", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    graphs = None
    if args.model:
        try:
            graphs = model_graphs(args.model)
        except (OSError, ValueError) as e:
            print(f"bllm-bpu-mem: {e}", file=sys.stderr)
            return 2
    if args.load and not graphs:
        print("bllm-bpu-mem: --load needs a model directory", file=sys.stderr)
        return 2

    quiet = contextlib.nullcontext() if args.verbose else _silenced()
    with quiet:
        try:
            import bllm
            mem = bllm.bpu_memory()
            err = None
        except (ImportError, RuntimeError) as e:
            err = e
    if err is not None:
        print(f"bllm-bpu-mem: {err}", file=sys.stderr)
        return 2

    result = assess(graphs, mem) if graphs else None
    load = None
    if args.load and result["verdict"] != "no":
        with contextlib.nullcontext() if args.verbose else _silenced():
            load = measure_load(args.model)
        result["load"] = load
        result["verdict"] = "fits" if load["ok"] else "no"

    board = board_name()
    if args.json:
        out = {"board": board, "memory": mem}
        if graphs:
            out["model"] = {"path": args.model, "graphs": dict(graphs), **result}
        print(json.dumps(out, indent=2))
    else:
        _print_memory(board, mem)
        if graphs:
            _print_model(args.model, graphs, result, load)
    if result and result["verdict"] == "no":
        return 1
    return 0


def _print_memory(board: str, mem: dict) -> None:
    print(f"BPU memory on {board or 'this board'}")
    regions = mem["regions"]
    if regions:
        print("  ION regions  " + "   ".join(f"{k} {_gib(v)}" for k, v in regions.items()))
    else:
        print("  ION regions  none found in the device tree")
    print(f"  capacity     {_gib(mem['capacity'])}"
          + ("" if mem["spans_regions"] else
             f"   (one allocation stays inside one region: at most {_gib(mem['largest_region'])})"))
    print(f"  in use       {_gib(mem['used'])}")
    for u in mem["users"]:
        tag = "" if u["uses_bpu"] else "   (memory only)"
        print(f"    {u['pid']:>7}  {u['user']:<10} {u['name']:<16} {_gib(u['bytes']):>10}"
              f"  {u['buffers']:>4} buffers{tag}")
    print(f"  free         {_gib(mem['free'])}")
    if not mem["complete"]:
        print("  (only your own processes were inspected: run with sudo to count every "
              "process's memory)")


def _print_model(path: str, graphs, result: dict, load) -> None:
    print(f"\nModel {path}")
    w = max(len(n) for n, _ in graphs)
    for n, s in graphs:
        flag = "   larger than any ION region" if n in result["too_big"] else ""
        print(f"  {n:<{w}}  {_gib(s):>10}{flag}")
    print(f"  {'all graphs':<{w}}  {_gib(result['need']):>10}")
    if load is None:
        verdict = {"fits": "the graphs fit", "tight": "the graphs fit, but tight",
                   "no": "does not fit"}[result["verdict"]]
        print(f"  -> {verdict}")
        for r in result["reasons"]:
            print(f"     {r}")
    elif load["ok"]:
        print(f"  -> fits: loaded and ran, it took {_gib(load['taken'])}; "
              f"{_gib(load['free_after'])} left free")
        for r in load.get("runtimes", []):
            why = f" ({r['reason']})" if r["reason"] else ""
            print(f"     {Path(r['path']).name} ran on {r['runtime']}{why}")
    else:
        print("  -> does not fit: loading and running it failed")
        print(f"     {load['error']}")
        print("     free memory is what other processes leave: stop those holding BPU "
              "memory and try again, or enlarge the ION regions (`sudo hb_switch_ion.sh "
              "bpu_first` and reboot)")


if __name__ == "__main__":
    sys.exit(main())
