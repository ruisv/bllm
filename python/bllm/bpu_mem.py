#!/usr/bin/env python3
"""How much BPU memory is free, and whether a model fits in it.

A graph's weights are loaded as one allocation, so a model fits when its largest .hbm is no
bigger than the largest free block and all its graphs together fit in the total. Both come
out of the ION regions the board's device tree reserves; the rest of system memory is out of
the BPU's reach, however much of it is free. The regions are resized with
`sudo hb_switch_ion.sh <balanced|bpu_first|cpu_first|default>` and a reboot.

Ships with the package, so `conda install bllm` puts it on PATH:

    bllm-bpu-mem                      # the board's ION regions and the free BPU memory
    bllm-bpu-mem <model dir>          # ... and whether that model fits
    bllm-bpu-mem <model dir> --json   # the same as JSON
    bllm-bpu-mem <model dir> --load   # load it and run every graph once: what it really takes

The .hbm sizes are only part of it. A graph also takes intermediate and temporary memory
when it first runs, and BLLM its caches: the S600 Qwen3.5-4B package is 8.4 GiB of graphs
and 16 GiB running. So without --load "fits" means the graphs fit, which is necessary, not
sufficient; --load (tens of seconds for a large model) answers the question itself.

The free memory is measured by allocating it, so the probe briefly takes up to all of it: a
model that another process loads at that moment can fail to allocate. It takes 0.3 s with
7 GiB of ION (S600) to 3 s with 15 GiB (S100P). `--quick` skips the totals.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import struct
import sys
from pathlib import Path

GiB = 1 << 30
MiB = 1 << 20

# The graphs share the free memory with what the runtime allocates for them (KV cache,
# recurrent state, inputs and outputs). Less spare than this and the model is called tight.
SPARE = 512 * MiB

_RESERVED = Path("/proc/device-tree/reserved-memory")


def ion_regions(root: Path = _RESERVED) -> "dict[str, int]":
    """The ION regions the device tree reserves, in bytes, keyed by node name without the
    address (`ion_reserved`, `ion_carveout`, `ion_cma`, ...). Empty off the board."""
    root = Path(root)
    out: dict[str, int] = {}
    if not root.is_dir():
        return out

    def cells(name: str, default: int) -> int:
        try:
            return struct.unpack(">I", (root / name).read_bytes()[:4])[0]
        except (OSError, struct.error):
            return default

    ac, sc = cells("#address-cells", 2), cells("#size-cells", 2)
    for node in sorted(root.iterdir()):
        name = node.name.split("@")[0]
        if not name.startswith("ion"):
            continue
        try:
            raw = (node / "reg").read_bytes()
        except OSError:
            continue
        if len(raw) < 4 * (ac + sc):
            continue
        words = struct.unpack(f">{ac + sc}I", raw[:4 * (ac + sc)])
        size = 0
        for w in words[ac:]:
            size = (size << 32) | w
        out[name] = size
    return out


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


def assess(graphs: "list[tuple[str, int]]", mem: "dict[str, int]") -> dict:
    """Whether `graphs` fit in the free memory `mem` (from `bllm.bpu_memory()`).

    Returns {"verdict": "fits" | "tight" | "no", "too_big": [names], "need": bytes,
    "reasons": [str]}. The graphs and BLLM's buffers are cached allocations, so the cached
    numbers decide. Without totals (a quick probe) only the largest block is checked.
    """
    largest, total = mem["largest_cached"], mem["total_cached"]
    need = sum(s for _, s in graphs)
    too_big = [n for n, s in graphs if s > largest]
    reasons: list[str] = []
    for n, s in graphs:
        if s > largest:
            reasons.append(f"{n} ({_gib(s)}) is larger than the largest free block "
                           f"({_gib(largest)}), so it cannot load at all")
    if total and need > total:
        reasons.append(f"its graphs need {_gib(need)}, more than the {_gib(total)} free in total")
    if reasons:
        verdict = "no"
        # The device tree says how big the regions are, not how they split into blocks or
        # what other processes hold, so it cannot tell which of the two is in the way.
        reasons.append("free memory is what other processes leave: stop those using the BPU "
                       "(a running bllm-serve, another model) and measure again")
        reasons.append("if it still does not fit, enlarge the ION regions: `sudo "
                       "hb_switch_ion.sh balanced` (or `bpu_first`, the most BPU memory) "
                       "and reboot")
    elif total and total - need < SPARE:
        verdict = "tight"
        reasons.append(f"only {_gib(total - need)} would be left for the runtime's buffers "
                       "(KV cache, recurrent state)")
    else:
        verdict = "fits"
        if not total:
            reasons.append("each graph fits a free block; the total was not measured, run "
                           "without --quick to check that they fit together")
    if verdict != "no":
        reasons.append("only the .hbm sizes are counted: running also takes each graph's "
                       "intermediate memory and BLLM's caches, several GiB for a large model "
                       "— `--load` measures it")
    return {"verdict": verdict, "too_big": too_big, "need": need, "reasons": reasons}


def measure_load(path: str) -> dict:
    """Load the model at `path`, run each of its graphs once, and say what that took.

    Free BPU memory is measured before and after feeding a prompt longer than one prefill
    chunk (with a picture when the model has a vision tower) and decoding a token, so the
    graphs' intermediate memory, allocated on their first run, is counted. A model that
    does not fit fails right here, which answers the question too. Returns {"ok": True,
    "taken": bytes, "free_after": bytes, "largest_after": bytes} or {"ok": False,
    "error": str}.
    """
    import gc

    import bllm
    import numpy as np

    before = bllm.bpu_memory()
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
        after = bllm.bpu_memory()
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}
    finally:
        del session
        gc.collect()
    taken = (before["total_cached"] - after["total_cached"]
             + before["total_uncached"] - after["total_uncached"])
    return {"ok": True, "taken": taken, "free_after": after["total_cached"],
            "largest_after": after["largest_cached"]}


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
    """Send fds 1 and 2 to /dev/null: the runtime prints a log line on loading and an error
    for every allocation that fails, which is how the probe finds the limit."""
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
    ap.add_argument("--quick", action="store_true",
                    help="measure only the largest blocks, not the totals")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--load", action="store_true",
                    help="load the model and run every graph once, to measure what it "
                         "really takes (tens of seconds for a large model)")
    ap.add_argument("--verbose", action="store_true",
                    help="keep the runtime's own log lines (one error per failed allocation)")
    args = ap.parse_args(argv)

    graphs = None
    if args.model:
        try:
            graphs = model_graphs(args.model)
        except (OSError, ValueError) as e:
            print(f"bllm-bpu-mem: {e}", file=sys.stderr)
            return 2

    quiet = contextlib.nullcontext() if args.verbose else _silenced()
    with quiet:
        try:
            import bllm
            info = bllm.runtime_info()
            mem = bllm.bpu_memory(total=not args.quick)
            err = None
        except (ImportError, RuntimeError) as e:
            err = e
    if err is not None:
        print(f"bllm-bpu-mem: {err}", file=sys.stderr)
        return 2

    if args.load and not graphs:
        print("bllm-bpu-mem: --load needs a model directory", file=sys.stderr)
        return 2
    regions = ion_regions()
    result = assess(graphs, mem) if graphs else None
    load = None
    if args.load and result["verdict"] != "no":
        with quiet if args.verbose else _silenced():
            load = measure_load(args.model)
        result["load"] = load
        result["verdict"] = "fits" if load["ok"] else "no"

    if args.json:
        out = {"soc": info.get("soc_name", ""), "ucp_version": info.get("ucp_version", ""),
               "ion_regions": regions, "free": mem}
        if graphs:
            out["model"] = {"path": args.model, "graphs": dict(graphs), **result}
        print(json.dumps(out, indent=2))
    else:
        print(f"BPU memory on {info.get('soc_name') or 'this board'} "
              f"(UCP {info.get('ucp_version', '?')})")
        if regions:
            print("  ION regions    " + "   ".join(f"{k} {_gib(v)}" for k, v in regions.items())
                  + f"   (sum {_gib(sum(regions.values()))})")
        print(f"  largest block  cached {_gib(mem['largest_cached'])}   "
              f"uncached {_gib(mem['largest_uncached'])}")
        if args.quick:
            print("  total          not measured (--quick)")
        else:
            print(f"  total free     cached {_gib(mem['total_cached'])}   "
                  f"uncached {_gib(mem['total_uncached'])}")
        if graphs:
            print(f"\nModel {args.model}")
            w = max(len(n) for n, _ in graphs)
            for n, s in graphs:
                flag = "   too big for the largest block" if n in result["too_big"] else ""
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
                      f"{_gib(load['free_after'])} left free "
                      f"(largest block {_gib(load['largest_after'])})")
            else:
                print(f"  -> does not fit: loading and running it failed")
                print(f"     {load['error']}")
                print("     free memory is what other processes leave: stop those using "
                      "the BPU and try again, or enlarge the ION regions (`sudo "
                      "hb_switch_ion.sh bpu_first` and reboot)")
    if result and result["verdict"] == "no":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
