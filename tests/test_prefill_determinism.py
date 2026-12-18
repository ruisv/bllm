#!/usr/bin/env python3
"""Board test: a Qwen3.5 prompt fed in one call ends in the same state every time, the state it
ends in when fed one chunk per call with a snapshot after each.

A Qwen3.5 prefill graph runs the MatMuls against the recurrent (Gated DeltaNet) state on the
CPU, and they read the state where the BPU wrote it in the previous chunk. Unless that buffer is
invalidated first, the CPU can read lines it still holds from reading the same buffer two chunks
earlier (the caches alternate between two buffers). On an RDK S600 with libdnn a 31-chunk
prompt came out different on about one run in four, while feeding it one chunk per call with a
snapshot() in between (which invalidates the caches to read them) was always right. The two
feedings compute the same thing, so they must agree bit for bit: a snapshot holds every cache
and the last logits.

Run it on both runtimes (the hazard was libdnn's; bpurt invalidates what its CPU nodes read):

    BLLM_HYBRID_MODEL=~/models/<qwen3.5 dir> pytest tests/test_prefill_determinism.py -v
    BLLM_RUNTIME=dnn BLLM_HYBRID_MODEL=~/models/<qwen3.5 dir> pytest tests/test_prefill_determinism.py -v

Needs a Qwen3.5 package with a prefill graph on the board; skips otherwise.
"""
from __future__ import annotations

import os

import pytest

bllm = pytest.importorskip("bllm")

if not getattr(bllm, "available_backends", lambda: ())():
    pytest.skip("no native backend built", allow_module_level=True)

CHUNKS = 16           # the hazard needs three or more chunks back to back; more raise the odds
RUNS = int(os.environ.get("BLLM_TEST_DETERMINISM_RUNS", "4"))

TEXT = ("The history of the printing press begins in the fifteenth century, when Johannes "
        "Gutenberg combined movable metal type, oil-based ink and a wooden press adapted "
        "from those used for wine. Within fifty years printers were working in more than "
        "two hundred cities across Europe. ")


@pytest.fixture(scope="module")
def sess():
    path = os.path.expanduser(os.environ.get("BLLM_HYBRID_MODEL", "~/models/qwen35-0.8b"))
    if not os.path.isdir(path):
        pytest.skip(f"BLLM_HYBRID_MODEL not on this board ({path})")
    s = bllm.NativeSession(path)
    if s.arch != "hybrid" or not s.prefill_chunk:
        pytest.skip("not a Qwen3.5 package with a prefill graph")
    yield s
    s.reset()


def test_one_call_matches_chunk_by_chunk(sess):
    c = sess.prefill_chunk
    ids = sess.encode(TEXT * 40)
    n = CHUNKS * c + c // 2           # whole chunks, then a tail
    assert len(ids) >= n, "the test text is too short for this chunk size"
    ids = ids[:n]
    if n > sess.context_left:
        pytest.skip(f"{n} tokens do not fit this package's context")

    sess.reset()
    for at in range(0, n, c):
        sess.feed_ids(ids[at:at + c])
        sess.snapshot()
    want = sess.snapshot()

    for run in range(RUNS):
        sess.reset()
        sess.feed_ids(ids)
        assert sess.snapshot() == want, f"run {run}: the state after one call differs"
