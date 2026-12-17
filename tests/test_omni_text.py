"""An Omni package's text tower on its own: `bllm.load(omni, vision=False)`.

Point BLLM_TEST_OMNI_DIR at an omni model directory; everything skips otherwise. Run
pytest on the board (see CONTRIBUTING.md).

Its own module, and one session at a time: the multimodal session is released before
the text one loads, so two copies of the text tower are never in the BPU's ION
carveout together (see the note in `test_native_llm.py`).
"""

import gc
import os

import pytest

bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")

OMNI_DIR = os.environ.get("BLLM_TEST_OMNI_DIR")
QUESTION = "What is the capital of France? Answer in one sentence."
FOLLOW = "And what is the capital of Germany?"

pytestmark = pytest.mark.skipif(not (bllm._HAVE_NATIVE and OMNI_DIR),
                                reason="set BLLM_TEST_OMNI_DIR")


@pytest.fixture(scope="module")
def multimodal_reply():
    """The multimodal session's greedy reply to a text-only turn — the reference."""
    vlm = bllm.load(OMNI_DIR)
    assert isinstance(vlm, bllm.NativeVlmSession)
    vlm.set_sampling(temp=0.0)
    reply = vlm.chat(QUESTION, max_new=48)
    del vlm
    gc.collect()
    return reply


@pytest.fixture(scope="module")
def text(multimodal_reply):
    session = bllm.load(OMNI_DIR, vision=False)
    yield session
    del session
    gc.collect()


def test_loads_as_a_text_session(text):
    assert isinstance(text, bllm.NativeSession)


def test_replies_as_the_multimodal_session_does(text, multimodal_reply):
    """Same tower, same template, same positions: a text turn must come out token for
    token as it does from the multimodal session."""
    text.reset()
    text.set_sampling(temp=0.0)
    reply = text.chat(QUESTION, max_new=48)
    assert "Paris" in reply
    assert reply == multimodal_reply


def test_snapshot_restores_the_conversation(text):
    """The Omni tower takes its rope from the host; a snapshot must carry the position
    it continues from, so a restored context replies exactly as the original did."""
    text.reset()
    text.set_sampling(temp=0.0)
    text.chat(QUESTION, max_new=48)
    blob = text.snapshot()
    first = text.chat(FOLLOW, max_new=32)
    text.restore(blob)
    assert text.chat(FOLLOW, max_new=32) == first
    assert "Berlin" in first
