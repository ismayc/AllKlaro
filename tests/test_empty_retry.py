"""The retry of an empty Whisper decode, where it meets the rest of the pipeline.

A decode made with a prompt that comes back empty is made once more without
the prompt (EMPTY_RETRY in server.py), and the result is shown only when it
shares a word with what the preview model heard. The basic paths are in
test_ws.py. These tests cover the combinations: which preview counts, the
other second decodes, the cards that follow, and the failures.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import server
from conftest import collect_until_bounded, speak, trace_records

ROOT = Path(__file__).parent.parent
ENDS = ("translation_done", "discard", "error")

FIRST = {"text": "Wir waren gestern im Garten.", "language": "de"}
EMPTY = {"text": "", "language": "de"}
# Long enough that it is not absorbed into the German card before it, so it
# gets its own card and its own direction.
ENGLISH = {"text": "The train to the airport leaves at seven tomorrow morning.",
           "language": "en"}
LOOPED = "ab cd ef, " * 8


def run_cards(client, count, mode="auto-de-en"):
    """Speak `count` utterances, and return the messages for each one."""
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "mode": mode}))
        cards = []
        for _ in range(count):
            speak(ws)
            cards.append(collect_until_bounded(ws, ENDS))
        return cards


def final_of(msgs):
    return next(m for m in msgs if m["type"] == "final")


@pytest.fixture(autouse=True)
def no_live_partials(monkeypatch):
    """Only whole-chunk previews may call the preview model here."""
    monkeypatch.setattr(server, "PARTIAL_INTERVAL_SEC", 1e9)


@pytest.fixture
def previews(stub_transcribe, stub_partial, monkeypatch):
    """Set the preview text of each card: previews(["first", "second"]).

    The retry decode waits until the second preview is stored. The server
    calls clean_partial and stores the text in one step of the event loop, so
    a retry that returns after that call always has the preview to compare.
    """
    stored = threading.Semaphore(0)
    real_clean = server.clean_partial

    def clean(text):
        stored.release()
        return real_clean(text)

    def set_texts(texts):
        queue = list(texts)

        def preview(audio):
            return queue.pop(0)

        def transcribe(audio, language, prompt=None):
            if len(stub_transcribe.calls) == 2:          # this is the retry
                for _ in range(2):
                    assert stored.acquire(timeout=5), "no preview was stored"
            return stub_transcribe(audio, language, prompt)

        monkeypatch.setattr(server, "clean_partial", clean)
        monkeypatch.setattr(server, "transcribe_partial", preview)
        monkeypatch.setattr(server, "transcribe", transcribe)

    return set_texts


# ------------------------------------------------------- which preview counts

def test_a_hallucinated_preview_supports_no_retry(
        client, stub_transcribe, previews, trace_file):
    """"Thank you." from the preview model counts as hearing nothing. Its
    words must not let a retry through that happens to repeat them."""
    previews(["wir waren gestern im garten", "Thank you."])
    stub_transcribe.queue = [FIRST, EMPTY, {
        "text": "Thank you for the coffee this morning.", "language": "en"}]
    msgs = run_cards(client, 2)[1]
    assert msgs[-1]["type"] == "discard"
    assert not any(m["type"] == "heard" for m in msgs)
    assert trace_records(trace_file)[-1]["retry_unheard"]


def test_a_shared_filler_supports_no_retry(client, stub_transcribe, previews,
                                           trace_file):
    previews(["wir waren gestern im garten", "by the um"])
    stub_transcribe.queue = [FIRST, EMPTY,
                             {"text": "Bye-bye. Um.", "language": "en"}]
    msgs = run_cards(client, 2)[1]
    assert msgs[-1]["type"] == "discard"
    assert trace_records(trace_file)[-1]["retry_unheard"]


def test_the_preview_of_another_card_does_not_count(
        client, stub_transcribe, previews, monkeypatch, trace_file):
    """A card removes its own preview when it ends, so an old preview is still
    there only when it landed after its card. The first one does that here,
    and it shares words with the retry of the second card."""
    previews(["the train leaves tomorrow", "genau so"])
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    first_card_done = threading.Event()
    preview, transcribe = server.transcribe_partial, server.transcribe

    def late_preview(audio):
        assert first_card_done.wait(5), "the second card never started"
        return preview(audio)

    def mark_second_card(audio, language, prompt=None):
        if len(stub_transcribe.calls) == 1:
            first_card_done.set()
        return transcribe(audio, language, prompt)

    monkeypatch.setattr(server, "transcribe_partial", late_preview)
    monkeypatch.setattr(server, "transcribe", mark_second_card)
    msgs = run_cards(client, 2)[1]
    assert msgs[-1]["type"] == "discard"
    assert trace_records(trace_file)[-1]["retry_unheard"]


def test_a_failed_preview_does_not_block_the_retry(
        client, stub_transcribe, stub_partial, monkeypatch, trace_file):
    """No preview is not the same as a preview that heard nothing: with
    nothing to compare, the retry is shown."""
    def broken(audio):
        raise RuntimeError("preview model failed")

    monkeypatch.setattr(server, "transcribe_partial", broken)
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    msgs = run_cards(client, 2)[1]
    assert final_of(msgs)["text"] == ENGLISH["text"]
    assert trace_records(trace_file)[-1]["retry_kept"]


def test_a_late_preview_does_not_block_the_retry(
        client, stub_transcribe, stub_partial, monkeypatch):
    """The preview lands after the card. The card does not wait for it."""
    release = threading.Event()
    calls = []

    def slow_second(audio):
        calls.append(1)
        if len(calls) == 2:
            release.wait(10)
        return "genau so"

    monkeypatch.setattr(server, "transcribe_partial", slow_second)
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    try:
        msgs = run_cards(client, 2)[1]
    finally:
        release.set()
    assert final_of(msgs)["text"] == ENGLISH["text"]


# ------------------------------------------------------- when a retry happens

def test_the_first_card_has_no_prompt_and_no_retry(client, stub_transcribe,
                                                   trace_file):
    stub_transcribe.queue = [EMPTY]
    msgs = run_cards(client, 1)[0]
    assert msgs[-1]["type"] == "discard"
    assert [c["prompt"] for c in stub_transcribe.calls] == [None]
    assert "retry_no_prompt" not in trace_records(trace_file)[-1]


def test_glossary_terms_alone_are_a_prompt_to_retry_without(
        client, stub_transcribe, monkeypatch):
    monkeypatch.setattr(server, "glossary_whisper_terms", lambda: "RevealKit")
    stub_transcribe.queue = [EMPTY, ENGLISH]
    msgs = run_cards(client, 1)[0]
    assert final_of(msgs)["text"] == ENGLISH["text"]
    assert [c["prompt"] for c in stub_transcribe.calls] == ["RevealKit.", None]


def test_a_good_decode_is_not_retried(client, stub_transcribe, trace_file):
    stub_transcribe.queue = [FIRST, ENGLISH]
    msgs = run_cards(client, 2)[1]
    assert final_of(msgs)["text"] == ENGLISH["text"]
    assert len(stub_transcribe.calls) == 2
    assert "retry_no_prompt" not in trace_records(trace_file)[-1]


@pytest.mark.parametrize("value, expected", [
    (None, True), ("1", True), ("0", False), ("off", False)])
def test_the_environment_switch(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "ALLKLARO_EMPTY_RETRY"}
    if value is not None:
        env["ALLKLARO_EMPTY_RETRY"] = value
    out = subprocess.run(
        [sys.executable, "-c", "import server; print(server.EMPTY_RETRY)"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    assert out.split()[-1] == str(expected)


# --------------------------------------------------------- what the retry does

def test_a_kept_retry_sets_the_direction_of_its_card(client, stub_transcribe):
    """The failed decode said German. The words that are shown are English,
    so the card goes from English into German."""
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    final = final_of(run_cards(client, 2)[1])
    assert (final["source"], final["target"]) == ("en", "de")
    assert "replaces" not in final


def test_the_retry_decodes_the_whole_chunk(client, stub_transcribe):
    """The first decode starts early, EARLY_SILENCE_FRAMES into the closing
    pause. The retry gets the finished chunk: the same speech plus the rest
    of the pause (22 frames of 32 ms in all, the 704 ms default here)."""
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    run_cards(client, 2)
    first, retry = (c["seconds"] for c in stub_transcribe.calls[1:])
    rest_of_pause = (22 - server.EARLY_SILENCE_FRAMES) * 0.032
    assert retry - first == pytest.approx(rest_of_pause)


def test_the_transcribe_time_includes_the_retry(client, stub_transcribe,
                                                monkeypatch, trace_file):
    def transcribe(audio, language, prompt=None):
        if len(stub_transcribe.calls) == 2:
            time.sleep(0.3)
        return stub_transcribe(audio, language, prompt)

    monkeypatch.setattr(server, "transcribe", transcribe)
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH]
    run_cards(client, 2)
    assert trace_records(trace_file)[-1]["transcribe_ms"] >= 290


# --------------------------------------------------- with other second decodes

def test_a_retry_after_an_out_of_pair_redo(client, stub_transcribe,
                                           trace_file):
    """Dutch is outside the pair, so the chunk is decoded again as German.
    That redo has the prompt too, and an empty one is retried like any other,
    with the language free again."""
    stub_transcribe.queue = [FIRST, {"text": "Goedemorgen.", "language": "nl"},
                             EMPTY, ENGLISH]
    final = final_of(run_cards(client, 2)[1])
    assert final["text"] == ENGLISH["text"]
    assert final["source"] == "en"
    assert [c["language"] for c in stub_transcribe.calls] \
        == [None, None, "de", None]
    assert [bool(c["prompt"]) for c in stub_transcribe.calls] \
        == [False, True, True, False]
    rec = trace_records(trace_file)[-1]
    assert rec["redo"] and rec["retry_kept"]


def test_a_retry_after_a_failed_forced_rescue(client, stub_transcribe,
                                              trace_file):
    """A forced mode whose decode loops is decoded with the language free. When
    the rescue gives only a known hallucination, the retry goes back to the
    pinned language, and the card keeps the direction the user picked."""
    stub_transcribe.queue = [
        FIRST,
        {"text": LOOPED, "language": "de"},
        {"text": "Thank you.", "language": "en"},
        {"text": "Das Buch liegt hier auf dem Tisch.", "language": "de"}]
    final = final_of(run_cards(client, 2, mode="de-en")[1])
    assert final["text"].endswith("Das Buch liegt hier auf dem Tisch.")
    assert (final["source"], final["target"]) == ("de", "en")
    assert [c["language"] for c in stub_transcribe.calls] \
        == ["de", "de", None, "de"]
    assert stub_transcribe.calls[3]["prompt"] is None
    rec = trace_records(trace_file)[-1]
    assert rec["redo_forced"] and rec["retry_kept"]


# ------------------------------------------------------- the cards that follow

def test_a_kept_retry_is_the_context_of_the_next_card(client, stub_transcribe):
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH, FIRST]
    run_cards(client, 3)
    assert stub_transcribe.calls[3]["prompt"] == ENGLISH["text"]


def test_a_dropped_retry_is_not_the_context_of_the_next_card(
        client, stub_transcribe, previews):
    previews(["wir waren gestern im garten", "genau so", "wir waren"])
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH, FIRST]
    cards = run_cards(client, 3)
    assert cards[1][-1]["type"] == "discard"
    assert stub_transcribe.calls[3]["prompt"] == FIRST["text"]


def test_a_retry_that_raises_costs_only_its_own_card(
        client, stub_transcribe, monkeypatch, trace_file):
    def transcribe(audio, language, prompt=None):
        result = stub_transcribe(audio, language, prompt)
        if len(stub_transcribe.calls) == 3:
            raise RuntimeError("decoder failed")
        return result

    monkeypatch.setattr(server, "transcribe", transcribe)
    stub_transcribe.queue = [FIRST, EMPTY, ENGLISH, ENGLISH]
    _, failed, after = run_cards(client, 3)
    assert failed[-1]["type"] == "error"
    assert "decoder failed" in failed[-1]["message"]
    assert final_of(after)["text"] == ENGLISH["text"]
    outcomes = [r["outcome"] for r in trace_records(trace_file)
                if "outcome" in r]
    assert outcomes == ["final", "error", "final"]
