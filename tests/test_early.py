"""Early translation of the live line (off by default, 2026-12-24).

The live German line is translated while the sentence is still running,
with ___ where a verb has not been spoken yet. The model call is replaced by
a double in the WebSocket tests, so each test states what the model said and
checks what reaches the page. Sentences are invented.
"""
import asyncio
import json
from pathlib import Path

import pytest

import claude_api
import server as srv
from conftest import (SILENCE_CHUNK, SPEECH_CHUNK, collect_until_bounded,
                      trace_records)

STATIC = Path(__file__).parent.parent / "static"
GERMAN = "Wir haben gestern im Garten den ganzen Tag"


# --- what the page shows ---------------------------------------------------

def test_a_trailing_blank_shows_as_an_ellipsis():
    assert srv.early_display("We spent ___") == "We spent…"
    assert srv.early_display("We ___ the whole day ___.") == \
        "We ___ the whole day…"
    assert srv.early_display("  so if you ___ ,") == "so if you…"


def test_a_blank_inside_the_sentence_stays():
    assert srv.early_display("There you can ___ a hose up there") == \
        "There you can ___ a hose up there"


def test_a_line_that_is_only_a_blank_shows_nothing():
    assert srv.early_display("___") == ""
    assert srv.early_display("…") == ""


# --- the model call ----------------------------------------------------------

def test_translate_early_asks_ollama_with_the_blank_prompt(fake_ollama):
    out = asyncio.run(srv.translate_early(GERMAN, "gemma4:26b"))
    body = fake_ollama["chat"]
    assert out == "Refined translation."
    assert body["messages"][0]["content"] == srv.EARLY_SYSTEM
    assert body["messages"][1]["content"] == GERMAN
    assert body["stream"] is False and body["think"] is False
    assert body["options"]["num_ctx"] == srv.OLLAMA_NUM_CTX


def test_translate_early_leaves_think_alone_for_other_models(fake_ollama):
    asyncio.run(srv.translate_early(GERMAN, "gemma3:12b"))
    assert "think" not in fake_ollama["chat"]


def test_translate_early_goes_to_claude_for_the_claude_model(stub_claude):
    out = asyncio.run(srv.translate_early(GERMAN, claude_api.MODEL))
    assert out == "Claude translation."
    assert stub_claude.calls[-1][0]["content"] == srv.EARLY_SYSTEM


def test_translate_early_is_none_when_ollama_refuses(fake_ollama):
    assert asyncio.run(srv.translate_early(GERMAN, "missing-model")) is None


def test_translate_early_is_none_when_ollama_is_down(dead_ollama):
    assert asyncio.run(srv.translate_early(GERMAN, "gemma4:26b")) is None


# --- the session -------------------------------------------------------------

class Early:
    """Stands in for translate_early: records calls, answers `answer`."""

    def __init__(self):
        self.answer = "We spent ___ the whole day ___"
        self.calls = []
        self.delay = 0.0

    async def __call__(self, text, model):
        self.calls.append((text, model))
        await asyncio.sleep(self.delay)
        return self.answer


@pytest.fixture
def early_model(monkeypatch):
    stub = Early()
    monkeypatch.setattr(srv, "translate_early", stub)
    monkeypatch.setattr(srv, "PARTIAL_INTERVAL_SEC", 0.0)
    return stub


def still_talking(ws, chunks=30):
    """Speech with no closing silence: 3.8 s, under SOFT_MAX_SEC, so the
    utterance is still open and the live line belongs to it."""
    for _ in range(3):
        ws.send_bytes(SILENCE_CHUNK)
    for _ in range(chunks):
        ws.send_bytes(SPEECH_CHUNK)


def configure(ws, **cfg):
    ws.send_text(json.dumps({"type": "config", "mode": "auto-de-en", **cfg}))


def test_the_live_line_is_translated_when_early_is_on(client, stub_transcribe,
                                                      early_model, trace_file):
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local", model="gemma3:12b")
        still_talking(ws)
        msgs = collect_until_bounded(ws, "partial_translation")
    early = msgs[-1]
    partial = next(m for m in msgs if m["type"] == "partial")
    assert early["text"] == "We spent ___ the whole day…"
    assert early["after"] == partial["after"]
    assert early_model.calls[0] == (GERMAN, "gemma3:12b")
    rec = next(r for r in trace_records(trace_file) if r.get("event") == "early")
    assert rec["sent"] is True and rec["blank"] is True
    assert rec["claude"] is False


def test_early_still_works_after_a_speculative_decode(client, stub_transcribe,
                                                     early_model):
    """Regression, found in the first live replay: the setting was named
    `early`, the same name the audio loop gives the speculation's samples,
    so after the first pause every check compared an array to "off" and
    raised. A full utterance with a closing pause makes that speculation."""
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        for _ in range(8):
            ws.send_bytes(SILENCE_CHUNK)       # pause: speculation, then cut
        collect_until_bounded(ws, "translation_done")
        early_model.calls.clear()
        still_talking(ws)
        msgs = collect_until_bounded(ws, "partial_translation")
    assert msgs[-1]["text"] == "We spent ___ the whole day…"
    assert early_model.calls                   # asked again after the pause


def test_early_is_off_by_default(client, stub_transcribe, early_model):
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws)
        still_talking(ws)
        collect_until_bounded(ws, "partial")
        ws.send_text(json.dumps({"type": "ping"}))
    assert early_model.calls == []


def test_claude_translates_the_line_when_chosen(client, stub_transcribe,
                                                early_model, stub_claude):
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="claude")
        still_talking(ws)
        collect_until_bounded(ws, "partial_translation")
    assert early_model.calls[0][1] == claude_api.MODEL


def test_claude_falls_back_to_local_when_it_is_off(client, stub_transcribe,
                                                   early_model):
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="claude", model="gemma3:12b")
        still_talking(ws)
        collect_until_bounded(ws, "partial_translation")
    assert early_model.calls[0][1] == "gemma3:12b"


@pytest.mark.parametrize("text,mode", [
    ("I think we already missed the bus this morning", "auto-de-en"),
    (GERMAN, "auto-es-en"),
    (GERMAN, "en-de"),
])
def test_only_german_speech_in_a_german_mode_is_translated_early(
        client, stub_transcribe, early_model, text, mode):
    stub_transcribe.result = {"text": text, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "mode": mode,
                                 "early": "local"}))
        still_talking(ws)
        collect_until_bounded(ws, "partial")
    assert early_model.calls == []


def test_early_waits_when_whisper_is_behind(client, stub_transcribe,
                                            early_model, monkeypatch):
    monkeypatch.setattr(srv, "whisper_pending", srv.EARLY_MAX_QUEUE + 1)
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        collect_until_bounded(ws, "partial")
    assert early_model.calls == []


def test_one_early_translation_at_a_time(client, stub_transcribe,
                                         early_model):
    """Partials every 0 s here; with the model slow, later ones are skipped
    instead of queuing on the GPU."""
    early_model.delay = 0.5
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        msgs = collect_until_bounded(ws, "partial_translation")
    assert sum(m["type"] == "partial" for m in msgs) > 1
    assert len(early_model.calls) == 1


def test_a_translation_that_lands_after_the_cut_is_not_shown(
        client, stub_transcribe, early_model, trace_file):
    """Once the utterance is cut its card is coming; the early line for it
    would only flash and vanish."""
    early_model.delay = 0.5
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        collect_until_bounded(ws, "partial")
        for _ in range(8):
            ws.send_bytes(SILENCE_CHUNK)       # the pause cuts it
        msgs = collect_until_bounded(ws, "translation_done")
        # Let the slow early call finish and trace before the socket closes.
        ws.send_text(json.dumps({"type": "ping"}))
        import time
        time.sleep(0.7)
    assert not any(m["type"] == "partial_translation" for m in msgs)
    rec = next(r for r in trace_records(trace_file) if r.get("event") == "early")
    assert rec["sent"] is False


def test_an_empty_answer_shows_nothing(client, stub_transcribe, early_model,
                                       trace_file):
    early_model.answer = None
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        collect_until_bounded(ws, "partial")
        import time
        time.sleep(0.2)
    rec = next(r for r in trace_records(trace_file) if r.get("event") == "early")
    assert rec["sent"] is False and rec["blank"] is False


def test_a_partial_under_three_words_is_not_translated(client,
                                                        stub_transcribe,
                                                        early_model):
    stub_transcribe.result = {"text": "Felt deck.", "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        collect_until_bounded(ws, "partial")
    assert early_model.calls == []


def test_an_assistant_reply_is_dropped(client, stub_transcribe, early_model,
                                       trace_file):
    """Seen in the demo of 2026-12-24: gemma4 answered instead of
    translating, and the answer reached the screen."""
    early_model.answer = ('I am sorry, but I cannot translate "Felt deck" '
                          'as it is not German.')
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="local")
        still_talking(ws)
        msgs = collect_until_bounded(ws, "partial")
        import time
        time.sleep(0.2)
    assert not any(m["type"] == "partial_translation" for m in msgs)
    rec = next(r for r in trace_records(trace_file) if r.get("event") == "early")
    assert rec["sent"] is False and rec["reply"] is True


@pytest.mark.parametrize("text", [
    'I am sorry, but I cannot translate "Felt deck" as it is not German.',
    "I'm sorry, I only translate German speech.",
    "Please provide the German text you would like translated.",
    "This is not German.",
    "As an AI, I cannot know what comes next.",
    "There is no German text here.",
])
def test_the_reply_filter_catches_assistant_phrases(text):
    assert srv.EARLY_REPLY_RE.search(text)


@pytest.mark.parametrize("text", [
    "I can't ___ it by myself anymore.",
    "I cannot go there today.",
    "Sorry, we were late.",
    "Please come in.",
])
def test_the_reply_filter_leaves_speech_alone(text):
    assert not srv.EARLY_REPLY_RE.search(text)


def test_an_unknown_early_value_is_ignored(client, stub_transcribe,
                                           early_model):
    stub_transcribe.result = {"text": GERMAN, "language": "de"}
    with client.websocket_connect("/ws") as ws:
        configure(ws, early="always")
        still_talking(ws)
        collect_until_bounded(ws, "partial")
    assert early_model.calls == []


# --- the page ----------------------------------------------------------------

def test_the_early_control_is_wired_and_off_by_default():
    html = (STATIC / "index.html").read_text()
    js = (STATIC / "app.js").read_text()
    css = (STATIC / "style.css").read_text()
    assert '<option value="off" selected>Off</option>' in html
    assert 'id="partialTr"' in html
    assert js.count("early: earlySel.value") == 2       # sent and saved
    assert 'saved.early === "local"' in js and 'saved.early === "claude"' in js
    assert "earlySel.onchange" in js
    assert 'msg.type === "partial_translation"' in js
    # A stale line is dropped the same way a stale partial is.
    assert "msg.after < lastSegment) return;\n    showEarly" in js
    # Blanks are drawn as gaps, and a fill blinks.
    assert ".early .blank" in css and ".early.filled" in css
    assert "countBlanks(earlyText) > countBlanks(text)" in js
