"""Cards by sentence or by paragraph (the "Cards" setting, 2026-12-24).

By paragraph is the merge chain the replay tools were tuned on. By sentence
joins a chunk only when the text says the sentence is not over. Each
WebSocket case below sends the same speech in both modes, so a test shows
the difference instead of only one side of it. Sentences are invented.
"""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

import server as srv
import speakers
from conftest import collect_until, speak, speak_flowing, trace_records

STATIC = Path(__file__).parent.parent / "static"


def test_sentence_continues_reads_both_halves_of_the_evidence():
    assert srv.sentence_continues("Wir waren gestern im Garten und",
                                  "Haben dort gesessen.")       # no end mark
    assert srv.sentence_continues("Er sagte, dass er...",
                                  "Morgen kommt.")              # trails off
    assert srv.sentence_continues("Wir waren im Bereich des Gartens.",
                                  "ausgestreut, damit es abläuft.")  # lowercase
    assert not srv.sentence_continues("Das war klar.", "Wir sehen uns morgen.")
    assert not srv.sentence_continues("Kommst du mit?", "Ja.")


def test_the_server_knows_both_card_modes():
    assert srv.CARD_MODES == ("sentence", "paragraph")


@contextmanager
def session(client, cards=None, **extra):
    with client.websocket_connect("/ws") as ws:
        cfg = {"type": "config", "mode": "auto-de-en", **extra}
        if cards is not None:
            cfg["cards"] = cards
        ws.send_text(json.dumps(cfg))
        yield ws


def final_of(msgs):
    return next(m for m in msgs if m["type"] == "final")


def two_chunks(client, stub_transcribe, cards, first, second,
               flowing=False, second_chunks=10):
    """Say `first`, then `second`; return both final messages."""
    with session(client, cards) as ws:
        stub_transcribe.result = {"text": first, "language": "de"}
        (speak_flowing if flowing else speak)(ws)
        one = final_of(collect_until(ws))
        stub_transcribe.result = {"text": second, "language": "de"}
        speak(ws, speech_chunks=second_chunks)
        two = final_of(collect_until(ws))
    return one, two


def test_a_cap_cut_finished_sentence_starts_a_new_card_by_sentence(
        client, stub_transcribe):
    """The case Chester saw most: continuous speech, cut by the cap after a
    finished sentence. By paragraph, flowed_on joins it; by sentence the
    next sentence gets its own card."""
    args = ("Regenrinnen gibt es hier nicht, dann tropft das da runter.",
            "Und darunter haben sie Kies ausgestreut.")
    _, para = two_chunks(client, stub_transcribe, "paragraph", *args,
                         flowing=True)
    _, sent = two_chunks(client, stub_transcribe, "sentence", *args,
                         flowing=True)
    assert "replaces" in para
    assert "replaces" not in sent
    assert sent["text"] == "Und darunter haben sie Kies ausgestreut."


def test_an_unfinished_sentence_still_joins_by_sentence(client,
                                                        stub_transcribe):
    first, second = two_chunks(client, stub_transcribe, "sentence",
                               "Wir waren gestern im Garten und",
                               "Haben dort lange gesessen.")
    assert second["replaces"] == first["id"]
    assert second["text"] == ("Wir waren gestern im Garten und "
                              "Haben dort lange gesessen.")


def test_a_lowercase_start_joins_across_a_full_stop_by_sentence(
        client, stub_transcribe):
    """Whisper puts a full stop before the verb arrives; the casing of the
    next chunk is what says the sentence went on."""
    first, second = two_chunks(client, stub_transcribe, "sentence",
                               "Den Kies haben sie im Bereich des Gartens.",
                               "ausgestreut, damit das Wasser abläuft.")
    assert second["replaces"] == first["id"]


def test_a_short_reply_is_its_own_card_by_sentence(client, stub_transcribe):
    """By paragraph a reply of three words or fewer is absorbed into the
    card before it; by sentence it is a card of its own."""
    args = ("Wir waren gestern im Garten.", "Ja, genau.")
    _, para = two_chunks(client, stub_transcribe, "paragraph", *args,
                         second_chunks=4)
    _, sent = two_chunks(client, stub_transcribe, "sentence", *args,
                         second_chunks=4)
    assert "replaces" in para
    assert "replaces" not in sent and sent["text"] == "Ja, genau."


def test_no_cards_key_keeps_paragraphs(client, stub_transcribe):
    """Clients that send nothing (replay tools, older pages) keep the old
    behaviour, so earlier measurements stay comparable."""
    _, second = two_chunks(client, stub_transcribe, None,
                           "Wir waren gestern im Garten.", "Ja, genau.",
                           second_chunks=4)
    assert "replaces" in second


def test_an_unknown_cards_value_is_ignored(client, stub_transcribe):
    _, second = two_chunks(client, stub_transcribe, "words",
                           "Wir waren gestern im Garten.", "Ja, genau.",
                           second_chunks=4)
    assert "replaces" in second


def test_the_mode_can_change_mid_session(client, stub_transcribe):
    with session(client, "paragraph") as ws:
        stub_transcribe.result = {"text": "Wir waren gestern im Garten.",
                                  "language": "de"}
        speak(ws)
        collect_until(ws)
        ws.send_text(json.dumps({"type": "config", "mode": "auto-de-en",
                                 "cards": "sentence"}))
        stub_transcribe.result = {"text": "Ja, genau.", "language": "de"}
        speak(ws, speech_chunks=4)
        second = final_of(collect_until(ws))
    assert "replaces" not in second


def test_the_trace_records_the_card_mode(client, stub_transcribe, trace_file):
    with session(client, "sentence") as ws:
        speak(ws)
        collect_until(ws)
    assert trace_records(trace_file)[-1]["cards"] == "sentence"


# --- with Speakers on, both the voice and the sentence must agree ---------

ANNA = np.array([1.0, 0.0])
BERT = np.array([0.0, 1.0])
LONG = 30


@pytest.fixture
def voices(monkeypatch):
    queue = []
    monkeypatch.setattr(speakers, "_model", object())
    monkeypatch.setattr(speakers, "embed",
                        lambda audio, min_sec=None: queue.pop(0))
    return queue


def say(ws, stub_transcribe, text):
    stub_transcribe.result = {"text": text, "language": "de"}
    speak(ws, speech_chunks=LONG)
    return final_of(collect_until(ws))


def test_same_voice_finished_sentence_splits_by_sentence(client,
                                                         stub_transcribe,
                                                         voices):
    voices.extend([ANNA, ANNA])
    with session(client, "sentence", speakers=True) as ws:
        say(ws, stub_transcribe, "Wir waren gestern im Garten.")
        second = say(ws, stub_transcribe, "Danach haben wir Kaffee getrunken.")
    assert "replaces" not in second


def test_a_new_voice_splits_an_unfinished_sentence_by_sentence(
        client, stub_transcribe, voices):
    voices.extend([ANNA, BERT])
    with session(client, "sentence", speakers=True) as ws:
        say(ws, stub_transcribe, "Wir waren gestern im Garten und")
        second = say(ws, stub_transcribe, "Haben dort lange gesessen.")
    assert "replaces" not in second


def test_same_voice_unfinished_sentence_joins_by_sentence(client,
                                                          stub_transcribe,
                                                          voices):
    voices.extend([ANNA, ANNA])
    with session(client, "sentence", speakers=True) as ws:
        first = say(ws, stub_transcribe, "Wir waren gestern im Garten und")
        second = say(ws, stub_transcribe, "Haben dort lange gesessen.")
    assert second["replaces"] == first["id"]


# --- the page -------------------------------------------------------------

def test_the_cards_control_is_wired_and_defaults_to_sentences():
    html = (STATIC / "index.html").read_text()
    js = (STATIC / "app.js").read_text()
    assert '<option value="sentence" selected>' in html
    assert 'value="paragraph"' in html
    assert "cards: cardsSel.value" in js            # sent and saved
    assert js.count("cards: cardsSel.value") == 2
    assert 'saved.cards === "paragraph"' in js       # a saved choice returns
    assert "cardsSel.onchange" in js
