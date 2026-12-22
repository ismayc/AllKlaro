"""The second pass over finished cards, and moving to Claude when slow.

The live path joins the translations of a card's pieces. These tests hold the
two promises built on top of that: a finished card is read once more as a
whole without delaying anything new, and conversation text goes to Claude only
when the owner allowed it.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

import claude_api
import server as srv
from conftest import (FakeWS, collect_until, collect_until_bounded, speak,
                      trace_records)
from test_model_pairing import MODELS, SIZES, extract, run_js

GERMAN = "Das ist sehr gut."
WHOLE = "Refined translation."          # what the fake Ollama answers unstreamed


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(srv, "PARTIAL_INTERVAL_SEC", 1e9)
    monkeypatch.setattr(srv, "SETTLE_SEC", 0.05)
    monkeypatch.setattr(srv, "SETTLE_POLL_SEC", 0.01)
    srv._prewarmed.clear()
    yield
    srv._prewarmed.clear()


def config(ws, **kw):
    ws.send_json({"type": "config", "model": "main-model",
                  "second_pass": "local", "gist": False, **kw})


def second_calls(fake_ollama):
    return [b for b in fake_ollama.get("all", []) if b.get("stream") is False
            and b.get("options", {}).get("num_predict") != 1]


def user_text(body):
    return body["messages"][-1]["content"]


def say(ws, text):
    ws.send_json({"type": "text", "text": text})


def revised(ws):
    return collect_until_bounded(ws, "translation_revised")[-1]


def two_pieces(stub_transcribe):
    stub_transcribe.queue = [
        {"text": "Und wenn du dann", "language": "de"},
        {"text": "nach Hause kommst.", "language": "de"}]


# ------------------------------------------------------------ finished cards


def test_a_card_built_from_pieces_is_read_once_more_whole(
        client, stub_transcribe, fake_ollama, monkeypatch, trace_file):
    # Long enough that the second piece always arrives while the card is open.
    monkeypatch.setattr(srv, "SETTLE_SEC", 1.0)
    two_pieces(stub_transcribe)
    with client.websocket_connect("/ws") as ws:
        config(ws)
        speak(ws)
        first = collect_until(ws)[-1]
        speak(ws)
        msgs = collect_until_bounded(ws, "translation_revised")
        assert first["refining"] is False       # one piece, already read whole
        final = next(m for m in msgs if m["type"] == "final")
        assert final["replaces"] == first["id"]
        done = next(m for m in msgs if m["type"] == "translation_done")
        assert done["refining"] is True
        assert msgs[-1] == {"type": "translation_revised", "id": final["id"],
                            "texts": {"en": WHOLE}, "claude": False}
        # The better text is what the next sentence sees as context.
        say(ws, GERMAN)
        collect_until(ws)
    assert [user_text(b) for b in second_calls(fake_ollama)] == [
        "Und wenn du dann nach Hause kommst."]
    assert WHOLE in [m["content"] for m in fake_ollama["chat"]["messages"]]
    events = [r for r in trace_records(trace_file) if "event" in r]
    assert [(e["outcome"], e["claude"], e["changed"]) for e in events] == [
        ("landed", False, True)]


def test_a_single_piece_is_not_read_twice_by_the_same_model(client,
                                                            fake_ollama):
    with client.websocket_connect("/ws") as ws:
        config(ws)
        say(ws, GERMAN)
        assert collect_until(ws)[-1]["refining"] is False
    assert second_calls(fake_ollama) == []


def test_with_a_draft_only_the_finished_card_goes_to_the_main_model(
        client, stub_transcribe, fake_ollama, monkeypatch):
    monkeypatch.setattr(srv, "SETTLE_SEC", 1.0)
    two_pieces(stub_transcribe)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        speak(ws)
        assert collect_until(ws)[-1]["refining"] is True
        speak(ws)
        msgs = collect_until_bounded(ws, "translation_revised")
        while msgs[-1]["texts"] == {}:           # the replaced card's answer
            msgs.append(revised(ws))
    calls = second_calls(fake_ollama)
    assert [(b["model"], user_text(b)) for b in calls] == [
        ("main-model", "Und wenn du dann nach Hause kommst.")]


def test_the_second_pass_waits_for_an_idle_moment_then_gives_up(
        client, fake_ollama, monkeypatch, trace_file):
    monkeypatch.setattr(srv, "REFINE_MAX_AGE_SEC", 0.1)
    monkeypatch.setattr(srv, "whisper_pending", 1)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        say(ws, GERMAN)
        assert revised(ws)["texts"] == {}        # the hint is still cleared
    assert second_calls(fake_ollama) == []
    assert trace_records(trace_file)[-1]["outcome"] == "gated"


def test_the_second_pass_runs_once_the_pipe_clears(client, fake_ollama,
                                                   monkeypatch):
    monkeypatch.setattr(srv, "whisper_pending", 1)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        say(ws, GERMAN)
        collect_until(ws)
        assert second_calls(fake_ollama) == []
        monkeypatch.setattr(srv, "whisper_pending", 0)
        assert revised(ws)["texts"] == {"en": WHOLE}


@pytest.mark.parametrize("answer,outcome", [(None, "error"), ("slow", "timeout")])
def test_a_failed_second_pass_keeps_the_first_text(client, monkeypatch,
                                                   trace_file, answer, outcome):
    monkeypatch.setattr(srv, "REFINE_TIMEOUT_SEC", 0.05)

    async def fail(*a, **k):
        if answer == "slow":
            await asyncio.sleep(5)

    monkeypatch.setattr(srv, "translate_once", fail)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        say(ws, GERMAN)
        assert revised(ws)["texts"] == {}
    assert trace_records(trace_file)[-1]["outcome"] == outcome


@pytest.mark.parametrize("act", ["correct", "improve", "redo"])
def test_a_person_outranks_the_second_pass(client, monkeypatch, act):
    """Whatever the user did while the call ran is what stays."""
    gate = asyncio.Event()

    async def slow(text, source, target, model, *a, **k):
        if model == "main-model" and text == GERMAN and not gate.is_set():
            started.append(1)
            if len(started) == 1:
                await gate.wait()
        return "Late answer."

    started = []
    monkeypatch.setattr(srv, "translate_once", slow)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        say(ws, GERMAN)
        uid = collect_until(ws)[-1]["id"]
        while not started:
            ws.portal.call(asyncio.sleep, 0.01)
        if act == "correct":
            ws.send_json({"type": "correction", "id": uid, "source": GERMAN,
                          "corrected": "Mine", "target": "en"})
        elif act == "improve":
            ws.send_json({"type": "improve", "id": uid, "text": GERMAN,
                          "source": "de", "target": "en"})
            collect_until_bounded(ws, "improved")
        else:
            ws.send_json({"type": "retranslate", "id": uid, "text": "Hello",
                          "source": "en"})
            collect_until(ws)
        ws.portal.call(asyncio.sleep, 0.05)
        ws.portal.call(gate.set)
        msgs = collect_until_bounded(ws, "translation_revised")
        while msgs[-1]["id"] != uid:
            msgs.append(revised(ws))
        assert msgs[-1]["texts"] == {}


def test_dialect_output_skips_the_declension_guard(client, monkeypatch):
    seen = []

    async def guard(text, source, target, model, ctx, candidate, address=None):
        seen.append(model)
        return candidate, False

    monkeypatch.setattr(srv, "enforce_agreement", guard)
    with client.websocket_connect("/ws") as ws:
        for flavor, expected in (("berlin", 0), ("", 2)):
            seen.clear()
            config(ws, draft_model="fast-draft", de_flavor=flavor, mode="en-de")
            say(ws, "Hello")
            assert revised(ws)["texts"] == {"de": WHOLE}
            assert len(seen) == expected


def test_the_main_model_is_warm_before_the_first_card(client, fake_ollama):
    with client.websocket_connect("/ws") as ws:
        config(ws)
        ws.portal.call(asyncio.sleep, 0.05)
    assert [b["model"] for b in fake_ollama.get("all", [])] == ["main-model"]


def test_closing_the_page_stops_a_waiting_second_pass(client, fake_ollama,
                                                      monkeypatch):
    monkeypatch.setattr(srv, "whisper_pending", 1)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        say(ws, GERMAN)
        collect_until(ws)
    monkeypatch.setattr(srv, "whisper_pending", 0)
    client.portal.call(asyncio.sleep, 0.1)
    assert second_calls(fake_ollama) == []


def test_local_second_passes_run_one_at_a_time(client, monkeypatch):
    running, peak = [], []

    async def slow(*a, **k):
        running.append(1)
        peak.append(len(running))
        await asyncio.sleep(0.1)
        running.pop()
        return "Better."

    monkeypatch.setattr(srv, "whisper_pending", 1)      # hold both back
    monkeypatch.setattr(srv, "translate_once", slow)
    with client.websocket_connect("/ws") as ws:
        config(ws, draft_model="fast-draft")
        for text in (GERMAN, "Wir kommen morgen wieder."):
            say(ws, text)
            collect_until(ws)
        monkeypatch.setattr(srv, "whisper_pending", 0)
        assert [revised(ws)["texts"] for _ in range(2)] == [
            {"en": "Better."}] * 2
    assert max(peak) == 1


def test_off_and_unknown_values_leave_the_old_behavior(client, fake_ollama):
    with client.websocket_connect("/ws") as ws:
        config(ws, second_pass="off")
        config(ws, second_pass="everything")
        say(ws, GERMAN)
        assert collect_until(ws)[-1]["refining"] is False


# -------------------------------------------------------- Claude, when allowed


def test_claude_reads_the_finished_card_when_chosen(client, stub_claude,
                                                    fake_ollama):
    with client.websocket_connect("/ws") as ws:
        config(ws, second_pass="claude")
        say(ws, GERMAN)
        done = collect_until(ws)[-1]
        assert (done["refining"], done["claude"]) == (True, False)
        assert revised(ws) == {"type": "translation_revised", "id": done["id"],
                               "texts": {"en": "Claude translation."},
                               "claude": True}
    assert [m[-1]["content"] for m in stub_claude.calls] == [GERMAN]
    assert second_calls(fake_ollama) == []


def test_without_permission_nothing_reaches_claude(client, stub_claude,
                                                   monkeypatch):
    monkeypatch.setattr(claude_api, "ready", lambda: False)
    monkeypatch.setattr(srv, "SWITCH_LAG_MS", -1)
    monkeypatch.setattr(srv, "SWITCH_AFTER", 1)
    with client.websocket_connect("/ws") as ws:
        config(ws, second_pass="claude", claude_when_slow=True,
               draft_model="fast-draft")
        speak(ws)
        msgs = collect_until_bounded(ws, "translation_revised")
        assert msgs[-1]["claude"] is False       # fell back to the local model
        assert not any(m["type"] == "engine" for m in msgs)
    assert stub_claude.calls == []


def test_late_cards_in_a_row_move_live_text_to_claude(
        client, stub_claude, stub_transcribe, monkeypatch, trace_file):
    monkeypatch.setattr(srv, "SWITCH_LAG_MS", -1)     # every card counts as late
    texts = ["Eins ist fertig.", "Zwei ist auch fertig.", "Drei ist jetzt da.",
             "Vier kommt danach."]
    stub_transcribe.queue = [{"text": t, "language": "de"} for t in texts]
    monkeypatch.setattr(srv, "MERGE_GAP_SEC", -1e9)
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        for n in range(3):
            speak(ws)
            assert collect_until(ws)[-1]["claude"] is False
            assert stub_claude.calls == []
        assert collect_until_bounded(ws, "engine")[-1]["claude"] is True
        speak(ws)
        msgs = collect_until(ws)
        assert msgs[-1]["claude"] is True and msgs[-1]["refining"] is False
        assert "Claude translation." in [m.get("text") for m in msgs]
        # Unticking the box brings live text home at once.
        config(ws, claude_when_slow=False)
        assert collect_until_bounded(ws, "engine")[-1]["claude"] is False
        say(ws, GERMAN)
        assert collect_until(ws)[-1]["claude"] is False
    assert [m[-1]["content"] for m in stub_claude.calls] == [texts[3]]


def test_one_quick_card_resets_the_count(client, stub_claude, stub_transcribe,
                                         monkeypatch):
    monkeypatch.setattr(srv, "MERGE_GAP_SEC", -1e9)
    texts = ["Eins ist fertig.", "Zwei ist auch fertig.", "Drei ist jetzt da.",
             "Vier kommt danach."]
    stub_transcribe.queue = [{"text": t, "language": "de"} for t in texts]
    seen = []
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        for limit in (-1, 1e9, -1, -1):
            monkeypatch.setattr(srv, "SWITCH_LAG_MS", limit)
            speak(ws)
            seen += collect_until(ws)
            ws.portal.call(asyncio.sleep, 0.05)
        say(ws, GERMAN)
        seen += collect_until(ws)
    assert not any(m["type"] == "engine" for m in seen)


def hang_streams(monkeypatch, for_sec=5.0):
    """An Ollama whose streamed answers never start."""
    async def chat(request):
        if json.loads(request.content).get("stream"):
            await asyncio.sleep(for_sec)
        return httpx.Response(200, text=json.dumps(
            {"message": {"content": "local"}, "done": True}))

    monkeypatch.setattr(srv, "ollama_client", lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(chat), base_url="http://ollama.test"))


def test_a_stalled_local_model_hands_this_card_to_claude(client, stub_claude,
                                                         monkeypatch):
    hang_streams(monkeypatch)
    monkeypatch.setattr(srv, "SWITCH_STALL_SEC", 0.05)
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        say(ws, GERMAN)
        msgs = collect_until_bounded(ws, "translation_done", seconds=3)
    assert msgs[-1]["claude"] is True
    assert [m["text"] for m in msgs if m["type"] == "translation_delta"] == [
        "Claude translation."]


def test_claude_does_not_repeat_its_own_answer(client, stub_claude, monkeypatch):
    hang_streams(monkeypatch)
    monkeypatch.setattr(srv, "SWITCH_STALL_SEC", 0.05)
    with client.websocket_connect("/ws") as ws:
        config(ws, second_pass="claude", claude_when_slow=True)
        say(ws, GERMAN)
        done = collect_until_bounded(ws, "translation_done", seconds=3)[-1]
    assert (done["claude"], done["refining"]) == (True, False)


def test_coming_home_by_hand_ends_the_probing(client, stub_claude, monkeypatch):
    hang_streams(monkeypatch)
    monkeypatch.setattr(srv, "SWITCH_STALL_SEC", 0.05)
    monkeypatch.setattr(srv, "PROBE_EVERY_SEC", 0.2)
    asked = []

    async def probe(model):
        asked.append(model)
        return False

    monkeypatch.setattr(srv, "local_is_quick", probe)
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        say(ws, GERMAN)
        collect_until_bounded(ws, "engine")
        config(ws, claude_when_slow=False)
        collect_until_bounded(ws, "engine")
        ws.portal.call(asyncio.sleep, 0.3)
    assert asked == []


def test_when_claude_fails_too_the_card_waits_for_the_local_model(
        client, stub_claude, monkeypatch):
    hang_streams(monkeypatch, for_sec=0.3)
    monkeypatch.setattr(srv, "SWITCH_STALL_SEC", 0.05)
    stub_claude.answer = None
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        for expected_calls in (1, 1):    # the second card does not ask again
            say(ws, GERMAN)
            msgs = collect_until_bounded(ws, "translation_done", seconds=3)
            assert msgs[-1]["claude"] is False
            assert "local" in [m.get("text") for m in msgs]
            assert len(stub_claude.calls) == expected_calls


async def test_the_stall_limit_ends_with_the_first_word(monkeypatch):
    """A long answer that is arriving must not be cut off."""
    async def body():
        for piece in ("one ", "two"):
            yield (json.dumps({"message": {"content": piece}}) + "\n").encode()
            await asyncio.sleep(0.2)

    monkeypatch.setattr(srv, "ollama_client", lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=body())),
        base_url="http://ollama.test"))
    assert await srv.stream_translation(
        FakeWS(), 1, "Eins zwei", "de", "en", "m", stall_sec=0.1) == "one two"


def test_live_text_comes_home_when_the_local_model_is_quick(
        client, stub_claude, monkeypatch):
    hang_streams(monkeypatch)
    monkeypatch.setattr(srv, "SWITCH_STALL_SEC", 0.05)
    monkeypatch.setattr(srv, "PROBE_EVERY_SEC", 0.05)
    answers = [False, True]
    asked = []

    async def probe(model):
        asked.append(model)
        return answers.pop(0)

    monkeypatch.setattr(srv, "local_is_quick", probe)
    with client.websocket_connect("/ws") as ws:
        config(ws, claude_when_slow=True)
        say(ws, GERMAN)
        assert collect_until_bounded(ws, "engine")[-1]["claude"] is True
        assert collect_until_bounded(ws, "engine")[-1]["claude"] is False
        ws.portal.call(asyncio.sleep, 0.15)
    assert asked == ["main-model", "main-model"]      # and then it stops asking


@pytest.mark.parametrize("loaded,expected,chats", [
    ([], True, 2), (["gemma4:26b"], True, 2), (["other:35b"], False, 0)])
async def test_the_probe_never_pushes_out_another_programs_model(
        fake_ollama, loaded, expected, chats):
    fake_ollama["loaded"] = loaded
    assert await srv.local_is_quick("gemma4:26b") is expected
    sent = fake_ollama.get("all", [])
    assert len(sent) == chats
    assert all(b["think"] is False and b["options"]["num_predict"] == 1
               for b in sent)


async def test_a_dead_ollama_is_not_quick(dead_ollama):
    assert await srv.local_is_quick("m") is False


# ------------------------------------------------------------- the Claude module


class FakeAnthropic:
    def __init__(self, reply):
        self.reply, self.sent, self.made = reply, [], 0
        self.beta = SimpleNamespace(messages=self)

    def AsyncAnthropic(self, **kw):
        self.made += 1
        return self

    async def create(self, **kw):
        self.sent.append(kw)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def reply(text="Hello", stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text=text)])


MESSAGES = [{"role": "system", "content": "Translate."},
            {"role": "user", "content": "Hallo"}]


@pytest.mark.parametrize("env,flag,expected", [
    (None, False, False), (None, True, True), ("1", False, True),
    ("0", True, False), ("", True, False)])
def test_claude_is_off_until_the_owner_says_yes(monkeypatch, tmp_path, env,
                                                flag, expected):
    if env is not None:
        monkeypatch.setenv("ALLKLARO_CLAUDE", env)
    if flag:
        claude_api.FLAG_PATH.touch()
    assert claude_api.enabled() is expected
    assert claude_api.ready() is False           # the package is missing here
    monkeypatch.setattr(claude_api, "anthropic", object())
    assert claude_api.ready() is expected


async def test_claude_gets_the_messages_and_one_client(monkeypatch):
    fake = FakeAnthropic(reply(" Hello "))
    monkeypatch.setattr(claude_api, "anthropic", fake)
    assert await claude_api.translate(MESSAGES) is None     # not turned on
    assert fake.sent == []
    monkeypatch.setenv("ALLKLARO_CLAUDE", "1")
    assert await claude_api.translate(MESSAGES) == "Hello"
    assert await claude_api.translate(MESSAGES) == "Hello"
    assert fake.made == 1
    assert fake.sent[0]["model"] == "claude-sonnet-5-6"
    assert fake.sent[0]["system"] == "Translate."
    assert fake.sent[0]["messages"] == [MESSAGES[1]]


@pytest.mark.parametrize("bad", [RuntimeError("offline"), reply(stop="refusal"),
                                 reply(stop="max_tokens"), reply("  ")])
async def test_any_claude_failure_is_none(monkeypatch, bad):
    monkeypatch.setenv("ALLKLARO_CLAUDE", "1")
    monkeypatch.setattr(claude_api, "anthropic", FakeAnthropic(bad))
    assert await claude_api.translate(MESSAGES) is None


# --------------------------------------------------------------------- the page


def test_the_page_learns_whether_claude_is_on(client, stub_claude, dead_ollama):
    assert client.get("/api/models").json()["claude"] is True


def test_the_measured_model_is_the_default_when_installed(client, monkeypatch):
    monkeypatch.delenv("ALLKLARO_MODEL", raising=False)
    body = client.get("/api/models").json()
    assert (body["default"], body["claude"]) == (srv.DEFAULT_MODEL, False)
    monkeypatch.setattr(srv, "PREFERRED_MODEL", "qwen2.5:7b-instruct")
    assert client.get("/api/models").json()["default"] == "qwen2.5:7b-instruct"
    monkeypatch.setenv("ALLKLARO_MODEL", "x")
    assert client.get("/api/models").json()["default"] == srv.DEFAULT_MODEL


@pytest.mark.parametrize("saved,default,expected", [
    ({"model": "gemma3:12b", "draft": "qwen2.5:7b-instruct"}, "gemma4:26b",
     {"model": "gemma4:26b", "draft": ""}),
    ({"model": "gemma3:12b", "draft": "", "secondPass": "local"}, "gemma4:26b",
     {"model": "gemma3:12b", "draft": ""}),
    ({"model": "gemma3:12b", "draft": ""}, "gemma3:12b",
     {"model": "gemma3:12b", "draft": ""})])
def test_the_first_load_starts_on_the_new_default_then_choices_stick(
        saved, default, expected):
    out = run_js(f"{extract('resolvePair')}\n{extract('startingPair')}",
                 "startingPair(i.saved, i.models, i.sizes, i.def)",
                 {"saved": saved, "models": MODELS + ["gemma4:26b"],
                  "sizes": {**SIZES, "gemma4:26b": 18e9}, "def": default})
    assert out == expected
