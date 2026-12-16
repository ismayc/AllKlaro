"""The pause default is 400 ms, and an old save of the old default does not
pin a device to 700.

Settings saves always wrote the slider value, moved or not, so every device
that had ever saved anything holds pause "700". Restoring that blindly would
keep the old default everywhere the new one matters. This runs the page's own
restore rule in node, and checks the defaults the page and the replay tool
start from.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
HTML = (ROOT / "static" / "index.html").read_text()
JS = (ROOT / "static" / "app.js").read_text()


def restore_rule() -> str:
    start = JS.index("const OLD_PAUSE_DEFAULT")
    end = JS.index("}", JS.index("function savedPause", start)) + 1
    return JS[start:end]


@pytest.mark.parametrize("saved, kept", [
    ({}, None),                                   # never saved: new default
    ({"pause": "700"}, None),                     # old save of the old default
    ({"pause": "900"}, "900"),                    # old save the user moved
    ({"pause": "700", "pauseSet": True}, "700"),  # chosen after this change
    ({"pause": "400", "pauseSet": False}, None),  # saved, never touched
])
def test_restore_keeps_only_a_chosen_pause(saved, kept):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    out = subprocess.run(
        ["node", "-e", restore_rule()
         + f"\nconsole.log(JSON.stringify(savedPause({json.dumps(saved)})));"],
        capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == kept


def test_the_slider_and_its_label_start_at_400():
    assert re.search(r'id="pause"[^>]*value="400"', HTML)
    assert '<span id="pauseVal">400</span>' in HTML


def test_moving_the_slider_marks_the_pause_as_chosen():
    assert "pauseSet: pauseChosen" in JS
    handler = JS[JS.index("pauseSlider.onchange"):]
    assert handler.index("pauseChosen = true") < handler.index("saveSettings()")


def test_replay_uses_the_page_default():
    src = (ROOT / "tools" / "replay.py").read_text()
    assert re.search(r'"--pause-ms", type=int, default=400\)', src)
