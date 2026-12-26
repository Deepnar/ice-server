"""The coding tasks themselves (tests/coding): each check accepts a right solution and refuses one written without the history, and no task gives its answer away."""
import re
import shutil

import pytest

from tests.coding import run
from tests.coding.sessions import EARLIER
from tests.coding.tasks import TASKS, passes


def solved(folder, task, code):
    shutil.copytree(run.PROJECT, folder)
    file = folder / "larder" / task.file
    text = file.read_text()
    if task.replace:
        name = re.match(r"def (\w+)", code).group(1)
        text = re.sub(rf"def {name}\(.*?(?=\ndef |\Z)", "", text, flags=re.S)
    file.write_text(text + "\n\n" + code)
    return folder


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_the_check_tells_right_from_plain(task, tmp_path):
    assert passes(solved(tmp_path / "right", task, task.right), task)
    shutil.copytree(run.PROJECT, tmp_path / "untouched")
    assert not passes(tmp_path / "untouched", task)
    assert bool(task.plain) == (task.needs != "nothing")
    if task.plain:
        assert not passes(solved(tmp_path / "plain", task, task.plain), task)


def test_the_sessions_hold_what_the_tasks_need():
    said = " ".join(a for p, _, _, a in EARLIER if p == "larder")
    for part in ("multiple of 5 cents", "K26-001", "30 more days", "semicolons", "never \"free\"", "13 digits", "month first", "Total: 12", "6x oat milk"):
        assert part in said
        assert not any(part in t.ask for t in TASKS)
