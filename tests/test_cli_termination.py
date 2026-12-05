"""Tests for how the command line tool leaves the process.

Once the Hugging Face stack is loaded, interpreter finalization does
not complete: on Python 3.14 shutdown hangs, and on 3.12 it aborts in
``PyGILState_Release``, for gated and ungated datasets alike. The
failure occurs after every ``atexit`` handler has run, in native
finalization, and does not depend on a Python thread.

The command line tool therefore runs the ``atexit`` handlers itself,
flushes its output and leaves without finalizing, so the cleanup those
handlers do, such as releasing the Hugging Face cache locks, still
happens.

``main`` returns the status of a command that succeeds, and the
console entry point leaves with it. A command that fails raises, and
the console entry point reports it as a one-line message and status
1, with the traceback available on request; those tests are in
test_strict_no_catching.py.
"""

import atexit
import sys

import pytest

from dnndatasets.cli.termination import leave


class _Left(Exception):
    """Stands in for os._exit, which does not return."""


@pytest.fixture
def departure(monkeypatch):
    """Record the order of shutdown steps; perform none of them."""
    steps = []

    def _fake_exit(status):
        """Record the exit status and raise in place of leaving."""
        steps.append(("left", status))
        raise _Left

    monkeypatch.setattr(
        atexit, "_run_exitfuncs", lambda: steps.append("atexit")
    )
    monkeypatch.setattr(sys.stdout, "flush", lambda: steps.append("flush"))
    monkeypatch.setattr("os._exit", _fake_exit)
    return steps


def test_the_process_is_left_with_the_given_status(departure):
    """The process is left with the status it is given, after the
    registered atexit handlers, such as the cache lock cleanup, have
    run and standard output has been flushed."""
    with pytest.raises(_Left):
        leave(3)

    assert ("left", 3) in departure
    assert departure.index("atexit") < departure.index(("left", 3))
    assert departure.index("flush") < departure.index(("left", 3))


def test_the_console_entry_point_passes_the_status_on(monkeypatch):
    """The console entry point leaves with the status main returns."""
    from dnndatasets.cli import main as cli

    left_with = []
    monkeypatch.setattr(cli, "main", lambda: 2)
    monkeypatch.setattr(cli, "leave", left_with.append)
    # run installs a failure hook; restored after the test.
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)

    cli.run()

    assert left_with == [2]


def test_a_command_that_succeeds_still_answers_its_own_status(
    monkeypatch,
):
    """``main`` returns the status of a command that succeeds."""
    from dnndatasets.cli import main as cli

    monkeypatch.setattr(sys, "argv", ["dnndatasets", "list"])
    monkeypatch.setattr(cli, "cmd_list", lambda args: 0)

    assert cli.main() == 0
