"""How the command line tool leaves the process.

Streaming a parquet dataset from the Hugging Face Hub leaves the
interpreter unable to finalize. On Python 3.14 shutdown hangs
indefinitely; on 3.12 it aborts in ``PyGILState_Release`` from a
thread with no Python frame. It occurs without any dnndatasets
code, for a gated dataset and an ungated one alike.

The cause is in PyArrow: the destructors for ``PyBuffer`` and
``NumPyBuffer`` are not protected against running during interpreter
finalization (apache/arrow#49942, reported with this exact signature
as apache/arrow#45214). Being a native destructor is why no Python
thread, ``atexit`` handler or generator close makes any difference:
with tqdm's monitor disabled the main thread is the only one left and
shutdown still hangs, and every ``atexit`` handler runs before it
does.

huggingface/datasets#7467 tracks the same hang. Its stopgap
(huggingface/datasets#8176) collects the parquet fragment for
``pyarrow <= 24.0.0``; the hang persists with datasets 5.0.1 under
both pyarrow 24.0.0 and 25.0.1.

A download has written everything it is going to write by then, so the
command line tool runs the ``atexit`` handlers itself and leaves
without finalizing. Running them first keeps the cleanup they do,
including the Hugging Face cache locks, from being skipped.
"""

import atexit
import os
import sys


def leave(status: int) -> None:
    """End the process with ``status`` without native finalization.

    ``atexit._run_exitfuncs`` is private, and is used because there is
    no public way to run the handlers without also entering the
    shutdown that does not complete.
    """
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
