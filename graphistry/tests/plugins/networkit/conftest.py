"""Keep NetworKit plugin tests bounded and deterministic across CI runners."""

import pytest


@pytest.fixture(autouse=True)
def _single_thread_networkit():
    try:
        import networkit as nk
    except ImportError:
        yield
        return

    previous_threads = nk.getMaxNumberOfThreads()
    nk.setNumberOfThreads(1)
    try:
        yield
    finally:
        nk.setNumberOfThreads(previous_threads)
