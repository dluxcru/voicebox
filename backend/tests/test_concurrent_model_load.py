"""
DLU-524: two model loads at once must not leave every later load on "meta".

transformers' ``init_empty_weights`` (used inside ``from_pretrained``) swaps
``torch.nn.Module.register_parameter`` for the whole process and restores the
function it saved on exit. It is not thread-safe. When two loads overlap in
threads (a background Whisper download-and-load plus a second /transcribe
request), the second load saves the first load's patch as "the original" and
restores it last. The patch then stays on for good, and every later
``from_pretrained`` builds empty meta tensors ("Tensor on device meta is not
on the expected device cpu!") until the service restarts.

``model_load_progress`` is the one context every backend loads inside, so it
holds a process-wide lock. This test forces the overlap that poisoned the
live service and checks that ``register_parameter`` is back to the original.

Run from the repo root: ``backend/venv/bin/python -m pytest backend/tests/test_concurrent_model_load.py``
"""

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import torch
from transformers.integrations.accelerate import init_empty_weights

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.backends import base  # noqa: E402


def test_overlapping_loads_do_not_leave_meta_init_patched(monkeypatch):
    monkeypatch.setattr(base, "get_task_manager", lambda: MagicMock())
    monkeypatch.setattr(base, "get_progress_manager", lambda: MagicMock())
    original = torch.nn.Module.register_parameter
    first_inside = threading.Event()
    second_inside = threading.Event()

    def first_load():
        with base.model_load_progress("whisper-small", is_cached=True):
            with init_empty_weights():
                first_inside.set()
                # Without the lock the second load enters here, inside ours.
                second_inside.wait(timeout=1)

    def second_load():
        first_inside.wait(timeout=5)
        with base.model_load_progress("whisper-small", is_cached=True):
            with init_empty_weights():
                second_inside.set()
                time.sleep(0.2)  # exit after the first load, as in the live failure

    threads = [threading.Thread(target=first_load), threading.Thread(target=second_load)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert torch.nn.Module.register_parameter is original, (
            "an overlapping load left init_empty_weights' patch installed"
        )
    finally:
        torch.nn.Module.register_parameter = original


def test_queued_loads_on_the_shared_backend_load_the_model_once(monkeypatch):
    """Each /transcribe poll during a download queues a load on the one shared
    Whisper backend. The loads that waited for the lock must find the model
    already loaded, not reload it and swap it under a running transcription."""
    import transformers
    from types import SimpleNamespace

    from backend.backends.pytorch_backend import PyTorchSTTBackend

    monkeypatch.setattr(base, "get_task_manager", lambda: MagicMock())
    monkeypatch.setattr(base, "get_progress_manager", lambda: MagicMock())
    loads = []

    def slow_model_load(name, **kwargs):
        loads.append(name)
        time.sleep(0.2)  # long enough for the other threads to queue
        return MagicMock()

    names = ("WhisperProcessor", "WhisperForConditionalGeneration")
    for cls in names:
        getattr(transformers, cls)  # resolve lazily first, as in test_hf_login_expired
    transformers = sys.modules["transformers"]
    monkeypatch.setattr(transformers, "WhisperProcessor", SimpleNamespace(from_pretrained=lambda n, **k: MagicMock()))
    monkeypatch.setattr(
        transformers, "WhisperForConditionalGeneration", SimpleNamespace(from_pretrained=slow_model_load)
    )

    backend = PyTorchSTTBackend("base")
    monkeypatch.setattr(backend, "_is_model_cached", lambda size: False)
    threads = [threading.Thread(target=backend._load_model_sync, args=("small",)) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert len(loads) == 1
