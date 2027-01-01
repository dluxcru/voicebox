"""
DLU-509: an expired Hugging Face login token must not break downloaded models.

An online load sends the stored token. An expired token gets HTTP 401, and
transformers reports that as "not a valid model identifier", so every
transcription failed even though the models were on disk. These tests pin:

- a downloaded Whisper model loads with ``local_files_only=True`` (no request,
  so the token is never sent);
- a model that is not downloaded still loads online;
- a cached model with a missing non-weight file falls back to the online load;
- a 401 with a stored token is reported as a rejected login, not a missing model.

Run from the repo root: ``backend/venv/bin/python -m pytest backend/tests/test_hf_login_expired.py``
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.backends import base  # noqa: E402
from backend.backends.pytorch_backend import PyTorchSTTBackend  # noqa: E402


class _Fake401(Exception):
    response = SimpleNamespace(status_code=401)


def _rewrapped_401() -> OSError:
    """The shape transformers raises: OSError whose __cause__ carries the 401."""
    try:
        try:
            raise _Fake401("401 Client Error")
        except _Fake401 as e:
            raise OSError("openai/whisper-base is not a valid model identifier") from e
    except OSError as e:
        return e


@pytest.fixture
def whisper_calls(monkeypatch):
    """Record the kwargs of each Whisper from_pretrained call."""
    import transformers

    calls = []
    fail_local = {"on": False}

    def fake_loader(name, **kwargs):
        calls.append(kwargs)
        if fail_local["on"] and kwargs.get("local_files_only"):
            raise OSError("preprocessor_config.json missing from cache")
        return MagicMock()

    names = ("WhisperProcessor", "WhisperForConditionalGeneration")
    # transformers resolves these lazily, and the first resolve replaces the
    # module in sys.modules. Resolve both, then patch the module now there.
    for cls in names:
        getattr(transformers, cls)
    transformers = sys.modules["transformers"]
    for cls in names:
        monkeypatch.setattr(transformers, cls, SimpleNamespace(from_pretrained=fake_loader))
    return calls, fail_local


def _backend(monkeypatch, cached: bool) -> PyTorchSTTBackend:
    backend = PyTorchSTTBackend("base")
    monkeypatch.setattr(backend, "_is_model_cached", lambda size: cached)
    return backend


def test_downloaded_model_never_goes_online(monkeypatch, whisper_calls):
    calls, _ = whisper_calls
    _backend(monkeypatch, cached=True)._load_model_sync("base")
    assert calls == [{"local_files_only": True}, {"local_files_only": True}]


def test_missing_model_still_downloads(monkeypatch, whisper_calls):
    calls, _ = whisper_calls
    _backend(monkeypatch, cached=False)._load_model_sync("base")
    assert calls == [{"local_files_only": False}, {"local_files_only": False}]


def test_partial_cache_falls_back_online(monkeypatch, whisper_calls):
    calls, fail_local = whisper_calls
    fail_local["on"] = True
    backend = _backend(monkeypatch, cached=True)
    backend._load_model_sync("base")
    assert calls[-2:] == [{}, {}]
    assert backend.model is not None


def test_401_with_token_blames_the_login(monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_expired")
    err = base.hf_login_rejected_error(_rewrapped_401())
    assert err is not None and "login token" in str(err)


def test_401_without_token_is_left_alone(monkeypatch):
    # Hugging Face also answers 401 for a repo that does not exist.
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    assert base.hf_login_rejected_error(_rewrapped_401()) is None


def test_other_errors_are_left_alone(monkeypatch):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_expired")
    assert base.hf_login_rejected_error(OSError("disk full")) is None


def test_load_progress_reports_the_login_error(monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_expired")
    task_manager = MagicMock()
    monkeypatch.setattr(base, "get_task_manager", lambda: task_manager)
    monkeypatch.setattr(base, "get_progress_manager", lambda: MagicMock())

    with pytest.raises(RuntimeError, match="login token"):
        with base.model_load_progress("whisper-tiny", is_cached=False):
            raise _rewrapped_401()
    assert "login token" in task_manager.error_download.call_args.args[1]


# DLU-522: qwen_tts does not pass local_files_only to its processor and
# speech-tokenizer loads, so a cached model must be loaded from its local
# snapshot directory, or an expired token fails the load.

def _fake_snapshot(monkeypatch, result):
    import huggingface_hub

    def fake(repo_id, cache_dir=None, local_files_only=False):
        assert local_files_only, "must never download while resolving the cache"
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)


def test_cached_model_loads_from_local_dir(monkeypatch):
    from backend.backends.base import load_from_cache_first

    _fake_snapshot(monkeypatch, "/cache/snap")
    calls = []
    assert load_from_cache_first("Qwen/x", True, lambda p: calls.append(p) or "m") == "m"
    assert calls == ["/cache/snap"]


def test_uncached_model_loads_by_repo_id(monkeypatch):
    from backend.backends.base import load_from_cache_first

    _fake_snapshot(monkeypatch, AssertionError("not called"))
    calls = []
    load_from_cache_first("Qwen/x", False, calls.append)
    assert calls == ["Qwen/x"]


def test_missing_snapshot_falls_back_online(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError
    from backend.backends.base import load_from_cache_first

    _fake_snapshot(monkeypatch, LocalEntryNotFoundError("gone"))
    calls = []
    load_from_cache_first("Qwen/x", True, calls.append)
    assert calls == ["Qwen/x"]


def test_incomplete_local_dir_falls_back_online(monkeypatch):
    from backend.backends.base import load_from_cache_first

    _fake_snapshot(monkeypatch, "/cache/snap")
    calls = []

    def load(path):
        calls.append(path)
        if path == "/cache/snap":
            raise OSError("speech_tokenizer/config.json missing")
        return "m"

    assert load_from_cache_first("Qwen/x", True, load) == "m"
    assert calls == ["/cache/snap", "Qwen/x"]


# DLU-523: third-party loaders (zipvoice, tada) hardcode repo ids, so the only
# fix that covers them is to stop sending the stored login at all.

def test_backend_import_disables_the_stored_login():
    from huggingface_hub import constants

    assert constants.HF_HUB_DISABLE_IMPLICIT_TOKEN is True


def test_401_is_not_blamed_on_a_login_that_is_not_sent(monkeypatch):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_expired")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    assert base.hf_login_rejected_error(_rewrapped_401()) is None
