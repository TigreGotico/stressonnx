"""Which failures start the fallback chain, and the error classes themselves."""
import copy
import os
import pickle
import subprocess
import sys

import pytest

import stressonnx.download as download
from stressonnx import (
    MODEL_REGISTRY,
    ModelDownloadError,
    ModelLoadError,
    StressonnxError,
    UnknownModelError,
    UnsupportedLanguageError,
)
from stressonnx.backends._base import LazyModel
from stressonnx.backends.ruaccent import RuAccentStressor
from stressonnx.backends.simple import SimpleStressor
from stressonnx.pipeline import StressPipeline
from stressonnx.stressor import make_stressor


def _raise(exc):
    def _fn(*args, **kwargs):
        raise exc
    return _fn


@pytest.mark.parametrize("exc", [TypeError("bug"), ImportError("no tokenizers")])
def test_programming_error_in_download_propagates(monkeypatch, exc):
    monkeypatch.setattr(download, "hf_hub_download", _raise(exc))
    pipe = StressPipeline()
    with pytest.raises(type(exc)) as excinfo:
        pipe.stress("привет", "ru", fallback=True)
    assert not isinstance(excinfo.value, StressonnxError)
    assert pipe._failures == {}


@pytest.mark.parametrize("exc", [TypeError("bug"), ImportError("no tokenizers")])
def test_programming_error_in_load_propagates(monkeypatch, exc):
    monkeypatch.setattr(RuAccentStressor, "_load", _raise(exc))
    pipe = StressPipeline()
    with pytest.raises(type(exc)) as excinfo:
        pipe.stress("привет", "ru", model="ruaccent", fallback=True)
    assert excinfo.value is exc
    assert pipe._failures == {}


def test_corrupt_file_is_load_error_and_falls_back(monkeypatch, tmp_path):
    corrupt = tmp_path / "corrupt"
    corrupt.write_bytes(b"not a model file")
    monkeypatch.setattr(download, "hf_hub_download", lambda **kw: str(corrupt))

    def _empty_vocab(self):
        self._vocab = {}
    monkeypatch.setattr(SimpleStressor, "_load", _empty_vocab)

    backend = make_stressor(model="silero", lang="uk")
    with pytest.raises(ModelLoadError) as excinfo:
        backend._ensure_loaded()
    assert excinfo.value.model_id == "silero"
    assert excinfo.value.__cause__ is not None

    pipe = StressPipeline()
    assert isinstance(pipe.stress("мама", "uk", fallback=True), str)
    assert pipe._singletons[("uk", "simple")]._loaded
    assert isinstance(pipe._failures[("uk", "silero")].error, ModelLoadError)


def test_dead_network_is_download_error(tmp_path):
    # A refused port fails at once; the hub's backoff sleeps are skipped.
    script = (
        "import huggingface_hub.utils._http as h\n"
        "h.time.sleep = lambda s: None\n"
        "from stressonnx import ModelDownloadError\n"
        "from stressonnx.stressor import make_stressor\n"
        "try:\n"
        "    make_stressor(model='silero', lang='ru')._ensure_loaded()\n"
        "except ModelDownloadError as e:\n"
        "    print('OK', e.model_id, type(e.__cause__).__name__)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    env.update(HF_ENDPOINT="http://127.0.0.1:9", HF_HOME=str(tmp_path))
    out = subprocess.run([sys.executable, "-c", script], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.startswith("OK silero "), out.stderr


@pytest.mark.parametrize("key", sorted(MODEL_REGISTRY))
def test_error_names_registry_key(monkeypatch, key):
    monkeypatch.setattr(download, "hf_hub_download", _raise(OSError("offline")))
    lang = sorted(MODEL_REGISTRY[key].langs)[0]
    backend = make_stressor(model=key, lang=lang)
    if isinstance(backend, SimpleStressor) and backend._hf_lang is None:
        lang = next(lg for lg in sorted(MODEL_REGISTRY[key].langs)
                    if SimpleStressor(lg)._hf_lang is not None)
        backend = make_stressor(model=key, lang=lang)
    with pytest.raises(ModelDownloadError) as excinfo:
        backend._ensure_loaded()
    assert excinfo.value.model_id == key
    assert repr(key) in str(excinfo.value)


_ERRORS = [
    StressonnxError("base"),
    UnsupportedLanguageError("xx", ["ru", "kk"], model="silero"),
    UnknownModelError("nope", ["silero", "simple"]),
    ModelDownloadError("silero", "ru_silero/a.onnx", OSError("down"), repo_id="org/repo"),
    ModelLoadError("simple", ValueError("bad json")),
]


@pytest.mark.parametrize("err", _ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("roundtrip", [
    lambda e: pickle.loads(pickle.dumps(e)), copy.copy, copy.deepcopy,
], ids=["pickle", "copy", "deepcopy"])
def test_error_roundtrip(err, roundtrip):
    out = roundtrip(err)
    assert type(out) is type(err)
    assert str(out) == str(err)
    for attr in ("lang", "model", "supported", "model_id", "hf_path", "repo_id"):
        if hasattr(err, attr):
            assert getattr(out, attr) == getattr(err, attr)
    if hasattr(err, "cause"):
        assert type(out.cause) is type(err.cause) and str(out.cause) == str(err.cause)


class _BareExceptionTokenizer:
    """tokenizers 0.x: ``from_file`` on a bad file raises a bare ``Exception``."""

    @staticmethod
    def from_file(path):
        raise Exception("expected value at line 1 column 1")


@pytest.mark.parametrize("version", ["0.23.3", "1.0.0"])
def test_bad_tokenizer_file_is_load_error(monkeypatch, tmp_path, version):
    import tokenizers

    from stressonnx.backends import ruaccent
    path = tmp_path / "tokenizer.json"
    path.write_text('{"model": {"type": "WordPiece", "vocab": {}}}')
    monkeypatch.setattr(tokenizers, "Tokenizer", _BareExceptionTokenizer)
    monkeypatch.setattr(ruaccent, "version", lambda name: version)

    class _Model(LazyModel):
        _model_id = "ruaccent"

        def _load(self):
            ruaccent._Tokenizer(str(path))

    with pytest.raises(ModelLoadError) as excinfo:
        _Model()._ensure_loaded()
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_missing_json_key_is_load_error(tmp_path):
    from stressonnx.backends import ruaccent
    path = tmp_path / "tokenizer.json"
    path.write_text("{}")

    class _Model(LazyModel):
        _model_id = "ruaccent"

        def _load(self):
            ruaccent._Tokenizer(str(path))

    with pytest.raises(ModelLoadError) as excinfo:
        _Model()._ensure_loaded()
    assert isinstance(excinfo.value.__cause__, KeyError)


@pytest.mark.parametrize("fill, precision, expected", [
    (None, "fp32", "ruaccent"),
    (None, "int8", "ruaccent-int8"),
    ("silero", "fp32", "ruaccent-silero"),
    ("silero", "int8", "ruaccent-silero-int8"),
])
def test_direct_ruaccent_keeps_derived_id(fill, precision, expected):
    assert RuAccentStressor(fill=fill, precision=precision)._model_id == expected
