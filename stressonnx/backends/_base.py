"""Lazy model loading and the mark-offset interface of every backend."""
import os
import threading
import zlib

import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as _ort_state

from stressonnx.errors import ModelDownloadError, ModelLoadError
from stressonnx.notation import composed, drop_marked_words, in_form_of, render_marks

# Failures of files on disk.  ImportError, TypeError and other programming
# errors are not in this list: they must not start the fallback chain.
LOAD_FAILURES = (
    OSError,  # unreadable file, bad gzip
    EOFError,  # truncated gzip
    MemoryError,  # transient: heals after the retry delay
    ValueError,  # bad JSON, bad UTF-8
    KeyError,  # valid JSON without a needed key
    zlib.error,
    _ort_state.InvalidProtobuf,
    _ort_state.InvalidGraph,
    _ort_state.Fail,
    _ort_state.NoSuchFile,
    _ort_state.RuntimeException,
    _ort_state.InvalidArgument,
)


def onnx_session(path: str, intra_threads: int | None = None, inter_threads: int | None = None,
                 sequential: bool = False):
    """CPU session for the ONNX file *path*.

    The thread arguments are the limits of one backend; ``None`` leaves the
    onnxruntime default.  The environment variable ``STRESSONNX_ORT_THREADS``
    sets the intra-op threads of every session and wins over the arguments.
    """
    from_env = os.environ.get("STRESSONNX_ORT_THREADS")
    if from_env:
        intra_threads = int(from_env)
    opts = None
    if intra_threads is not None or inter_threads is not None or sequential:
        opts = ort.SessionOptions()
        if sequential:
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if intra_threads is not None:
            opts.intra_op_num_threads = intra_threads
        if inter_threads is not None:
            opts.inter_op_num_threads = inter_threads
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


def tokenizer_from_file(path: str):
    """``tokenizers.Tokenizer.from_file``; a bad file raises :class:`ValueError`.

    tokenizers 0.x raises a bare ``Exception`` on a bad file.
    """
    from tokenizers import Tokenizer
    try:
        return Tokenizer.from_file(path)
    except Exception as exc:
        raise ValueError(f"cannot read tokenizer {path!r}: {exc}") from exc


class LazyModel:
    """Loads the model on first use; a subclass sets ``_model_id`` (the registry key) and defines ``_load``."""

    _model_id: str

    def __init__(self, cache_dir: str | None = None) -> None:
        self._cache_dir = cache_dir
        self._loaded = False
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        # A failure on files already on disk becomes ModelLoadError, so the
        # fallback chain engages on a corrupt cache too.
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            try:
                self._load()
            except (ModelDownloadError, ModelLoadError):
                raise
            except LOAD_FAILURES as exc:
                raise ModelLoadError(self._model_id, exc) from exc
            self._loaded = True


class MarkingModel(LazyModel):
    """A model that gives stress marks as offsets; a subclass defines ``_composed_mark_offsets`` on NFC text."""

    def __call__(self, sentence: str) -> str:
        return self.render(sentence, *self.mark_offsets(sentence))

    def mark_offsets(self, text: str) -> tuple[dict, list]:
        """Offsets in *text* of the stressed characters, each mapped to its
        :data:`~stressonnx.StressSource`, and of each е that becomes ё."""
        nfc, origin = composed(text)
        marks, yo = self._composed_mark_offsets(nfc)
        sources = {origin[o]: source for o, source in marks.items()}
        return ({o: sources[o] for o in drop_marked_words(text, list(sources))},
                drop_marked_words(text, [origin[o] for o in yo]))

    def render(self, text: str, marks: dict, yo: list) -> str:
        """*text* with the marks and ё of :meth:`mark_offsets`."""
        return in_form_of(text, render_marks(text, marks, yo))
