"""Lazy model loading and the mark-offset interface of every backend."""
import threading

from stressonnx.errors import ModelDownloadError, ModelLoadError
from stressonnx.notation import composed, drop_marked_words, in_form_of, render_marks


class LazyModel:
    """Loads the model on first use; a subclass sets ``_model_id`` and defines ``_load``."""

    _model_id: str

    def __init__(self, cache_dir: str | None = None) -> None:
        self._cache_dir = cache_dir
        self._loaded = False
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        # Any failure on files already on disk becomes ModelLoadError, so the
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
            except Exception as exc:
                raise ModelLoadError(self._model_id, exc) from exc
            self._loaded = True


class MarkingModel(LazyModel):
    """A model that gives stress marks as offsets; a subclass defines ``_composed_mark_offsets`` on NFC text."""

    def __call__(self, sentence: str) -> str:
        return self.render(sentence, *self.mark_offsets(sentence))

    def mark_offsets(self, text: str) -> tuple[list, list]:
        """Offsets in *text* of the stressed characters and of each е that becomes ё."""
        nfc, origin = composed(text)
        marks, yo = self._composed_mark_offsets(nfc)
        return (drop_marked_words(text, [origin[o] for o in marks]),
                drop_marked_words(text, [origin[o] for o in yo]))

    def render(self, text: str, marks: list, yo: list) -> str:
        """*text* with the marks and ё of :meth:`mark_offsets`."""
        return in_form_of(text, render_marks(text, marks, yo))
