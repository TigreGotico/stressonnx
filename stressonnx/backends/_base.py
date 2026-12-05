"""Lazy model loading and the mark-offset rendering that most backends share."""
import threading

from stressonnx.errors import ModelDownloadError, ModelLoadError
from stressonnx.notation import composed, in_form_of, render_marks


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
    """A model whose ``_composed_mark_offsets`` gives ``(marks, yo)`` offsets into NFC text."""

    def __call__(self, sentence: str) -> str:
        marks, yo = self.mark_offsets(sentence)
        return in_form_of(sentence, render_marks(sentence, marks, yo))

    def mark_offsets(self, text: str) -> tuple[list, list]:
        """Offsets into *text* of stressed characters and е→ё substitutions.

        The work happens on the NFC form of *text*; each offset points at
        the base character in *text* itself.
        """
        nfc, origin = composed(text)
        marks, yo = self._composed_mark_offsets(nfc)
        return [origin[o] for o in marks], [origin[o] for o in yo]
