"""stressonnx: word stress for many languages on onnxruntime and numpy, with no torch.

``ru`` also needs ``tokenizers``. Every backend writes U+0301 after the
stressed vowel. The models and their languages are in ``docs/models.md``.
"""
from stressonnx._common import SCRIPT_VOWELS
from stressonnx.errors import (
    StressonnxError,
    UnsupportedLanguageError,
    UnknownModelError,
    ModelDownloadError,
    ModelLoadError,
)
from stressonnx.langs import ALL_LANGS, resolve_lang
from stressonnx.notation import has_stress_mark, to_plus_notation
from stressonnx.pipeline import (
    FALLBACK_PRIORITY,
    StressPipeline,
    StressResult,
    StressedWord,
    StressSource,
)
from stressonnx.pipeline import DEFAULT_PIPELINE as _PIPELINE
from stressonnx.registry import DEFAULT_MODEL, MODEL_REGISTRY, lang_to_script


def stress(
    text: str,
    lang: str,
    model: str | None = None,
    notation: str = "diacritic",
    fallback: bool = False,
    prefer: str | None = None,
) -> str:
    """Insert stress marks into *text*, on the shared :data:`stressonnx.pipeline.DEFAULT_PIPELINE`.

    - ``lang``: BCP-47 tag (``"ru"``, ``"uk"``, ``"az-Latn"`` …).
    - ``model``: a key of :data:`MODEL_REGISTRY` (see ``docs/models.md``);
      default: the default model for *lang*.
    - ``prefer``: ``"best"``, ``"fast"`` or ``"smallest"`` instead of
      ``model``; both together raise :class:`ValueError`.
    - ``notation``: ``"diacritic"`` (U+0301 after the vowel) or ``"plus"``.
    - ``fallback``: on :class:`ModelDownloadError` or
      :class:`ModelLoadError`, try the next model of :data:`FALLBACK_PRIORITY`.

        >>> stress("старинный замок стоит на горе", "ru")
        'стари́нный за́мок сто́ит на горе́'
    """
    return _PIPELINE.stress(text, lang, model=model, notation=notation,
                            fallback=fallback, prefer=prefer)


def stress_batch(
    texts,
    lang: str,
    model: str | None = None,
    notation: str = "diacritic",
    fallback: bool = False,
    prefer: str | None = None,
) -> list:
    """Stress each text of *texts* (see :meth:`StressPipeline.stress_batch`)."""
    return _PIPELINE.stress_batch(texts, lang, model=model, notation=notation,
                                  fallback=fallback, prefer=prefer)


def analyze(
    text: str,
    lang: str,
    model: str | None = None,
    fallback: bool = False,
    prefer: str | None = None,
) -> StressResult:
    """Per-word stress offsets into *text* (see :meth:`StressPipeline.analyze`).

        >>> r = analyze("замок стоит", "ru")
        >>> [(w.text, w.stressed_index) for w in r.words]
        [('замок', 1), ('стоит', 2)]
        >>> r.marked
        'за́мок сто́ит'
    """
    return _PIPELINE.analyze(text, lang, model=model, fallback=fallback, prefer=prefer)


def warm_up(lang: str, model: str | None = None, prefer: str | None = None) -> None:
    """Download and load the model for *lang* ahead of the first request.

    Call once at service startup so no synthesis request ever blocks on a
    model download (the ``ru`` default is ≈550 MB cold).
    """
    _PIPELINE.warm_up(lang, model, prefer)


__all__ = [
    "stress",
    "stress_batch",
    "analyze",
    "warm_up",
    "StressPipeline",
    "StressResult",
    "StressedWord",
    "StressSource",
    "StressonnxError",
    "UnsupportedLanguageError",
    "UnknownModelError",
    "ModelDownloadError",
    "ModelLoadError",
    "MODEL_REGISTRY",
    "DEFAULT_MODEL",
    "ALL_LANGS",
    "FALLBACK_PRIORITY",
    "SCRIPT_VOWELS",
    "lang_to_script",
    "resolve_lang",
    "to_plus_notation",
    "has_stress_mark",
]
