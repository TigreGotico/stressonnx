"""stressonnx: word stress for many languages on onnxruntime and numpy, with no torch.

``ru`` also needs ``tokenizers``. Every backend writes U+0301 after the
stressed vowel. The models and their languages are in ``docs/models.md``.
"""
from stressonnx.errors import (
    StressonnxError,
    UnsupportedLanguageError,
    UnknownModelError,
    ModelDownloadError,
    ModelLoadError,
)
from stressonnx.registry import (
    MODEL_REGISTRY,
    DEFAULT_MODEL,
    RUACCENT_LANGS,
    SILERO_LANGS,
    SIMPLE_LANGS,
    STRESSRNN_LANGS,
    UK_ACCENTOR_LANGS,
    ALL_LANGS,
    LANG_SCRIPT,
    ModelEntry,
    Script,
    StressNotation,
    StressorBackend,
    lang_to_script,
)
from stressonnx._common import SCRIPT_VOWELS
from stressonnx.langs import resolve_lang
from stressonnx.notation import STRESS_TOKEN, has_stress_mark, to_plus_notation
from stressonnx.backends import (
    KubatabaStressor,
    SileroStressor,
    SimpleStressor,
    RuAccentStressor,
    StressRnnStressor,
    UkAccentorStressor,
)
from stressonnx.stressor import make_stressor
from stressonnx.pipeline import (
    DEFAULT_PIPELINE,
    FALLBACK_PRIORITY,
    StressPipeline,
    StressResult,
    StressedWord,
)

def stress(
    text: str,
    lang: str,
    model: str | None = None,
    notation: str = "diacritic",
    fallback: bool = False,
    prefer: str | None = None,
) -> str:
    """Insert stress marks into *text*, on the shared :data:`DEFAULT_PIPELINE`.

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
    return DEFAULT_PIPELINE.stress(text, lang, model=model, notation=notation,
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
    return DEFAULT_PIPELINE.stress_batch(texts, lang, model=model, notation=notation,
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
        >>> r.text
        'за́мок сто́ит'
    """
    return DEFAULT_PIPELINE.analyze(text, lang, model=model, fallback=fallback, prefer=prefer)


def warm_up(lang: str, model: str | None = None) -> None:
    """Download and load the model for *lang* ahead of the first request.

    Call once at service startup so no synthesis request ever blocks on a
    model download (the ``ru`` default is ≈550 MB cold).
    """
    DEFAULT_PIPELINE.warm_up(lang, model)


__all__ = [
    "stress",
    "stress_batch",
    "analyze",
    "warm_up",
    "StressPipeline",
    "StressResult",
    "StressedWord",
    "to_plus_notation",
    "has_stress_mark",
    "StressonnxError",
    "UnsupportedLanguageError",
    "UnknownModelError",
    "ModelDownloadError",
    "ModelLoadError",
    "FALLBACK_PRIORITY",
    "DEFAULT_PIPELINE",
    "SileroStressor",
    "SimpleStressor",
    "RuAccentStressor",
    "StressRnnStressor",
    "KubatabaStressor",
    "UkAccentorStressor",
    "make_stressor",
    "MODEL_REGISTRY",
    "DEFAULT_MODEL",
    "RUACCENT_LANGS",
    "SILERO_LANGS",
    "SIMPLE_LANGS",
    "STRESSRNN_LANGS",
    "UK_ACCENTOR_LANGS",
    "ALL_LANGS",
    "STRESS_TOKEN",
    "ModelEntry",
    "Script",
    "StressNotation",
    "StressorBackend",
    "LANG_SCRIPT",
    "lang_to_script",
    "resolve_lang",
    "SCRIPT_VOWELS",
]
