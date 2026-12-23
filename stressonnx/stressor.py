"""make_stressor: the model-aware backend factory."""
from stressonnx.backends import (
    KubatabaStressor,
    RuAccentStressor,
    SileroStressor,
    SimpleStressor,
    StressRnnStressor,
    UkAccentorStressor,
)
from stressonnx.registry import DEFAULT_MODEL, MODEL_REGISTRY
from stressonnx.errors import UnknownModelError, UnsupportedLanguageError
from stressonnx.langs import resolve_lang


def make_stressor(
    model: str | None = None,
    lang: str | None = None,
    cache_dir: str | None = None,
):
    """Return the backend for *model* and *lang*, a callable ``(str) -> str``.

    *model* is a key of :data:`MODEL_REGISTRY`; ``None`` takes the default
    model of *lang*.  *lang* is required when *model* is ``None`` or serves
    more than one language.  Raises :class:`UnknownModelError`,
    :class:`UnsupportedLanguageError` (both also :class:`ValueError`), or
    :class:`ValueError` when neither argument fixes the language.
    """
    if lang is not None:
        lang = resolve_lang(lang)

    if model is None:
        if lang is None:
            raise ValueError("At least one of 'model' or 'lang' must be provided.")
        model = DEFAULT_MODEL.get(lang)
        if model is None:
            raise UnsupportedLanguageError(lang, DEFAULT_MODEL)

    entry = MODEL_REGISTRY.get(model)
    if entry is None:
        raise UnknownModelError(model, MODEL_REGISTRY)

    if lang is not None and lang not in entry.langs:
        raise UnsupportedLanguageError(lang, entry.langs, model=model)
    if lang is None and len(entry.langs) > 1:
        raise ValueError(
            f"Model {model!r} supports multiple languages "
            f"({sorted(entry.langs)}); 'lang' must be specified."
        )

    if entry.family == "ruaccent":
        return RuAccentStressor(cache_dir=cache_dir, omograph=entry.variant, fill=entry.fill,
                                precision=entry.precision, model_id=model)
    if entry.family == "silero":
        return SileroStressor(lang=lang, cache_dir=cache_dir, model_id=model)
    if entry.family == "simple":
        return SimpleStressor(lang=lang, cache_dir=cache_dir, model_id=model)
    if entry.family == "stressrnn":
        return StressRnnStressor(cache_dir=cache_dir, model_id=model)
    if entry.family == "kubataba":
        return KubatabaStressor(cache_dir=cache_dir, model_id=model)
    if entry.family == "uk_accentor":
        return UkAccentorStressor(cache_dir=cache_dir, model_id=model)
    raise ValueError(f"Internal error: unknown family {entry.family!r}.")
