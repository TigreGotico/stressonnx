"""Language definitions: loaded from ``stressonnx/languages/*.json``.

Each supported language is one JSON file carrying everything the engine
needs — writing system, OOV rule name, HF subdirectories per model family,
and the linguistic sources behind the rule.  The engine is generic; the
language specifics live in data.  Tags are BCP-47 (``ru``, ``uk``,
``az-Latn``).
"""
import json
from functools import lru_cache
from importlib import resources

from stressonnx.errors import UnsupportedLanguageError


@lru_cache(maxsize=1)
def load_languages() -> dict:
    """All language definitions, keyed by tag."""
    langs = {}
    pkg = resources.files("stressonnx.languages")
    for entry in pkg.iterdir():
        if entry.name.endswith(".json"):
            spec = json.loads(entry.read_text(encoding="utf-8"))
            langs[spec["tag"]] = spec
    return langs


#: ISO 15924 script subtag → the ``script`` value of a language file.
_ISO_15924 = {
    "Armn": "armenian",
    "Cyrl": "cyrillic",
    "Geor": "georgian",
    "Latn": "latin",
}


def resolve_lang(lang: str, supported) -> str:
    """The canonical tag of *supported* (a mapping or an iterable) that *lang* names.

    Case and ``_``/``-`` do not matter.  First match wins:

    1. the exact tag;
    2. language + script, when the tag has a 4-letter script subtag
       (``"uz-Latn-UZ"`` → ``"uz-Latn"``).  That script decides: the tag
       resolves to the language + script entry, to the bare language when
       it uses that script (``"ru-Cyrl"`` → ``"ru"``), or not at all
       (``"ru-Latn"`` does not fall back to the Cyrillic ``"ru"``);
    3. the bare language (``"ru-RU"`` → ``"ru"``), only for a tag with no
       script subtag.

    Raises :class:`UnsupportedLanguageError` when *lang* is not a string or
    nothing matches.
    """
    if not isinstance(lang, str):
        raise UnsupportedLanguageError(lang, supported)

    lookup = {tag.lower(): tag for tag in supported}

    normalized = lang.replace("_", "-")
    parts = normalized.split("-")
    lang_sub = parts[0].lower()

    hit = lookup.get(normalized.lower())
    if hit is not None:
        return hit

    if len(parts) >= 2 and len(parts[1]) == 4 and parts[1].isalpha():
        script = parts[1].title()
        hit = lookup.get(f"{lang_sub}-{script}".lower())
        if hit is not None:
            return hit
        # The tag explicitly names a script; that script must decide the
        # outcome.  The bare language matches only when it is written in
        # that script ("ru-Cyrl" → "ru"; "ru-Latn" is unsupported).
        hit = lookup.get(lang_sub)
        spec = load_languages().get(hit)
        if spec is not None and _ISO_15924.get(script) == spec["script"]:
            return hit
        raise UnsupportedLanguageError(lang, supported)

    hit = lookup.get(lang_sub)
    if hit is not None:
        return hit

    raise UnsupportedLanguageError(lang, supported)
