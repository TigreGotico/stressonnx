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


REQUIRED_KEYS = frozenset({"tag", "name", "script", "rule", "hf", "alpha", "vowels", "sources"})
OPTIONAL_KEYS = frozenset({
    "accuracy", "rule_accuracy", "vocabulary_drop", "self_stressed", "syllabic", "casing", "fold",
})


def read_languages(directory) -> dict:
    """Read and check every ``*.json`` language file of *directory*, keyed by tag."""
    langs = {}
    for entry in sorted(directory.iterdir(), key=lambda e: e.name):
        if not entry.name.endswith(".json"):
            continue
        spec = json.loads(entry.read_text(encoding="utf-8"))
        where = f"language file {entry.name}"
        missing = REQUIRED_KEYS - spec.keys()
        if missing:
            raise ValueError(f"{where}: missing key(s) {sorted(missing)}")
        unknown = spec.keys() - REQUIRED_KEYS - OPTIONAL_KEYS
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown)}; allowed: "
                f"{sorted(REQUIRED_KEYS | OPTIONAL_KEYS)}"
            )
        if spec["tag"] != entry.name[:-len(".json")]:
            raise ValueError(f"{where}: tag {spec['tag']!r} differs from the file name")
        langs[spec["tag"]] = spec
    return langs


def check_accuracy_models(langs: dict, models) -> None:
    """Raise :class:`ValueError` when an ``accuracy`` key is not a model id of *models*."""
    for tag, spec in langs.items():
        unknown = spec.get("accuracy", {}).keys() - models.keys()
        if unknown:
            raise ValueError(
                f"language file {tag}.json: accuracy names unknown model(s) {sorted(unknown)}"
            )


@lru_cache(maxsize=1)
def load_languages() -> dict:
    """All language definitions, keyed by tag."""
    return read_languages(resources.files("stressonnx.languages"))


#: Every language tag.
ALL_LANGS = frozenset(load_languages())


#: ISO 15924 script subtag → the ``script`` value of a language file.
_ISO_15924 = {
    "Armn": "armenian",
    "Cyrl": "cyrillic",
    "Geor": "georgian",
    "Latn": "latin",
}


def table() -> dict:
    """The contents of ``stressonnx/language_table.json``, the language data for other packages.

    ``languages`` maps a tag to its ``lang`` (the tag that
    :func:`resolve_lang` returns) and its ISO 15924 ``script``.  Each language
    has an entry with its script subtag (``ru-Cyrl``).  It also has one without
    it (``ru``), except Azerbaijani and Uzbek: a bare ``az`` or ``uz`` does not
    name one script.  A language with a syllabic consonant also has ``syllabic``
    (Macedonian р).  ``vowels`` maps each script to the lowercase vowels of
    all its languages and of loanwords.  docs/language-files.md tells how to
    find a stress mark with them.
    """
    path = resources.files("stressonnx") / "language_table.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _lookup(supported: frozenset) -> dict:
    """Lowercased tag → tag, for each tag of *supported*."""
    return {tag.lower(): tag for tag in supported}


def resolve_lang(lang: str) -> str:
    """The canonical tag of a supported language that *lang* names (see :func:`resolve_in`)."""
    return resolve_in(lang, ALL_LANGS)


def resolve_in(lang: str, supported) -> str:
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

    lookup = _lookup(frozenset(supported))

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
