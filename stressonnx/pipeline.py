"""StressPipeline: model choice, fallback and the backend cache behind :func:`stressonnx.stress`."""
import json
from bisect import bisect_left
import logging
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stressonnx.errors import ModelDownloadError, ModelLoadError
from stressonnx.langs import resolve_lang
from stressonnx.notation import STRESS_TOKEN, _apply_notation, is_stress_base
from stressonnx.registry import DEFAULT_MODEL, FALLBACK_PRIORITY, LANGUAGES, MODEL_REGISTRY
from stressonnx.stressor import make_stressor

LOG = logging.getLogger("stressonnx")

#: ``prefer=`` strategies.  ``"best"`` orders by each language's measured
#: accuracy (the ``accuracy`` field of its data file) where numbers exist,
#: falling back to the quality-first default; ``"fast"`` orders by latency;
#: ``"smallest"`` orders by the measured file sizes in ``model_sizes.json``.
_PREFER_ORDERS = {
    "fast": ("silero", "simple", "ruaccent"),
}

#: Bytes that each ``prefer="smallest"`` candidate fetches, per language
#: (written by ``export/model_sizes.py``).
MODEL_SIZES = json.loads(
    (Path(__file__).parent / "model_sizes.json").read_text(encoding="utf-8")
)["bytes"]


#: Ceiling of the retry delay after repeated :class:`ModelLoadError`s, in
#: seconds.  Each consecutive load failure of a (lang, model) pair doubles
#: the delay, starting from the pipeline's ``failure_cooldown_s``.
MAX_LOAD_RETRY_S = 600.0


def _best_order(lang: str):
    measured = LANGUAGES.get(lang, {}).get("accuracy")
    if measured:
        return tuple(sorted(
            FALLBACK_PRIORITY,
            key=lambda m: measured.get(m, -1.0),
            reverse=True,
        ))
    return FALLBACK_PRIORITY


def _smallest_order(lang: str):
    sizes = MODEL_SIZES.get(lang, {})
    return tuple(sorted((m for m in sizes if m in FALLBACK_PRIORITY), key=sizes.get))


@dataclass(frozen=True)
class _Failure:
    """A remembered (lang, model) failure and when to try the pair again."""

    error: Exception
    traceback: object
    retry_at: float
    delay: float


#: Where the stress of a word comes from: a mark in the input, a word list of
#: the model, a neural prediction or a language rule.
StressSource = Literal["input", "vocabulary", "model", "rule"]


@dataclass(frozen=True)
class StressedWord:
    """One whitespace-delimited word of the input; ``text == original[start:end]``.

    ``stressed_indices`` are the offsets, within the word, of each stressed
    vowel or syllabic consonant; a hyphenated compound has one per part.
    ``yo_restored`` is True when the backend rewrote е→ё inside the word.
    ``source`` tells where the first stress of the word comes from; it is
    None for a word without stress.
    """

    text: str
    start: int
    end: int
    stressed_indices: tuple[int, ...] = ()
    yo_restored: bool = False
    source: StressSource | None = None

    @property
    def stressed_index(self) -> int | None:
        return self.stressed_indices[0] if self.stressed_indices else None

    @property
    def stressed_char(self) -> str | None:
        return None if self.stressed_index is None else self.text[self.stressed_index]


@dataclass(frozen=True)
class StressResult:
    """Structured output of :meth:`StressPipeline.analyze`.

    ``original`` is the input exactly as given; ``marked`` is the diacritic
    rendering; ``words`` covers every whitespace-delimited token of the
    original, marked or not.
    """

    original: str
    marked: str
    words: tuple


def _input_mark_offsets(text: str) -> list[int]:
    """Offsets of the vowels that *text* marks with U+0301 or with a ``+`` before them."""
    offsets = []
    base = -1
    for i, ch in enumerate(text):
        if ch == STRESS_TOKEN:
            if base >= 0 and is_stress_base(text[base]):
                offsets.append(base)
        elif not unicodedata.combining(ch):
            if is_stress_base(ch) and (
                unicodedata.normalize("NFD", ch)[1:] == STRESS_TOKEN or (base >= 0 and text[base] == "+")
            ):
                offsets.append(i)
            base = i
    return offsets


class StressPipeline:
    """A stressing engine with its own backend cache and failure policy.

    *cache_dir* is the directory for downloaded model files; ``None`` uses the
    Hugging Face cache.
    """

    def __init__(self, failure_cooldown_s: float = 30.0, cache_dir: str | None = None) -> None:
        self._cache_dir = cache_dir
        self._singletons: dict = {}
        self._failures: dict = {}
        self._cooldown = failure_cooldown_s
        self._lock = threading.Lock()


    def _resolve(self, lang: str, model: str | None, prefer: str | None):
        lang = resolve_lang(lang)
        if model is not None and prefer is not None:
            raise ValueError(
                f"Pass model= or prefer=, not both (got model={model!r}, prefer={prefer!r})."
            )
        if prefer is not None:
            if prefer == "best":
                order = _best_order(lang)
            elif prefer == "smallest":
                order = _smallest_order(lang)
            elif prefer in _PREFER_ORDERS:
                order = _PREFER_ORDERS[prefer]
            else:
                raise ValueError(
                    f"Unknown prefer={prefer!r}; expected one of "
                    f"{sorted([*_PREFER_ORDERS, 'best', 'smallest'])}."
                )
            model = next(
                (m for m in order if lang in MODEL_REGISTRY[m].langs), None
            )
        resolved = model if model is not None else DEFAULT_MODEL.get(lang)
        return lang, model, resolved

    def _chain(self, lang: str) -> list:
        return [
            (m, lang) for m in FALLBACK_PRIORITY if lang in MODEL_REGISTRY[m].langs
        ]

    def _backend(self, lang: str, model: str | None, resolved: str | None):
        key = (lang, resolved)
        with self._lock:
            if key not in self._singletons:
                self._singletons[key] = make_stressor(model=model, lang=lang, cache_dir=self._cache_dir)
            return key, self._singletons[key]


    def _execute(self, text: str, lang: str, model: str | None,
                 fallback: bool, prefer: str | None, runner):
        """:meth:`_run` on the language and model that *lang*, *model* and *prefer* select."""
        lang, model, resolved = self._resolve(lang, model, prefer)
        return self._run(text, lang, model, resolved, fallback, runner)

    def _run(self, text: str, lang: str, model: str | None, resolved: str | None,
             fallback: bool, runner):
        """Run *runner(backend, text)* on the resolved model, walking the
        fallback chain on download/load failures.

        A failed (lang, model) pair raises again, with its original
        traceback, until its retry time: the cooldown for a download
        failure, a doubling delay up to :data:`MAX_LOAD_RETRY_S` for a load
        failure.  A loaded backend ignores its record, so a failure stored
        after a concurrent :meth:`warm_up` cannot shadow it.
        """
        attempts = [(model, lang)]
        if fallback:
            attempts += [p for p in self._chain(lang) if p[0] != model]
            if model is None and len(attempts) > 1:
                attempts = attempts[1:]

        last_error = last_tb = None
        now = time.monotonic()
        for try_model, try_lang in attempts:
            try_resolved = try_model if try_model is not None else DEFAULT_MODEL.get(try_lang)
            key = (try_lang, try_resolved)

            failure = self._failures.get(key)
            cached = self._singletons.get(key)
            if failure is not None and cached is not None and cached._loaded:
                self._failures.pop(key, None)
                failure = None
            if failure is not None and now < failure.retry_at:
                last_error, last_tb = failure.error, failure.traceback
                if not fallback:
                    raise last_error.with_traceback(last_tb)
                continue

            key, backend = self._backend(try_lang, try_model, try_resolved)
            try:
                result = runner(backend, text)
            except (ModelDownloadError, ModelLoadError) as exc:
                delay = self._cooldown
                if isinstance(exc, ModelLoadError) and failure is not None:
                    delay = max(delay, min(failure.delay * 2, MAX_LOAD_RETRY_S))
                self._failures[key] = _Failure(
                    exc, exc.__traceback__, time.monotonic() + delay, delay
                )
                if not fallback:
                    raise
                last_error, last_tb = exc, exc.__traceback__
                LOG.warning(
                    "Model %r unavailable for lang %r (%s) — falling back.",
                    try_model, try_lang, exc,
                )
                continue
            self._failures.pop(key, None)
            return result
        raise last_error.with_traceback(last_tb)

    def stress(self, text: str, lang: str, model: str | None = None,
               notation: str = "diacritic", fallback: bool = False,
               prefer: str | None = None) -> str:
        """Insert stress marks into *text* (see :func:`stressonnx.stress`)."""
        result = self._execute(text, lang, model, fallback, prefer,
                               lambda backend, t: backend(t))
        return _apply_notation(result, notation)

    def stress_batch(self, texts, lang: str, model: str | None = None,
                     notation: str = "diacritic", fallback: bool = False,
                     prefer: str | None = None) -> list:
        """Stress a sequence of texts with one backend resolution."""
        if isinstance(texts, str):
            raise TypeError("texts must be a list of strings, not a str")
        lang, model, resolved = self._resolve(lang, model, prefer)
        return [
            _apply_notation(self._run(t, lang, model, resolved, fallback, lambda backend, x: backend(x)),
                            notation)
            for t in texts
        ]

    def analyze(self, text: str, lang: str, model: str | None = None,
                fallback: bool = False, prefer: str | None = None) -> StressResult:
        """Structured stressing: spans with offsets into the original input.

        Words are the whitespace-delimited tokens of *text*; each carries
        the offsets of its stressed vowels (or syllabic р) and whether е→ё was restored
        inside it.  Offsets refer to the input exactly as the
        caller passed it.
        """
        def runner(backend, t):
            marks, yo = backend.mark_offsets(t)
            return marks, yo, backend.render(t, marks, yo)

        sources, yo_offsets, marked = self._execute(
            text, lang, model, fallback, prefer, runner
        )
        # backends skip a word that the input already marks
        sources |= dict.fromkeys(_input_mark_offsets(text), "input")
        marks = sorted(sources)
        yo = sorted(yo_offsets)

        words = []
        pos = 0
        for token in text.split():
            start = text.index(token, pos)
            end = start + len(token)
            pos = end
            lo, hi = bisect_left(marks, start), bisect_left(marks, end)
            stressed = tuple(o - start for o in marks[lo:hi])
            words.append(StressedWord(
                text=token, start=start, end=end, stressed_indices=stressed,
                yo_restored=bisect_left(yo, start) < bisect_left(yo, end),
                source=sources[marks[lo]] if stressed else None,
            ))
        return StressResult(original=text, marked=marked, words=tuple(words))

    def warm_up(self, lang: str, model: str | None = None, prefer: str | None = None) -> None:
        """Download and load the model for *lang* ahead of the first request.

        A successful load also clears a remembered failure for the pair, so
        a service recovers after an operator repairs a corrupt cache.
        """
        lang, model, resolved = self._resolve(lang, model, prefer)
        key, backend = self._backend(lang, model, resolved)
        backend._ensure_loaded()
        self._failures.pop(key, None)


#: The pipeline behind the module-level convenience API.
DEFAULT_PIPELINE = StressPipeline()
