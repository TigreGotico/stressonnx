"""StressRNN family (ru): character BiLSTM with a Zaliznyak exception dictionary.

A port of ``StressRNN.put_stress`` (Klim, Apache-2.0, a fork of RusStress by
Ponomareva and Milintsevich) with its defaults (threshold 0.75).  The ONNX graph
and the exception dictionary are the upstream files.  A word with one vowel is
stressed on it; a word with two or more is looked up, then scored by the BiLSTM.
Only U+0301 counts as an input mark, and any whitespace separates words.  Runtime:
onnxruntime + numpy.  Details and differences from upstream: docs/models.md.
"""
import re

import numpy as np

from stressonnx._common import gz_lines
from stressonnx.backends._base import MarkingModel, onnx_session
from stressonnx.download import _download_files
from stressonnx.notation import STRESS_TOKEN
from stressonnx.registry import _STRESSRNN_FILES, hf_dir

_VOWELS = "аеиоуэюяыё"
_MAX_INPUT_LEN = 40
_CHARS = "'-_абвгдежзийклмнопрстуфхцчшщъыьэюяё"
_CHAR_INDICES = {c: i for i, c in enumerate(_CHARS)}

_RE_CLAUSE = re.compile(r"[…:,.?!\-\n]")
_RE_NOT_WORD = re.compile(rf"[^а-яё_ {STRESS_TOKEN}]")
_RE_TWO_VOWELS = re.compile(f"[{_VOWELS}].*[{_VOWELS}]")

_TOKEN_CATEGORIES = (
    "0123456789",
    " ",
    ',.;:!?()"[]@#$%^&*_-=«»',
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ" + STRESS_TOKEN,
)


def _category(ch: str):
    for cat in _TOKEN_CATEGORIES:
        if ch in cat:
            return cat
    return None


def _tokenize(text: str) -> list:
    """``(start, token)`` runs of one category; a symbol outside every
    category is a token of its own.  Joining the tokens gives *text* back."""
    tokens = []
    start = 0
    category = None
    for i, ch in enumerate(text):
        if i > start and category is not None and ch in category:
            continue
        if i > start:
            tokens.append((start, text[start:i]))
        start = i
        category = _category(ch)
    if text:
        tokens.append((start, text[start:]))
    return tokens


def _vowel_indices(word: str) -> list:
    return [i for i, c in enumerate(word) if c in _VOWELS]


def _load_exceptions(path: str) -> dict:
    """``word → stressed vowel index`` from the upstream ``word+`` / ``word'``
    lines; the first line of a repeated word wins, as upstream.  A line whose
    mark does not follow a vowel (``щегольк+ов``) is dropped, so the word
    falls to the network."""
    d = {}
    for line in gz_lines(path):
        for symbol in ("'", "+"):
            if symbol in line:
                idx = line.find(symbol) - 1
                if idx >= 0 and line[idx] in _VOWELS:
                    d.setdefault(line.replace(symbol, ""), idx)
                break
    return d


class StressRnnStressor(MarkingModel):
    """Lazy-loading port of StressRNN for ``ru``.

    Parameters
    ----------
    cache_dir:
        Override the model storage directory (default: the standard
        Hugging Face cache).
    accuracy_threshold:
        A word whose best BiLSTM probability is below this value stays
        unmarked.  Upstream's default is 0.75; 0.0 marks every word.
    """

    lang = "ru"

    def __init__(self, cache_dir: str | None = None, accuracy_threshold: float = 0.75, model_id: str = "stressrnn") -> None:
        super().__init__(cache_dir)
        self._model_id = model_id
        self.accuracy_threshold = accuracy_threshold

    def _load(self) -> None:
        data = _download_files(hf_dir(self.lang, "stressrnn"), _STRESSRNN_FILES,
                               self._cache_dir, model_id=self._model_id)
        self._exceptions = _load_exceptions(data["exception_dictionary.txt.gz"])
        # upstream runs the session sequentially on one thread; the graph is
        # small enough that more threads only add contention
        self._sess = onnx_session(data["model.onnx"], intra_threads=1, inter_threads=1, sequential=True)
        self._input_name = self._sess.get_inputs()[0].name


    @staticmethod
    def _words_with_context(text: str) -> list:
        """Lowercase words of *text*, each two-vowel word prefixed with the
        last three letters of the previous word and ``_``."""
        text = text.replace("_", " ")
        words = _RE_NOT_WORD.sub(" ", _RE_CLAUSE.sub(" _ ", text).lower()).split(" ")
        out = []
        for i, word in enumerate(words):
            if not _RE_TWO_VOWELS.search(word):
                out.append(word)
            elif i == 0 or words[i - 1] == "_":
                out.append("_" + word)
            else:
                context = words[i - 1].replace(STRESS_TOKEN, "")
                out.append(context[-3:] + "_" + word)
        return out

    def _predict(self, words_with_context: list) -> list:
        """``(stressed vowel index, probability)`` per word, upstream's decode:
        the argmax position is shifted to the next vowel, or the previous one,
        when it lands on a consonant."""
        if not words_with_context:
            return []
        inputs = np.zeros((len(words_with_context), _MAX_INPUT_LEN, len(_CHARS)), dtype=np.float32)
        for i, word in enumerate(words_with_context):
            for j, ch in enumerate(word):
                inputs[i, _MAX_INPUT_LEN - len(word) + j, _CHAR_INDICES[ch]] = 1
        probs = self._sess.run(None, {self._input_name: inputs})[0]
        out = []
        for word_with_context, row in zip(words_with_context, probs):
            word = word_with_context[word_with_context.index("_") + 1:]
            idx = len(word) - _MAX_INPUT_LEN + int(row.argmax())
            if idx < -len(word) or word[idx] not in _VOWELS:
                vowels = _vowel_indices(word)
                later = [v for v in vowels if idx < v]
                idx = later[0] if later else max(v for v in vowels if idx > v)
            if idx < 0:
                idx += len(word)
            out.append((idx, float(row.max())))
        return out

    def _stressed_words(self, text: str) -> list:
        """``(lowercase word, stressed vowel index, source)`` for every word
        that gets a mark, in text order."""
        results = []
        batch, batch_words, batch_slots = [], [], []
        for word_with_context in self._words_with_context(text):
            # the model has no input for U+0301; drop_marked_words drops the word's marks anyway
            if STRESS_TOKEN in word_with_context:
                continue
            word = word_with_context[word_with_context.index("_") + 1:] \
                if "_" in word_with_context else word_with_context
            vowels = _vowel_indices(word_with_context)
            if len(vowels) == 1:
                results.append((word_with_context, vowels[-1], "rule"))
            elif not _RE_TWO_VOWELS.search(word_with_context):
                continue
            elif word in self._exceptions or word.replace("ё", "е") in self._exceptions:
                idx = self._exceptions.get(word)
                if idx is None:
                    idx = self._exceptions[word.replace("ё", "е")]
                results.append((word, idx, "vocabulary"))
            elif len(word_with_context) <= _MAX_INPUT_LEN:
                batch.append(word_with_context)
                batch_words.append(word)
                batch_slots.append(len(results))
                results.append(None)
        for slot, word, (idx, prob) in zip(batch_slots, batch_words, self._predict(batch)):
            if prob >= self.accuracy_threshold:
                results[slot] = (word, idx, "model")
        return [r for r in results if r is not None]

    # Public contract
    def _composed_mark_offsets(self, text: str) -> tuple[dict, list]:
        self._ensure_loaded()
        stressed = self._stressed_words(text)
        marks = {}
        k = 0
        for start, token in _tokenize(text):
            if k == len(stressed) or not _vowel_indices(token.lower()):
                continue
            word, idx, source = stressed[k]
            if word == token.lower():
                marks[start + idx] = source
                k += 1
        return marks, []
