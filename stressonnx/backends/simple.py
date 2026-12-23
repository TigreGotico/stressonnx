"""Simple-accentor family: vocabulary + rules, span-native.

``simple_accentor`` (model id ``"simple"``) serves every language in
``SIMPLE_LANGS``: dictionary lookup with a per-language positional rule for
out-of-vocabulary words.  Positions are computed as **offsets into the
original input** (:meth:`SimpleStressor.mark_offsets`); the marked string is
a rendering of those offsets, never the other way around.
"""
import gzip
import operator
import re
import unicodedata
from itertools import compress
from typing import Callable, Optional

from stressonnx._common import _PO_ADVERBS, _RE_SPLIT, SCRIPT_VOWELS, gz_lines, lower_preserving_length, tokenize
from stressonnx.backends._base import MarkingModel
from stressonnx.download import LOG, _download_files
from stressonnx.langs import resolve_in
from stressonnx.registry import LANGUAGES, SIMPLE_LANGS, _OOV_RULES, _SIMPLE_FILES


def _load_vocab(path: str) -> dict:
    """Load a vocabulary (word → stressed vowel ordinal).

    Malformed lines are skipped and counted instead of aborting the whole
    language — vocabularies are regenerated from external sources and one
    bad row must not take a language down.
    """
    vocab: dict = {}
    bad = 0
    for line in gz_lines(path):
        line = line.strip()
        if not line:
            continue
        try:
            word, ordinal = line.rsplit(None, 1)
            vocab[word] = int(ordinal)
        except ValueError:
            bad += 1
    if bad:
        LOG.warning("%s: skipped %d malformed vocabulary line(s)", path, bad)
    return vocab


# OOV positional rules
#
# Each rule maps (lowercased word, char indices of its language vowels) →
# the position in that vowel list to stress, or None for "leave unmarked".
# Rules see only words with two or more vowels.  Sources are in the rule
# docstrings; measured accuracy is ``rule_accuracy`` in each language file.

OovRule = Callable[[str, list], Optional[int]]

#: Apostrophes that spell a word-initial syllabic р in Macedonian (’рж).
_APOSTROPHES = "’ʼ'"


def _rule_last(word: str, vowels: list) -> Optional[int]:
    """Final-syllable stress — the Turkic default (Kirchner 1998, Poppe 1964
    via Schiering & van der Hulst 2010, "Word accent systems in the
    languages of Asia")."""
    return len(vowels) - 1


def _rule_first(word: str, vowels: list) -> Optional[int]:
    """Initial-syllable stress — Mordvinic: "in both languages the stress
    most commonly falls on the first syllable" (Hamari & Ajanki 2022, The
    Oxford Guide to the Uralic Languages §23.2.3)."""
    return 0


def _rule_none(word: str, vowels: list) -> Optional[int]:
    """No mark — for languages whose stress is free and lexically governed
    (East Slavic, Bulgarian, Slovene): a positional guess is never
    defensible, so unknown words stay unmarked."""
    return None


def _rule_chv(word: str, vowels: list) -> Optional[int]:
    """Chuvash: last full vowel; the reduced vowels ӑ/ӗ never carry stress,
    and all-reduced words stress the first syllable (Clark 1998: 435-436 and
    Krueger 1961 via Schiering & van der Hulst 2010; Dobrovolsky 1999,
    ICPhS: "If a word has only reduced vowels, stress falls on the first
    vowel")."""
    for n in range(len(vowels) - 1, -1, -1):
        if word[vowels[n]] not in "ӑӗ":
            return n
    return 0


def _rule_antepenult(word: str, vowels: list) -> Optional[int]:
    """Antepenultimate vowel, initial for shorter words.

    Georgian: Akhvlediani 1949, Gudava 1969, Aronson 1990 — the tradition
    the curated vocabulary follows exactly (Georgian stress is weak and
    contested; Borise 2020 argues fixed initial).  Macedonian: fixed
    antepenultimate stress, first syllable in shorter words (Friedman 2001,
    "Macedonian"); words with exceptional stress are in the vocabulary,
    which is exactly the set Wiktionary marks with an explicit accent."""
    return len(vowels) - 3 if len(vowels) >= 3 else 0


def _rule_hye(word: str, vowels: list) -> Optional[int]:
    """Eastern Armenian: "stress occurs within the last non-schwa syllable"
    (Chakmakjian 2024, Speech Prosody) — the schwa ը never carries stress."""
    for n in range(len(vowels) - 1, -1, -1):
        if word[vowels[n]] != "ը":
            return n
    return 0


def _rule_tgk(word: str, vowels: list) -> Optional[int]:
    """Tajik: final syllable, except unstressed word-final ``-и`` — the
    izafet enclitic; Perry 2005 (A Tajik Persian Reference Grammar): long ӣ
    "distinguish[es] accented word-final -i from unstressed final -i, which
    occurs only … as the syntactic izofat enclitic"."""
    if word[vowels[-1]] == "и" and vowels[-1] == len(word) - 1:
        return len(vowels) - 2
    return len(vowels) - 1


def _rule_mdf(word: str, vowels: list) -> Optional[int]:
    """Moksha: first syllable, but "stress is often assigned to a
    non-initial syllable if it contains /a/ (or /æ/) and if there is a high
    vowel (/i/ or /u/) in the initial syllable" (Hamari & Ajanki 2022)."""
    if word[vowels[0]] in "иу":
        for n in range(1, len(vowels)):
            if word[vowels[n]] in "ая":
                return n
    return 0


def _rule_tat(word: str, vowels: list) -> Optional[int]:
    """Tatar: final stress, except before the unstressed suffixes/enclitics
    Comrie 1997b documents (interrogative -мы/-ме, 2sg -сең, adverbial
    -ча/-чә).  Only the variants whose retraction the vocabulary itself
    supports at ≥0.7 are enabled — surface-string matching cannot see
    morphology, and the remaining variants (e.g. -ма) are dominated by
    ordinary final-stressed nouns (the алма́ apple / а́лма "don't take"
    problem).  The equivalent Kazakh/Kyrgyz/Azerbaijani lists (Kirchner
    1998) are documented but NOT applied: measured against those
    vocabularies, blind retraction loses more than it gains."""
    for suf in ("чә", "ча", "сең", "ме"):
        if word.endswith(suf) and len(word) > len(suf) + 1:
            pre = [n for n, i in enumerate(vowels) if i < len(word) - len(suf)]
            if pre:
                return pre[-1]
    return len(vowels) - 1



def _digraph_head(word: str, i: int) -> bool:
    """True for the ո of Armenian ու: the digraph is one vowel, marked after ւ."""
    return word[i] == "ո" and word[i + 1:i + 2] == "ւ"


def _rule_kbd(word: str, vowels: list) -> Optional[int]:
    """Kabardian: final syllable, but the syllable before a word-final vowel.
    Colarusso 1992, §2.5.2, p. 17: "final vowels cannot receive normal
    stress".  Kuipers 1960, pp. 116-118: э and ы spell the short vowels and
    я spells /ja/.  о, у, е and и can spell a vowel and a glide, which closes
    the syllable, and а is the long vowel, so these keep final stress."""
    return len(vowels) - 2 if word[-1] in "эыя" else len(vowels) - 1


def _rule_kjh(word: str, vowels: list) -> Optional[int]:
    """Khakas: a long vowel (spelled double) takes the stress, else the final
    syllable. Баскаков 1975, §49, p. 43: "Долгие гласные основы (корня) всегда
    ударные"; roots with short vowels stress the last syllable. The mark goes
    on the second letter of the pair."""
    for n in range(1, len(vowels)):
        if vowels[n] == vowels[n - 1] + 1 and word[vowels[n]] == word[vowels[n - 1]]:
            return n
    return len(vowels) - 1


OOV_RULES: dict = {
    "last": _rule_last,
    "first": _rule_first,
    "none": _rule_none,
    "chv": _rule_chv,
    "antepenult": _rule_antepenult,
    "hye": _rule_hye,
    "tgk": _rule_tgk,
    "mdf": _rule_mdf,
    "tat": _rule_tat,
    "kbd": _rule_kbd,
    "kjh": _rule_kjh,
}


class SimpleStressor(MarkingModel):
    """Vocabulary + rule accentor; positions first, strings second.

    Parameters
    ----------
    lang:
        A tag from ``SIMPLE_LANGS``.
    cache_dir:
        Override the model storage directory (default: the standard
        Hugging Face cache).
    """

    def __init__(self, lang: str, cache_dir: str | None = None, model_id: str = "simple") -> None:
        super().__init__(cache_dir)
        self._model_id = model_id
        lang = resolve_in(lang, SIMPLE_LANGS)
        self.lang = lang
        spec = LANGUAGES[lang]
        #: None: the language has no usable vocabulary, so every word takes the rule.
        self._hf_lang = spec["hf"]["simple"]
        self._ordinal_vowels = SCRIPT_VOWELS[spec["script"]]
        self._vowels: str = spec["vowels"]
        self._oov_rule: str = _OOV_RULES[lang]
        self._turkic = spec.get("casing") == "turkic"
        self._po_adverbs: dict = _PO_ADVERBS.get(lang, {})
        self._syllabic: str = spec.get("syllabic", "")
        self._self_stressed: str = spec.get("self_stressed", "")
        # Vocabulary entries that a source contradicts: the rule marks these words.
        self._vocab_drop: list = spec.get("vocabulary_drop", {}).get("words", [])
        fold = spec.get("fold", {})
        # a letter written in place of another one-for-one: looked up as that letter
        self._fold = str.maketrans({**fold, **{k.upper(): v.upper() for k, v in fold.items()}})
        alpha = spec["alpha"]
        self._alpha = set(alpha)
        self._re_cond = re.compile(
            f"[^{re.escape(''.join(sorted(set(alpha + alpha.upper()))))}]"
        )

    def _load(self) -> None:
        if self._hf_lang is None:
            self._vocab: dict = {}
            return
        data = _download_files(self._hf_lang, _SIMPLE_FILES, self._cache_dir, model_id=self._model_id)
        self._vocab = self._load_usable(data["vocab.gz"])
        for word in self._vocab_drop:
            self._vocab.pop(word, None)

    def _key(self, word: str) -> str:
        """Lookup key of *word*: NFC, lowercased, alphabet letters only."""
        word = unicodedata.normalize("NFC", word)
        return self._re_cond.sub("", lower_preserving_length(word, self._turkic))

    def _usable(self, vocab: dict) -> dict:
        """*vocab* keyed the way the runtime looks words up, without the
        entries the runtime cannot render.

        Keys are brought to the lookup form (NFC, apostrophes and other
        non-alphabet characters removed), so an NFD key or a key spelled
        with an apostrophe matches the same input as its plain twin; a key
        that already has that form wins over one that only normalises to
        it.  A key the tokenizer would split (a hyphen or another word
        boundary inside it) can never be looked up and is dropped, as is an
        ordinal that lands on a letter outside the language's vowels.
        """
        usable: dict = {}
        dropped = 0
        for word, ordinal in vocab.items():
            raw_lower = lower_preserving_length(unicodedata.normalize("NFC", word).translate(self._fold),
                                                self._turkic)
            key = self._re_cond.sub("", raw_lower)
            if "-" in word or _RE_SPLIT.search(word) or self._ordinal_offset(raw_lower, ordinal) is None:
                dropped += 1
                continue
            if key == word:
                usable[key] = ordinal
            else:
                usable.setdefault(key, ordinal)
        if dropped:
            LOG.debug("%s: %d vocabulary entries are unreachable or stress a non-vowel; dropped",
                      self.lang, dropped)
        return usable


    def _plain_letters(self) -> str:
        """The letters that :meth:`_usable` leaves unchanged in a vocabulary key.

        Such a letter is an alphabet letter that is not a word boundary and
        stays as it is under the fold, NFC and lowercasing.  No two of them
        compose.
        """
        plain = [
            c for c in sorted(self._alpha)
            if c != "-" and not _RE_SPLIT.search(c) and not unicodedata.combining(c)
            and unicodedata.normalize("NFC", c) == c and c.translate(self._fold) == c
            and lower_preserving_length(c, self._turkic) == c
        ]
        return "".join(c for c in plain if all(unicodedata.is_normalized("NFC", c + d) for d in plain))

    def _load_usable(self, path: str) -> dict:
        """``self._usable(_load_vocab(path))``, in bulk when every line is ``word ordinal``
        with a word of plain letters: such a key needs no normalising, so only
        the vowels of the word decide whether the entry stays."""
        plain = self._plain_letters()
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
        wrong_line = re.compile(f"(?m)^(?![{re.escape(plain)}]+ [0-9]+$)")
        # The last UTF-8 byte of a plain letter names it, when no two letters share
        # it and it is not a byte inside the UTF-8 of a letter.
        last = {c: c.encode()[-1] for c in plain}
        inside = {b for c in plain for b in c.encode()[:-1]}
        names = set(last.values())
        if (not text.endswith("\n") or wrong_line.search(text, 0, len(text) - 1)
                or len(names) < len(last) or inside & names):
            return self._usable(_load_vocab(path))
        fields = text.split()
        vocab = dict(zip(fields[0::2], map(int, fields[1::2])))

        def letters_of(keep: set):
            """For each word of *vocab*, the bytes of its letters in *keep*."""
            encoded = "\n".join(vocab).encode()
            return encoded.translate(None, delete=bytes(inside | names - keep)).split(b"\n")

        counted = {last[c] for c in plain if c in self._ordinal_vowels}
        foreign = {last[c] for c in plain if c in self._ordinal_vowels and c not in self._vowels}
        ordinals = vocab.values()
        runs = letters_of(counted)
        invalid = set(compress(vocab, map(operator.le, map(len, runs), ordinals)))
        for word, run, n in compress(zip(vocab, runs, ordinals), letters_of(foreign)):
            if n < len(run) and run[n] in foreign:
                invalid.add(word)
        for word in invalid:
            del vocab[word]
        return vocab

    def _is_consonant(self, ch: str) -> bool:
        return ch in self._alpha and ch not in self._vowels and ch not in self._syllabic

    def _nucleus_offsets(self, raw_lower: str) -> list:
        """Offsets of the syllable nuclei of *raw_lower*: its vowels, and a
        syllabic consonant (Macedonian р) before a consonant, after a
        consonant, the word start or the apostrophe that spells a
        word-initial syllabic р (’рж)."""
        ids = [i for i, c in enumerate(raw_lower) if c in self._vowels]
        if self._syllabic:
            for i, c in enumerate(raw_lower):
                if c not in self._syllabic or i == len(raw_lower) - 1:
                    continue
                left = i == 0 or raw_lower[i - 1] in _APOSTROPHES or self._is_consonant(raw_lower[i - 1])
                if left and self._is_consonant(raw_lower[i + 1]):
                    ids.append(i)
            ids.sort()
        return ids

    def _rule_offset(self, raw_lower: str) -> Optional[int]:
        """Char offset the positional rule stresses in *raw_lower*, or None.

        Single-nucleus words are always stressed on their sole nucleus;
        otherwise the language's rule from :data:`OOV_RULES` decides.
        """
        vowel_ids = self._nucleus_offsets(raw_lower)
        if not vowel_ids:
            return None
        if len(vowel_ids) == 1:
            return vowel_ids[0]
        n = OOV_RULES[self._oov_rule](raw_lower, vowel_ids)
        return None if n is None else vowel_ids[n]

    def _ordinal_offset(self, raw_lower: str, ordinal: int) -> Optional[int]:
        """Char offset in *raw_lower* of the superset vowel number *ordinal*,
        or None when there is no such vowel or it is not a vowel of the
        language."""
        seen = -1
        for i, c in enumerate(raw_lower):
            if c in self._ordinal_vowels:
                seen += 1
                if seen == ordinal:
                    if c not in self._vowels:
                        return None
                    return i + 1 if _digraph_head(raw_lower, i) else i
        return None

    def _word_offset(self, clean_word: str, raw_lower: str) -> tuple[Optional[int], str]:
        """Char offset of the stressed nucleus of one token, or None, and its source.

        The vocabulary answers in superset-vowel ordinals, the rule in
        char offsets; both end as an offset into *raw_lower*.  Out of the
        vocabulary, a word with exactly one letter that is stressed by
        itself (Russian and Belarusian ё) is stressed on it before the
        positional rule is consulted.
        """
        if clean_word in self._vocab:
            return self._ordinal_offset(raw_lower, self._vocab[clean_word]), "vocabulary"
        marked = [i for i, c in enumerate(raw_lower) if c in self._self_stressed]
        if len(marked) == 1:
            return marked[0], "rule"
        return self._rule_offset(raw_lower), "rule"

    def _composed_mark_offsets(self, text: str):
        """Offsets (into *text*) of every stressed vowel — the primitive.

        Returns ``(marks, yo_offsets)``: *marks* maps each offset to its
        source; the simple family never substitutes е→ё, so the second list
        is always empty.
        """
        self._ensure_loaded()
        tokens = tokenize(text.translate(self._fold), self._re_cond, lang=self.lang, turkic=self._turkic)
        raw = tokens.raw
        po_adverbs = self._po_adverbs
        marks = {}
        pos = 0
        for i, (raw_word, clean_word, need) in enumerate(zip(*tokens)):
            start = pos
            pos += len(raw_word)
            if not need:
                continue
            raw_lower = lower_preserving_length(raw_word, self._turkic)
            po_ordinal = po_adverbs.get(clean_word)
            if po_ordinal is not None and (i == 0 or raw[i - 1].lower() != "по-"):
                po_ordinal = None
            if po_ordinal is not None:
                idx, source = self._ordinal_offset(raw_lower, po_ordinal), "vocabulary"
            else:
                idx, source = self._word_offset(clean_word, raw_lower)
            if idx is not None:
                marks[start + idx] = source
        return marks, []
