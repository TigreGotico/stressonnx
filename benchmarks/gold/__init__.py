"""Evaluation sets: loaders and provenance.  Data is fetched at run time, except small
hand-extracted sets in ``data/``.

Every set carries a label tier.  GOLD labels were written by people.  SILVER
labels were made by a machine (an LLM, a dictionary tool, a context model) or
by a method the source does not document.  Silver sets may score models, but
a claim that one model is best rests on gold sets only.

A loader returns ``(rows, n_in, drops)``: the scorable rows, the number of
source items read, and a Counter of drop reasons whose labels state their
unit (rows or targets).
"""
from dataclasses import dataclass
from typing import Callable

from scoring import BG_VOWELS, VOWELS

from gold._cache import sha256
from gold import (
    belarusian_homographs, homograph_eval, jipa_armenian, pravopis_macedonian, prose_accents, rbe_bulgarian, russtress, silver_tts,
    sloleks_slovene, wiktionary,
)

GOLD = "GOLD"
SILVER = "SILVER"


@dataclass(frozen=True)
class EvalSet:
    name: str
    lang: str
    tier: str
    license: str
    source: str
    scored: str
    load: Callable
    #: Returns the commit of the source, or ``sha256:<digest>`` of the data file
    #: when the source has no commit.  Call it after ``load``, which fetches the file.
    revision: Callable
    homographs_only: bool = False
    note: str = ""
    vowels: frozenset = VOWELS


SETS = [
    EvalSet("russtress", "ru", GOLD, "none stated",
            "https://github.com/MashaPo/russtress", "middle word of each window",
            lambda: russtress.load("ru"), lambda: russtress.REVISION,
            note="This file is the training corpus of StressRNN, so the stressrnn score "
                 "is optimistic: it is not a held-out measurement."),
    EvalSet("homograph-eval", "ru", SILVER, "CC-BY-4.0",
            "https://huggingface.co/datasets/inkoziev/HomographResolutionEval",
            "the homograph only", homograph_eval.load, lambda: homograph_eval.REVISION, homographs_only=True),
    EvalSet("wiktionary", "ru", GOLD, "CC-BY-SA",
            "https://kaikki.org/dictionary/Russian/", "marked polysyllabic words",
            lambda: wiktionary.load("ru"), lambda: sha256(wiktionary.examples_file("ru"))),
    EvalSet("ruslan-stressed", "ru", SILVER, "CC-BY-4.0",
            "https://huggingface.co/datasets/stilletto/ruslan-stressed",
            "marked polysyllabic words (LLM labels)", silver_tts.load_ruslan,
            lambda: silver_tts.RUSLAN_REVISION,
            note="ё is left unmarked by the set's convention, so words stressed on ё are not targets."),
    EvalSet("prose-accents", "ru", SILVER, "MIT",
            "https://huggingface.co/datasets/nevmenandr/accentual-syllabic-verse-in-russian-prose",
            "marked polysyllabic words (ru-accent-poet labels, fixed sample)",
            prose_accents.load, lambda: prose_accents.REVISION,
            note=f"Sample: every {prose_accents.FILE_STEP}th file of the sorted list, the first "
                 f"{prose_accents.PER_FILE} sentences of 4 to 40 tokens per file.  "
                 "kubataba was trained on sentence pairs cut from this corpus, so its score "
                 "here is agreement with its own training labels."),
    EvalSet("russtress", "uk", GOLD, "none stated",
            "https://github.com/MashaPo/russtress", "middle word of each window",
            lambda: russtress.load("uk"), lambda: russtress.REVISION),
    EvalSet("wiktionary", "uk", GOLD, "CC-BY-SA",
            "https://kaikki.org/dictionary/Ukrainian/", "marked polysyllabic words",
            lambda: wiktionary.load("uk"), lambda: sha256(wiktionary.examples_file("uk")),
            note="The simple-uk vocabulary is built from the same Wiktionary, so the simple "
                 "score on this set is partly self-referential."),
    EvalSet("uk-tts-stressed", "uk", SILVER, "MIT",
            "https://huggingface.co/datasets/dmytro-m/uk-tts-stressed-serhiy (and -mykyta, -oleksa, -tetiana)",
            "marked polysyllabic words (dictionary + context-model labels)",
            silver_tts.load_uk_tts,
            lambda: ", ".join(f"{s}@{rev}" for s, rev in silver_tts.UK_TTS_SPEAKERS.items()),
            note="Test and validation splits of four speakers.  The card does not name the "
                 "context model that made the labels."),
    EvalSet("russtress", "be", GOLD, "none stated",
            "https://github.com/MashaPo/russtress", "middle word of each window",
            lambda: russtress.load("be"), lambda: russtress.REVISION),
    EvalSet("wiktionary", "be", GOLD, "CC-BY-SA",
            "https://kaikki.org/dictionary/Belarusian/", "marked polysyllabic words",
            lambda: wiktionary.load("be"), lambda: sha256(wiktionary.examples_file("be"))),
    EvalSet("zascienak", "be", GOLD, "CC-BY-SA-4.0",
            "https://huggingface.co/datasets/alex73/benchmarks-stress-bel",
            "marked polysyllabic words (fully hand-marked novel)",
            lambda: belarusian_homographs.load_sentences("zascienak_Malinauka.txt"),
            lambda: belarusian_homographs.REVISION),
    EvalSet("homographs-10x10", "be", GOLD, "CC-BY-SA-4.0",
            "https://huggingface.co/datasets/alex73/benchmarks-stress-bel",
            "the homograph only (expert-written, balanced)", belarusian_homographs.load_10x10,
            lambda: belarusian_homographs.REVISION,
            homographs_only=True),
    EvalSet("homographs-commonvoice", "be", SILVER, "CC-BY-SA-4.0",
            "https://huggingface.co/datasets/alex73/benchmarks-stress-bel",
            "the marked homographs (labelling method undocumented)",
            lambda: belarusian_homographs.load_sentences("common_voice.txt"),
            lambda: belarusian_homographs.REVISION, homographs_only=True),
    EvalSet("jipa", "hy", GOLD, "CC-BY-4.0", "https://doi.org/10.1017/S0025100323000130",
            "polysyllabic Yerevan citation forms (IPA transcriptions by the authors)",
            jipa_armenian.load, lambda: sha256(jipa_armenian.DATA),
            note="46 words, so the confidence interval is wide."),
    EvalSet("rbe", "bg", GOLD, "facts only (stress positions), no entry text",
            "https://ibl.bas.bg/rbe/", "lemmas, stress as the dictionary marks it",
            rbe_bulgarian.load, lambda: sha256(rbe_bulgarian.DATA), vowels=BG_VOWELS,
            note="Lemmas in citation form, so the score does not cover inflected forms.  bg has rule "
                 "`none`, so a lemma outside the simple-bg vocabulary stays unmarked and counts as a miss."),
    EvalSet("sloleks", "sl", GOLD, "CC-BY-SA-4.0", "http://hdl.handle.net/11356/1745",
            "lemmas of the MANUAL entries, stress as the accentuation form marks it",
            sloleks_slovene.load, lambda: sha256(sloleks_slovene.source_zip()), vowels=sloleks_slovene.VOWELS,
            note="Lemmas in citation form, so the score does not cover inflected forms.  sl has rule "
                 "`none`, so a lemma outside the simple-sl vocabulary stays unmarked and counts as a miss.  "
                 "A stress on the syllabic r is left out, because the model marks vowels only."),
    EvalSet("pravopis", "mk", GOLD, "facts only (stress positions), no text",
            "http://www.pravopis.mk/sites/default/files/Pravopis-2017.PDF",
            "words the Pravopis marks with a stress apostrophe, in its rules and word lists",
            pravopis_macedonian.load, lambda: sha256(pravopis_macedonian.DATA), vowels=pravopis_macedonian.VOWELS,
            note="The Pravopis marks the examples of each stress rule and the words that break the "
                 "antepenult rule, so the set has more exceptions than running text.  A stress on the "
                 "syllabic р is left out, because the model marks vowels only."),
]


def sets_for(lang: str, names=None) -> list:
    return [s for s in SETS if s.lang == lang and (not names or s.name in names)]
