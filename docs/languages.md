# Language guide: why each language needs stress marking

<!-- agent-hint
covers: why each language needs stress marks, its stress system, and what stressonnx does for it, with sources
source: stressonnx/languages/*.json (sources), stressonnx/backends/simple.py (rules)
generated: no
verify: python -m pytest -q tests/test_v2_api.py
see: models.md
-->

This page explains, language by language, why a text-to-speech system needs
stress information before it can pronounce text, what kind of stress system
the language has, and exactly what stressonnx does about it. It has three
layers: the **Why** paragraphs assume no linguistics background, the **What
stressonnx does** paragraphs are for developers, and the citations and
typological notes are for linguists who want to check our homework. The
[language table](supported-languages.md#languages) lists each supported tag,
and the languages that stressonnx does not support.

Quality numbers quoted below come from the committed, reproducible
[benchmark scoreboard](../benchmarks/RESULTS.md). Rule sources are also in
the code itself: every out-of-vocabulary rule is a named function with its
citation in `stressonnx/backends/simple.py`.

## A two-minute primer (skip if you know what lexical stress is)

Every word in the languages below has one syllable pronounced more
prominently than the others: its **lexical stress** (louder, longer, or
higher-pitched depending on the language). Three facts make it matter for
speech synthesis:

1. **Stress can distinguish words.** Russian за́мок "castle" vs замо́к
   "lock" are different words that happen to be spelled the same
   (**homographs**). Read the wrong one aloud and you said the wrong word.
2. **Stress can change the vowels themselves.** In Russian or Bulgarian,
   an unstressed о is not pronounced [o]. It *reduces* toward [a] or [ə].
   A TTS system that guesses stress wrong does not just get the rhythm
   wrong. Every vowel in the word comes out wrong.
3. **Most orthographies do not write it.** Spanish writes `á` where the
   rules demand it. Russian, Ukrainian, Bulgarian and most languages here
   write nothing. The reader, human or machine, is expected to know.

stressonnx makes the implicit explicit: it inserts the combining acute
accent (U+0301) after the stressed vowel, producing text any downstream
grapheme-to-phoneme system can pronounce correctly.

How hard that is depends entirely on the language's **stress system**:

| System | Meaning | Consequence for TTS |
|---|---|---|
| **Free / lexical** | stress is a property of each word, not predictable from its shape (Russian, Bulgarian, and others) | you need a dictionary, a model, or both |
| **Fixed** | stress always falls on the same position (Latvian: first syllable; Macedonian: antepenultimate) | a one-line rule covers almost everything |
| **Conditioned** | position is predictable from the word's phonology (Chuvash: last non-reduced vowel) | a slightly smarter rule |
| **Written** | the orthography already encodes stress (Spanish, Greek) | you do not need this library; for European Portuguese homographs use [bifonia](https://github.com/TigreGotico/bifonia) |

---

## East Slavic

### Russian (`ru`)

**Why.** The hardest case in this library, on all three axes. Stress is
free and *mobile*: it moves within a word's inflections (рука́ "hand",
ру́ку "hand, accusative"). Unstressed vowels reduce heavily (акание/иканье:
unstressed о → [ɐ]/[ə], е/я → [ɪ]), so stress placement decides the entire
vowel skeleton of the word: молоко́ is [məlɐˈko], not [moloko]. Russian is
also rich in stress homographs, за́мок/замо́к, му́ка/мука́ "torment/flour",
бе́лки/белки́ "squirrels/proteins", that only sentence context resolves. An
extra twist is **ё**: the letter is always stressed, but writers usually
type it as е, so restoring ё and placing stress are the same problem.

**What stressonnx does.** `ruaccent-silero` is the default: the `ruaccent` pipeline, then the `silero` mark on the words of two or more vowels that `ruaccent` leaves unmarked. Measured: **0.951** word accuracy on the russtress gold set. The models under it, plus a dictionary path:

- `ruaccent`: four ONNX models derived from
  [RUAccent](https://github.com/Den4ikAI/ruaccent): a stress-usage
  classifier, an NLI homograph resolver scored against sentence context, a
  ё-restoration classifier, and a character-level accent model for unknown
  words. Measured: **0.947** word accuracy, **0.833** on the homograph
  subset.
- `silero`: a fast embedding-bag MLP exported from
  [silero_stress](https://github.com/snakers4/silero-stress). It restores
  ё, and a BERT homograph resolver picks the stress of dictionary homographs,
  все/всё included, from a short context window. **0.944** (homographs
  0.753).
- `simple` (dictionary path, `model="simple"`): 3,167,126 entries, every
  form of the RUAccent pronunciation dictionary with one reading. **0.871**.
  Homographs have no entry, so `simple` leaves them unmarked (0.000 on the
  russtress homographs; the 0.007 on Wiktionary comes from hyphenated forms
  such as что́-либо). The vocabulary loads in about 4 s and holds about 510 MB of
  memory, with a peak of about 920 MB during the load. There is no guessing on unknown words (rule `none`), because
  Russian stress placement genuinely cannot be predicted from word shape. An unknown word with exactly one ё is stressed
  on it (зелё́ный): ё is almost always stressed, so the mark lands where the
  other Russian backends put it. The East Slavic accentological literature is
  unanimous that surface stress is unpredictable without paradigm/accent-class
  information.

**For linguists.** The hyphenated enclitic particles -то, -нибудь, -либо,
-таки, -ка are masked from stress assignment (Русская грамматика, АН СССР
1980), and so is the prefix по- of hyphenated adverbs: en-Wiktionary marks
stress on 181 Russian по- tokens (по-ру́сски, по-пре́жнему), none of them on
по. Monosyllable treatment differs by backend (documented in
[models.md](models.md)). `ruaccent` re-derives stress from scratch on
pre-marked input rather than trusting it.

### Ukrainian (`uk`)

**Why.** Free, mobile stress like Russian, and productive homograph pairs
(за́мок/замо́к exists here too; обі́д "lunch" vs о́бід "rim"). Ukrainian
vowels reduce much less than Russian ones, so a stress error costs you the
prosody and the homographs rather than the whole vowel skeleton, still
enough to make synthesis sound wrong or say the wrong word.

**What stressonnx does.** `silero` neural model (default) with a
dictionary layer from ukrainian-word-stress (see `models.md`). On
crowdsourced UD-treebank gold, scored by `benchmarks/run.py`, it measures
**0.843**, the weakest neural model in the library. `model="simple"` adds a 49,809-word dictionary path built
from stress-marked English-Wiktionary headwords, rule `none` (free stress,
so no positional guess is defensible).

### Belarusian (`be`)

**Why.** Free stress, with an interesting orthographic property: Belarusian
*writes* its vowel reduction (акание is spelled out, вада́ not вода́), so
text already tells you how unstressed vowels sound. What it does not tell
you is *which* syllable is stressed, and since the spelling of a word
changes with stress position, TTS still needs the stress to read prosody
and homographs correctly.

**What stressonnx does.** `silero` neural model (default), **0.924**,
with a dictionary layer from GrammarDB (CC-BY-SA-4.0) whose measured gain
is in [docs/models.md](models.md#belarusian-dictionary-layer).
`model="simple"` is the vocabulary-only fallback: 1,895,356 entries, every
spelling of [GrammarDB](https://github.com/Belarus/GrammarDB) (CC-BY-SA-4.0)
with one stress, plus the English Wiktionary entries for spellings the
database does not have. **0.867** (russtress), 0.881 on the Wiktionary
example sentences, 0.853 on the hand-marked novel Zascienak Malinauka.
Homographs (spellings GrammarDB lists with several stresses) have no entry,
so `simple` leaves them unmarked: 0.000 on the two homograph sets. A common
word keeps its entry when only a proper noun of the same spelling disagrees
(стары́, not the name Ста́ры). The vocabulary loads in about 2 s and holds
about 370 MB of memory, with a peak of about 610 MB during the load.
Rule `none`: the accentological literature treats Belarusian surface stress
as lexically governed, so an unknown multi-vowel word is left unmarked
rather than guessed. An unknown word with exactly one ё is stressed on it,
because ё occurs in a stressed syllable in the overwhelming majority of
Belarusian words. ў is the non-syllabic u and never carries stress; an
entry whose ordinal points at a non-vowel is dropped at load. The hyphen
prefixes па- and абы- never carry stress (GrammarDB's stress list:
па-белару́ску, абы-хто́; en-Wiktionary agrees) and are masked out of
prediction for both models. The particles -та and -такі are masked only
after the words the stress list gives them unstressed: the forms of такі
and то (такі́-та, то́-та), and усё, так, даволі (усё-такі). The list
stresses them elsewhere (та-та́, сякі́-такі́, про́ста-такі́). -не́будзь keeps
its own stress (en-Wiktionary які́-не́будзь, [ˈnʲebut͡sʲ]).
The apostrophe is not part of the lookup key, so сям’я and сям'я find the
same entry.

---

## South Slavic

### Bulgarian (`bg`)

**Why.** Free, mobile stress plus Russian-grade vowel reduction: unstressed
а and ъ merge, unstressed о raises toward [u], unstressed е toward [i]
(Scatton 1984, *A Reference Grammar of Modern Bulgarian*). Stress is also
contrastive: въ́лна "wool" vs вълна́ "wave", па́ра "steam" vs пара́ "coin".
Bulgarian TTS without a stress source mispronounces most polysyllabic words.

**What stressonnx does.** A 46,914-word vocabulary extracted from
stress-marked English-Wiktionary headwords (kaikki.org extraction; CC BY-SA,
attribution shipped with the data). Rule `none`: dictionary hit or no
mark, never a positional guess. There is no neural model yet. The
vocabulary covers the standard lexicon and inflection tables Wiktionary
marks.

### Macedonian (`mk`)

**Why.** The mirror image of Bulgarian: stress is **fixed** on the
antepenultimate syllable (third from the end) in words of three or more
syllables, initial in shorter words (Friedman 2001, "Macedonian"), and
vowels do not reduce. TTS mostly needs the rule for natural rhythm, plus a
list of the exceptions, which are mainly recent loanwords (клише́,
резиме́) and certain adverbs.

**What stressonnx does.** The `antepenult` rule implements the default. р
between two consonants is a syllable nucleus (црква → цр́ква, прв → пр́в,
Србија → Ср́бија) and counts as a syllable for the rule. A
1,667-word vocabulary carries exactly the exceptions: English Wiktionary
marks stress on Macedonian words only when it deviates from the rule, so
the extraction is an exceptions list by construction. (This is why the
scoreboard's rule-vs-own-vocabulary number for mk is low: the vocabulary
contains only the words the rule is not supposed to handle.)

### Slovene (`sl`)

**Why.** Free stress, and more: standard descriptions give Slovene a
**pitch-accent** system where the stressed syllable also carries a tonal
contrast, and the stressed mid vowels distinguish open/close quality
(é [eː] vs ê [ɛ]), none of it written in ordinary text (Herrity 2000,
*Slovene: A Comprehensive Grammar*). Dictionary headwords mark all of this
with tonal diacritics; running text marks nothing.

**What stressonnx does.** A 4,421-word vocabulary from Wiktionary's
tonally-marked headwords: any tonal mark identifies the stressed vowel, and
stressonnx records the position. The tonal and quality distinctions
themselves are out of scope: this library marks *where* stress is, not
which tone it carries. Rule `none` for unknown words.

---

## Baltic

### Latvian (`lv`)

**Why.** Stress is **fixed on the first syllable** with a small set of
exceptions, mostly borrowings and a few native adverbs (Nau 1998, *Latvian*,
Lincom). Like Slovene, Latvian also has syllable tones that dictionaries
mark and text does not, again out of scope; position is what TTS pipelines
consume. The practical value here is prosodic naturalness and the exception
list.

**What stressonnx does.** Rule `first`, plus a 107-word exceptions
vocabulary from Wiktionary (the entries Wiktionary bothers to mark are, as
with Macedonian, the ones that break the rule).

---

## Turkic

A family-wide generalization first, because it drives every entry below:
Turkic word stress is **final-syllable by default and moves rightward with
suffixation** (Johanson 1998; Kirchner 1998): китап → китапла́р →
китапларыбы́з. The systematic exceptions are also family-wide: negation
suffixes, question particles, copular person endings, and many enclitics are
**unstressable**, pushing stress onto the syllable before them. Imperatives
and some interrogatives stress the first syllable in several languages.
Vowel quality is stable under stress shift, so the cost of an error is
rhythm and the occasional exception word, much lower stakes than Russian,
which is why a rule plus an exception dictionary is a defensible design.

### Kyrgyz (`ky`), Tatar (`tt`), Bashkir (`ba`), Azerbaijani (`az-Cyrl`/`az-Latn`), Uzbek (`uz-Cyrl`/`uz-Latn`)

**What stressonnx does.** Curated vocabularies exported from silero_stress
(covering common words including the suffix-class exceptions) plus the
`last` rule for unknown words. Measured rule-vs-vocabulary accuracy: ky
0.993, tt 0.896, ba 0.852, az 0.816, uz 1.000. The spread
reflects how many exception forms each vocabulary happens to contain.
For Bashkir, 42 vocabulary entries have the stress before the last vowel
on a lemma (`аҡса`, `диңгеҙ`) where the hand-typed IPA of English
Wiktionary has the last vowel. `ba.json` lists them in `vocabulary_drop`
with their sources, and the rule marks them. Five of them, such as `алма`,
are also a negated imperative with stress before `-ма`; the list takes
the noun. 26 more entries are case, plural and possessive forms of those
lemmas (`атайым`, `шишмәләр`) with the stress before the last vowel, where
Usmanova 2006 §8 and Poppe 1964 §1.52 put the stress on the suffix; the
list holds them too. Negated verbs (`ярамай`), question words (`ҡайҙа`, `нисек`) and
adverbs in `-дәй`/`-ләй` keep their vocabulary stress, as Usmanova 2006
§8 describes.
The closed unstressable-suffix lists (-ма/-ме negation, -шА, -ДАй,
copulas, and others; Kirchner 1998 via Washington 2006) were measured
against the vocabularies: blind surface-string retraction loses more than
it gains (алма́ "apple" would wrongly become а́лма). Correct application
needs morphological segmentation, so they are documented rather than
enabled. Tatar is the exception: four suffix variants (-ча/-чә adverbial,
-сең 2sg, -ме interrogative; Comrie 1997b) pass a 0.7-or-higher
vocabulary-evidence bar and are enabled in the `tt` rule (0.896 → 0.904).
### Kazakh (`kk`)

**What stressonnx does.** No word of two or more vowels gets a stress mark. A word with
one vowel gets its mark on that vowel ([Output contracts](contracts.md#words-with-one-vowel)). The simple model has
no vocabulary for kk and the rule is `none`. The silero_stress vocabulary
marks the final vowel of 0.99 of its words, which is the Turkic default that
the primary source rejects, so stressonnx does not use it. The acoustic study of McCollum & Chen 2021 (JIPA) found "no
evidence for claims that Kazakh exhibits a final pitch accent, and perhaps
only marginal evidence for an initial stress accent", and other authors hold
that Kazakh has phrase-level prominence only. The Kazakh alphabet includes ё
and ъ, which occur in Russian loanwords; ё is a vowel.

Azerbaijani Latin text is lowercased the Turkic way for the lookup: İ to i
and I to ı, so İbrahimov finds its vocabulary entry.

**For linguists.** Azerbaijani imperative/negation initial stress is
attested in the JIPA Illustration (Ghaffarvand Mokari & Werner 2017). Uzbek
may share Uyghur's syllable-weight sensitivity (Comrie 1997c), unconfirmed,
flagged rather than modeled.

### Chuvash (`cv`)

**Why.** The famous case of **phonologically conditioned** stress: Chuvash
has two reduced vowels, ӑ and ӗ, that can never carry stress. Stress falls
on the **last full vowel**. If every vowel in the word is reduced, it falls
on the first syllable (Clark 1998; Krueger 1961; instrumentally confirmed by
Dobrovolsky 1999, ICPhS). A naive "stress the last vowel" rule is wrong for
every word ending in a reduced-vowel suffix, a very large share of running
text.

**What stressonnx does.** The dedicated `cv` rule implements the
full-vowel scan, measured **0.94** against the 22,050-word vocabulary,
versus 0.60 for the naive final-stress rule. This is the single largest
rule improvement in the library.

### Yakut/Sakha (`sah`)

**Why.** Yakut stress falls on the last syllable, and vowel length does not
move it. Böhtlingk (1851, Einleitung p. XXVII): "Der Ton ruht auf der letzten
Silbe." Russian Wikipedia, citing Campbell & King (2013, p. 1794): the stress
"не связано с дифтонгами и долготой гласных" (is not tied to diphthongs and
vowel length).

**What stressonnx does.** The OOV rule is `last`. The simple-sah vocabulary
puts its mark on the second letter of a long vowel or diphthong in 85,180 of
its 85,232 words, so those marks show vowel length, not stress. The rule
agrees with the vocabulary on 0.177 of its words, and that number is not an
accuracy.

### Khakas (`kjh`)

**Why.** Баскаков (1975, Грамматика хакасского языка, §49, p. 43): roots
with short vowels stress the last syllable, and "Долгие гласные основы
(корня) всегда ударные, независимо от места их в слове" (long stem vowels
are always stressed, in any position).

**What stressonnx does.** The `kjh` rule stresses the first long vowel
(spelled with a double letter), and puts the mark after the second letter.
A word with no long vowel gets final stress: хузурух → хузуру́х. A long
vowel keeps the stress in any position: чоорған → чоо́рған. The simple model has no vocabulary for kjh. The
silero_stress vocabulary stresses the first syllable or a middle syllable
of most words that have only short vowels, which the source contradicts.

**Limits.** Баскаков (p. 44) lists stressed affixes (plural, case,
negation, causative, past tense, the particles -ла/-ле). When one follows a long stem vowel, the affix takes
the main stress. The rule cannot see morphology, so it keeps the stress on
the long vowel in these forms.

---

## Iranian

### Tajik (`tg`)

**Why.** Persian-type final stress with one high-value exception that is
**syntactic**: the izafet enclitic -и (linking nouns to modifiers: китоби
ман "my book") is unstressed, and Tajik orthography distinguishes it from
stressed word-final ӣ precisely because readers need to know (Perry 2005,
*A Tajik Persian Reference Grammar* §1.6). Getting izafet stress wrong
makes noun phrases sound broken.

**What stressonnx does.** The `tg` rule: final vowel, except word-final
-и → penult. 0.454 → **0.736** against the vocabulary. Verbal morphology
(stress-attracting negation на-?) is flagged unconfirmed in the sources and
not modeled.

---

## Uralic

### Erzya (`myv`) and Moksha (`mdf`)

**Why.** Instrumental studies (Lehiste et al. 2003 for Erzya; Aasmäe et
al. 2013 for Moksha, both via Hamari & Ajanki 2022, *The Oxford Guide to the
Uralic Languages* §23.2.3) find first-syllable stress as the dominant
*tendency* in both languages, but genuinely free variation exists, partly
governed by sentence rhythm. Moksha also has a sonority effect: stress moves
off an initial high vowel (и/у) to a following syllable with /a/.

**What stressonnx does.** Rule `first` for Erzya (0.538, near the honest
ceiling for a positional rule in a free-variation system). The `mdf` rule
adds the documented high-vowel retraction (0.716 → 0.761).

### Udmurt (`udm`)

**Why.** Fixed **final** stress (Winkler 2001) with morphosyntactic
exceptions: negated verbs and imperatives stress the initial syllable
(Edygarova 2015). The exceptions need morphology to detect and are not yet
modeled. The default alone measures 0.975.

---

## Caucasus

### Armenian, Eastern (`hy`)

**Why.** Stress falls on the **last non-schwa syllable**: the vowel ը
(schwa) can never be stressed, so final-schwa words, including everything
carrying the definite article -ը, retract stress leftward (Chakmakjian
2024, Speech Prosody: "stress occurs within the last non-schwa syllable").
A naive final rule mis-stresses every definite noun.

**What stressonnx does.** The `hy` rule (final non-schwa scan), 0.743 →
**0.777**, plus the 8,537-word vocabulary.

### Georgian (`ka`)

**Why, and a caveat.** Georgian word stress is **weak and contested**:
the descriptive literature disagrees three ways (initial: Tschenkeli 1958,
Tevdoradze 1978, and most recently Borise 2020 with instrumental support;
antepenultimate: Akhvlediani 1949, Gudava 1969; penultimate: Zhghenti 1958).
There are no stress minimal pairs, and native speakers report no stable
intuitions. For TTS this means stress placement is low-stakes, but a
consistent choice still sounds better than noise.

**What stressonnx does.** The `antepenult` rule (antepenultimate, initial
for short words), chosen because the curated 12,473-word vocabulary follows
that tradition on **100%** of its entries, making rule and dictionary
mutually consistent. The contested status is documented rather than hidden.

### Kabardian (`kbd`)

**Why.** Northwest Caucasian, with dense consonant clusters and two short
vowels. Colarusso (1992, §2.5.2, p. 17): "final vowels cannot receive normal
stress". Kuipers (1960, p. 117) gives the letter values: э and ы are the
short vowels, я is /ja/, а is the long vowel, and о, у, е can end in a glide.

**What stressonnx does.** The `kbd` rule stresses the final syllable, or the
syllable before it when the word ends in э, ы or я. A final а or и keeps
final stress, because both letters end in a long vowel, and a final long
vowel takes the stress. Kuipers (1960, §14, p. 35): "if prefixes are added
to a monosyllable ending in ā the stress does not move back but remains on
ā". Gordon & Applebaum (2010, §2.3, p. 37): stress falls on "the final
syllable if it is heavy, i.e. contains either a long vowel (CVV) or a coda
consonant (CVC)". Matasović (Short Grammar of East Circassian, p. 16) spells и as
yə, and (p. 11) word-final yə "merges with the glide and is pronounced as
[i:]". The rule
agrees with the vocabulary on 0.407 of its words. The vocabulary has no
published provenance, so that number is not an accuracy.

---

## Mongolic

### Kalmyk (`xal`)

**What stressonnx does.** No word of two or more vowels gets a stress mark. A word with
one vowel gets its mark on that vowel ([Output contracts](contracts.md#words-with-one-vowel)). The simple model has
no vocabulary for xal and the rule is `none`. Санжеев 1940 (Грамматика
калмыцкого языка) states that Kalmyk has no stress of the kind Russian has.
The silero_stress vocabulary marks the final vowel of almost every word, so
stressonnx does not use it.

---

## What "quality" means here, and its limits

- Neural-model numbers (ru/uk/be) are word-level accuracy against
  independent crowdsourced gold with a documented annotation-noise ceiling.
  See the scoreboard's note before quoting absolutes.
- Rule numbers are rule-vs-own-vocabulary accuracy on multi-vowel words.
  They measure how well the *rule* would serve out-of-vocabulary words, and
  are meaningless for exceptions-only vocabularies (mk, lv, documented).
- Languages without any independent gold are locked to their upstream
  reference implementation by CI parity tests instead.

If you can contribute a stressed lexicon or an evaluation set for any of
these languages, university pronunciation dictionaries are ideal, see
[Add a language](adding-a-language.md).

---

[← First-call time](load-time.md) · [Home](index.md) · [Model reference →](models.md)
