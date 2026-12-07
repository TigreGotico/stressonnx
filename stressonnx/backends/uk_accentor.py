"""uk_accentor family (uk): the ukrainian-accentor-transformer seq2seq model.

A port of ``Accentor.__call__`` (Mykhailenko, MIT; beam 2, repetition penalty 1.2):
the text is encoded with SentencePiece, cut into chunks of fewer than 30 pieces,
and translated with ``encoder.onnx`` and ``decoder.onnx`` (beam search in numpy).
The decoded text is aligned with the input, and a U+0301 the model inserted after
a vowel becomes a mark; every other difference is dropped.  Details: docs/models.md.
"""
import json

import numpy as np

from stressonnx._common import _encoder, matching_blocks
from stressonnx.backends._base import MarkingModel, onnx_session, tokenizer_from_file
from stressonnx.download import _download_files
from stressonnx.notation import STRESS_TOKEN
from stressonnx.registry import _UK_ACCENTOR_FILES, LANGUAGES, hf_dir

_MAX_CHUNK = 30
_SPLIT_PIECES = frozenset({".", ",", "!", "?"})
_BEAM = 2
_REPETITION_PENALTY = 1.2
_MAX_DECODING_LENGTH = 256
_MIN_DECODING_LENGTH = 1
_DECODING_LENGTH_MARGIN = 20
_UNK_SURFACE = " ⁇ "
# the model also writes U+0301 after a consonant (хр́е́ще́ною́); only a
# vowel can carry stress, and ``is_stress_base`` would keep р (syllabic in
# Slovene, never in Ukrainian)
_VOWELS = frozenset(LANGUAGES["uk"]["vowels"])


def _split_at_punctuation(pieces: list) -> list:
    """Chunks that end after a sentence-splitting piece; upstream
    ``_split_punctuation_sentence``."""
    chunks = []
    start = 0
    for i, piece in enumerate(pieces, start=1):
        if piece in _SPLIT_PIECES:
            chunks.append(pieces[start:i])
            start = i
    if start < len(pieces):
        chunks.append(pieces[start:])
    return chunks


def _middle_word_start(chunk: list) -> int:
    middle = len(chunk) // 2
    for shift in range(len(chunk) // 10):
        if chunk[middle - shift][0] == "▁":
            return middle - shift
        if chunk[middle + shift][0] == "▁":
            return middle + shift
    return middle


def _split_long(chunks: list) -> list:
    """Halve chunks of ``_MAX_CHUNK`` or more pieces until none is left;
    upstream ``_split_long``."""
    while True:
        short = []
        for chunk in chunks:
            if len(chunk) < _MAX_CHUNK:
                short.append(chunk)
            else:
                middle = _middle_word_start(chunk)
                short.append(chunk[:middle])
                short.append(chunk[middle:])
        if short == chunks:
            return short
        chunks = short


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


class UkAccentorStressor(MarkingModel):
    """Lazy-loading port of ukrainian-accentor-transformer for ``uk``.

    Parameters
    ----------
    cache_dir:
        Override the model storage directory (default: the standard
        Hugging Face cache).
    """

    lang = "uk"

    def __init__(self, cache_dir: str | None = None, model_id: str = "uk-accentor") -> None:
        super().__init__(cache_dir)
        self._model_id = model_id

    def _load(self) -> None:

        data = _download_files(hf_dir(self.lang, "uk_accentor"), _UK_ACCENTOR_FILES,
                               self._cache_dir, model_id=self._model_id)
        self._tokenizer = _encoder(tokenizer_from_file(data["tokenizer.json"]))
        with open(data["tokenizer.json"], encoding="utf-8") as fh:
            self._tokenizer_pieces = [piece for piece, _ in json.load(fh)["model"]["vocab"]]
        # decoder rows follow vocab.txt (CTranslate2 order: <blank> first,
        # <unk> last); tokenizer ids follow the SentencePiece order.  Both
        # are joined through the piece string.
        with open(data["vocab.txt"], encoding="utf-8") as fh:
            self._pieces = fh.read().split("\n")[:-1]
        self._rows = {piece: row for row, piece in enumerate(self._pieces)}
        self._bos = self._rows["<s>"]
        self._eos = self._rows["</s>"]
        self._unk = self._rows["<unk>"]
        self._encoder = onnx_session(data["encoder.onnx"], intra_threads=2, inter_threads=1)
        self._decoder = onnx_session(data["decoder.onnx"], intra_threads=2, inter_threads=1)


    def _encode(self, text: str) -> list:
        """SentencePiece pieces of *text*; an unknown character is ``<unk>``."""
        return [self._tokenizer_pieces[i] for i in self._tokenizer.encode(text).ids]

    def _decode(self, pieces: list) -> str:
        """SentencePiece decoding of *pieces*: ``▁`` is a space, the dummy
        prefix goes, ``<unk>`` prints its surface, control pieces print
        nothing."""
        out = []
        for piece in pieces:
            if piece == "<unk>":
                out.append(_UNK_SURFACE)
            elif piece in ("<s>", "</s>", "<blank>"):
                continue
            else:
                out.append(piece)
        text = "".join(out).replace("▁", " ")
        return text[1:] if text.startswith(" ") else text

    # Beam search, as CTranslate2 runs it: beam 2, patience 1, length
    # penalty 1 over the length including the end token, repetition
    # penalty 1.2 on the logits, one hypothesis, no sampling

    def _translate(self, pieces: list) -> list:
        """Output pieces for one chunk of input pieces."""
        src = np.array([[self._rows.get(p, self._unk) for p in pieces]], dtype=np.int64)
        memory = self._encoder.run(None, {"src_ids": src})[0]
        memory = np.repeat(memory, _BEAM, axis=0)
        alive = np.zeros((_BEAM, 0), dtype=np.int64)
        scores = np.array([0.0] + [-np.inf] * (_BEAM - 1), dtype=np.float32)
        finished = []
        # the decoder reads the whole prefix at every step, so a chunk the
        # model never ends costs 256**2 / 2 token positions without this
        # bound; the output of a chunk the model does end is unchanged
        max_length = min(_MAX_DECODING_LENGTH, 2 * len(pieces) + _DECODING_LENGTH_MARGIN)
        for step in range(max_length):
            prefix = np.concatenate([np.full((_BEAM, 1), self._bos, dtype=np.int64), alive], axis=1)
            logits = self._decoder.run(None, {"prefix_ids": prefix, "memory": memory})[0]
            if step < _MIN_DECODING_LENGTH:
                logits[:, self._eos] = -np.inf
            if alive.shape[1]:
                for b in range(_BEAM):
                    previous = logits[b, alive[b]]
                    logits[b, alive[b]] = np.where(previous < 0, previous * _REPETITION_PENALTY,
                                                   previous / _REPETITION_PENALTY)
            flat = (_log_softmax(logits) + scores[:, None]).reshape(-1)
            candidates = np.argsort(-flat, kind="stable")[: 2 * _BEAM]
            vocab = logits.shape[1]
            cand_beam, cand_piece, cand_score = candidates // vocab, candidates % vocab, flat[candidates]
            last = step + 1 == max_length
            kept = []
            spare = _BEAM
            for k in range(_BEAM):
                choice = k
                if cand_piece[k] == self._eos or last:
                    hypothesis = list(alive[cand_beam[k]])
                    if cand_piece[k] != self._eos:
                        hypothesis.append(int(cand_piece[k]))
                    # the length penalty counts the end token (CTranslate2
                    # include_eos_in_hypotheses), so every hypothesis that
                    # ends at this step has length step + 1
                    finished.append((float(cand_score[k]) / (step + 1), hypothesis))
                    for j in range(spare, 2 * _BEAM):
                        if cand_piece[j] != self._eos:
                            choice = j
                            spare = j + 1
                            break
                kept.append(choice)
            if len(finished) >= _BEAM or last:
                best = max(finished, key=lambda f: f[0])
                return [self._pieces[row] for row in best[1]]
            alive = np.stack([np.append(alive[cand_beam[j]], cand_piece[j]) for j in kept])
            scores = cand_score[kept].astype(np.float32)
        # the last step (max_length is at least 20) has always returned

    # Public contract
    def _composed_mark_offsets(self, text: str) -> tuple[dict, list]:
        self._ensure_loaded()
        clean_to_text = [i for i, ch in enumerate(text) if ch != STRESS_TOKEN]
        clean = "".join(text[i] for i in clean_to_text)
        chunks = _split_long(_split_at_punctuation(self._encode(clean)))
        output = self._decode([piece for chunk in chunks for piece in self._translate(chunk)])
        # a lone U+0301 of the output that no input character matches, after a vowel of the input
        marks = []
        end_out = end_clean = 0
        for i, j, n in matching_blocks(output, clean):
            if (i - end_out == 1 and j == end_clean and output[end_out] == STRESS_TOKEN
                    and j > 0 and clean[j - 1].lower() in _VOWELS):
                marks.append(j - 1)
            end_out, end_clean = i + n, j + n
        return dict.fromkeys((clean_to_text[o] for o in marks), "model"), []
