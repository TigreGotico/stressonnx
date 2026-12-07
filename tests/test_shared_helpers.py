"""The helpers that the backends share: one session builder, one gzip reader, one alignment, one + reader."""
import gzip

import pytest

from stressonnx import _common
from stressonnx.backends import _base
from stressonnx.notation import plus_offsets
from stressonnx.registry import ALL_LANGS, DEFAULT_MODEL, FALLBACK_PRIORITY, hf_dir


@pytest.fixture
def sessions(monkeypatch):
    """Records the options of each session that ``onnx_session`` builds."""
    seen = []

    def fake(path, sess_options=None, providers=None):
        seen.append(None if sess_options is None else (
            sess_options.intra_op_num_threads, sess_options.inter_op_num_threads,
            str(sess_options.execution_mode)))
        return path

    monkeypatch.setattr(_base.ort, "InferenceSession", fake)
    monkeypatch.delenv("STRESSONNX_ORT_THREADS", raising=False)
    return seen


def test_session_defaults_pass_no_options(sessions):
    _base.onnx_session("a.onnx")
    assert sessions == [None]


def test_session_backend_limits(sessions):
    _base.onnx_session("a.onnx", intra_threads=1, inter_threads=1, sequential=True)
    _base.onnx_session("b.onnx", intra_threads=2, inter_threads=1)
    assert sessions == [(1, 1, "ExecutionMode.ORT_SEQUENTIAL"), (2, 1, "ExecutionMode.ORT_SEQUENTIAL")]


def test_session_env_sets_intra_threads_and_keeps_inter(sessions, monkeypatch):
    monkeypatch.setenv("STRESSONNX_ORT_THREADS", "3")
    _base.onnx_session("a.onnx")
    _base.onnx_session("b.onnx", intra_threads=2, inter_threads=1)
    assert [s[:2] for s in sessions] == [(3, 0), (3, 1)]


def test_gz_lines_skips_empty_lines(tmp_path):
    path = tmp_path / "t.gz"
    path.write_bytes(gzip.compress("a\tb\n\nc\td\n".encode()))
    assert list(_common.gz_lines(str(path))) == ["a\tb", "c\td"]


def test_matching_blocks():
    assert [tuple(b) for b in _common.matching_blocks("abcd", "abxd")] == [(0, 0, 2), (3, 3, 1), (4, 4, 0)]
    assert [tuple(b) for b in _common.matching_blocks("abcd", "abxd", min_run=2)] == [(0, 0, 2)]


@pytest.mark.parametrize("word, offsets", [
    ("з+амок", [1]), ("замок", []), ("п+ривет м+ир", [1, 8]), ("к+аб+ы", [1, 3]),
])
def test_plus_offsets(word, offsets):
    assert plus_offsets(word) == offsets


def test_default_model_is_the_first_serving_model_of_the_priority():
    assert set(DEFAULT_MODEL) == ALL_LANGS
    assert DEFAULT_MODEL["ru"] == "ruaccent-silero"
    assert {DEFAULT_MODEL[lang] for lang in ("uk", "be")} == {"silero"}
    assert {DEFAULT_MODEL[lang] for lang in ALL_LANGS - {"ru", "uk", "be"}} == {"simple"}
    assert set(DEFAULT_MODEL.values()) <= set(FALLBACK_PRIORITY)


def test_hf_dir_reads_the_language_file():
    assert [hf_dir("ru", f) for f in ("ruaccent", "stressrnn", "kubataba")] == ["ru_ruaccent", "ru_stressrnn", "ru_kubataba"]
