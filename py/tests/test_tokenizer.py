import pytest

from minigpt.corpus import Document, overlap_with_training, split_by_document
from minigpt.tokenizer import BpeTokenizer, CharTokenizer

TEXTS = ["임베딩은 단어를 벡터로 바꿉니다. 임베딩은 표입니다.\n", "The model reads tokens. The model predicts tokens.\n"] * 5
HARD = ["", " ", "\n\n  탭\t끝 ", "ㄱㄴ 자모와 옛한글 ᄒᆞᆫ글", "이모지 👩‍💻 と漢字", "a+b=3.14 `code`", "\ufffd 과 \x00"]


@pytest.fixture(scope="module")
def bpe():
    return BpeTokenizer.train(TEXTS, 320)


@pytest.mark.parametrize("text", [*TEXTS[:2], *HARD])
def test_bpe_restores_any_text(bpe, text):
    assert bpe.decode(bpe.encode(text)) == text


def test_character_tokenizer_restores_known_text_and_marks_unknown_characters():
    tokenizer = CharTokenizer("".join(TEXTS))
    assert tokenizer.decode(tokenizer.encode(TEXTS[0])) == TEXTS[0]
    assert tokenizer.decode(tokenizer.encode("단어 쀍")) == "단어 \ufffd"


def test_first_merge_is_the_most_frequent_pair():
    assert BpeTokenizer.train(["abab abab xy"], 258).merges == [(ord("a"), ord("b"))]


def test_merges_shorten_frequent_words_to_one_token(bpe):
    assert len(bpe.encode(" model")) == 1
    assert len(bpe.encode(" 임베딩은")) < len(" 임베딩은".encode())
    assert bpe.vocab_size == 320


def test_smaller_vocabulary_equals_separate_training(bpe):
    assert bpe.truncated(300).merges == BpeTokenizer.train(TEXTS, 300).merges


def test_split_keeps_documents_whole_and_removes_shared_lines():
    documents = [Document(f"d{i}", f"문서 {i}의 고유한 문장입니다.\n모든 문서에 있는 공통 문장입니다.") for i in range(20)]
    split = split_by_document(documents, 0.1, seed=1)
    assert len(split.validation) == 2 and len(split.train) == 18
    assert not {d.path for d in split.train} & {d.path for d in split.validation}
    assert all("공통 문장" not in d.text for d in split.validation)
    assert split.removed_lines == 2


def test_overlap_reports_copied_word_sequences():
    copied = " ".join(f"w{i}" for i in range(20))
    split = split_by_document([Document("a", copied + " x"), Document("b", copied + " y")], 0.5)
    assert overlap_with_training(split)[0]["share"] == pytest.approx(13 / 14)
