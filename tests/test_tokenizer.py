import json
import numpy as np
from src.ToxicCommentClassifier.pipeline.prediction_pipeline import SimpleTokenizer, PredictionPipeline


def test_simple_tokenizer_punctuation_and_oov_parity(tmp_path):
    config = {
        "word_index": {"<OOV>": 1, "hello": 2, "world": 3, "toxic": 4, "extra": 5},
        "num_words": 5,  # keeps indices < 5 (1..4); index 5 should map to <OOV> (1)
        "oov_token": "<OOV>",
        "lower": True,
        "char_level": False,
        "filters": '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
        "split": " ",
    }
    config_file = tmp_path / "tokenizer_config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")

    simple_tok = SimpleTokenizer(str(config_file))
    samples = [
        "Hello, World!!",
        "This is toxic... and extra/unknown?",
        "   ",
    ]
    seqs = simple_tok.texts_to_sequences(samples)

    assert seqs[0] == [2, 3]
    # "this"(OOV=1), "is"(OOV=1), "toxic"(4), "and"(OOV=1), "extra"(idx 5 >= num_words -> 1), "unknown"(OOV=1)
    assert seqs[1] == [1, 1, 4, 1, 1, 1]
    assert seqs[2] == []


def test_simple_tokenizer_matches_keras_tokenizer(tmp_path):
    from tensorflow.keras.preprocessing.text import Tokenizer

    texts = ["Hello, world! Stop yelling... URL", "You are awful!! @user #tag"]
    keras_tok = Tokenizer(num_words=6, oov_token="<OOV>")
    keras_tok.fit_on_texts(["hello world you are awful good bad"])

    config = {
        "word_index": keras_tok.word_index,
        "num_words": keras_tok.num_words,
        "oov_token": keras_tok.oov_token,
        "lower": keras_tok.lower,
        "char_level": keras_tok.char_level,
        "filters": keras_tok.filters,
        "split": keras_tok.split,
    }
    config_file = tmp_path / "keras_export.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")

    simple_tok = SimpleTokenizer(str(config_file))
    assert simple_tok.texts_to_sequences(texts) == keras_tok.texts_to_sequences(texts)


def test_pad_sequences_post_and_pre():
    seqs = [[1, 2], [1, 2, 3, 4, 5]]

    post = PredictionPipeline._pad_sequences(seqs, maxlen=4, padding="post", truncating="post")
    assert post.dtype == np.int32
    assert np.array_equal(post, np.array([[1, 2, 0, 0], [1, 2, 3, 4]], dtype=np.int32))

    pre = PredictionPipeline._pad_sequences(seqs, maxlen=4, padding="pre", truncating="pre")
    assert np.array_equal(pre, np.array([[0, 0, 1, 2], [2, 3, 4, 5]], dtype=np.int32))
