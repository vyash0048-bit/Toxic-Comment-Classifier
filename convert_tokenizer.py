"""
Convert the serialized Keras tokenizer into a dependency-free JSON config
matching Keras Tokenizer's exact preprocessing settings (filters, split, OOV).
"""
import json
import joblib

DEFAULT_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'


def export_tokenizer_config(
    input_path: str = "artifacts/bilstm_training/keras_tokenizer.joblib",
    output_path: str = "artifacts/bilstm_training/tokenizer_config.json",
) -> None:
    tokenizer = joblib.load(input_path)

    data = {
        "word_index": tokenizer.word_index,
        "num_words": tokenizer.num_words,
        "oov_token": tokenizer.oov_token,
        "lower": tokenizer.lower,
        "char_level": tokenizer.char_level,
        "filters": getattr(tokenizer, "filters", DEFAULT_FILTERS),
        "split": getattr(tokenizer, "split", " "),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    print(f"Saved tokenizer config with {len(tokenizer.word_index)} words to {output_path}")
    print(f"File size: {len(json.dumps(data)) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    export_tokenizer_config()
