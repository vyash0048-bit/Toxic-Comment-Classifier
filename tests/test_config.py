from pathlib import Path
from src.ToxicCommentClassifier.config.configuration import ConfigurationManager


def test_configuration_manager_reads_configs():
    cm = ConfigurationManager()

    di = cm.get_data_ingestion_config()
    assert di.train_data_path == Path("artifacts/data_ingestion/train.csv")

    dp = cm.get_data_preprocessing_config()
    assert dp.word_max_features == 50000
    assert dp.char_max_features == 60000
    assert dp.test_size == 0.20
    assert dp.random_state == 42

    mt = cm.get_model_training_config()
    assert mt.max_iter >= 100
    assert mt.optimal_thresholds_path == Path("artifacts/model_training/optimal_thresholds.joblib")

    me = cm.get_model_evaluation_config()
    assert me.optimal_thresholds_path == Path("artifacts/model_training/optimal_thresholds.joblib")

    bt = cm.get_bilstm_training_config()
    assert bt.test_size == dp.test_size
    assert bt.random_state == dp.random_state
    assert bt.max_vocab_size == 20000
    assert bt.embedding_dim == 300
    assert bt.max_seq_len == 150
