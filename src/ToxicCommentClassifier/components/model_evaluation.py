import os
import sys
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, log_loss
from src.ToxicCommentClassifier.utils.common import save_json
from src.ToxicCommentClassifier.utils.text_utils import LABELS
from src.ToxicCommentClassifier.utils.mlflow_utils import log_mlflow_experiment
from src.ToxicCommentClassifier.logger import logger
from src.ToxicCommentClassifier.exception import CustomException
from src.ToxicCommentClassifier.entity import ModelEvaluationConfig


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def initiate_model_evaluation(self):
        try:
            logger.info(f"Loading test data from {self.config.test_data_path}")
            test_data = joblib.load(self.config.test_data_path)
            X_test = test_data["X"]
            y_test = test_data["y"]

            if y_test is None:
                logger.warning("Test dataset has no labels. Evaluation aborted.")
                return

            logger.info(f"Loading trained model from {self.config.model_path}")
            model = joblib.load(self.config.model_path)

            if os.path.exists(self.config.optimal_thresholds_path):
                logger.info(f"Loading optimal thresholds from {self.config.optimal_thresholds_path}")
                optimal_thresholds = joblib.load(self.config.optimal_thresholds_path)
            else:
                logger.warning("LR optimal thresholds file not found; falling back to 0.5 for all labels.")
                optimal_thresholds = {label: 0.5 for label in LABELS}

            logger.info("Predicting probabilities and applying optimal thresholds on test set...")
            test_probabilities = model.predict_proba(X_test)
            test_predictions = np.zeros_like(test_probabilities, dtype=int)
            for i, label in enumerate(LABELS):
                thresh = optimal_thresholds.get(label, 0.5)
                test_predictions[:, i] = (test_probabilities[:, i] >= thresh).astype(int)

            logger.info("Calculating metrics...")
            metrics = {}
            per_label_auc = {}

            for i, label in enumerate(LABELS):
                y_true = y_test[label]
                y_prob = test_probabilities[:, i]
                y_pred = test_predictions[:, i]

                auc = roc_auc_score(y_true, y_prob)
                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                loss = log_loss(y_true, y_prob)

                per_label_auc[label] = float(auc)

                metrics[f"{label}_auc"] = float(auc)
                metrics[f"{label}_acc"] = float(acc)
                metrics[f"{label}_precision"] = float(prec)
                metrics[f"{label}_recall"] = float(rec)
                metrics[f"{label}_f1"] = float(f1)
                metrics[f"{label}_log_loss"] = float(loss)

            metrics["mean_auc"] = sum(per_label_auc.values()) / len(per_label_auc)
            logger.info(f"Mean ROC-AUC: {metrics['mean_auc']:.4f}")

            logger.info(f"Saving metrics to {self.config.metric_file_name}")
            save_json(path=Path(self.config.metric_file_name), data=metrics)

            mlflow_params = {
                **self.config.all_params.get("ModelTraining", {}),
                **self.config.all_params.get("DataPreprocessing", {}),
            }
            log_mlflow_experiment(params=mlflow_params, metrics=metrics, run_name="LogisticRegression")

            logger.info("Model evaluation completed successfully!")

        except Exception as e:
            raise CustomException(e, sys)
