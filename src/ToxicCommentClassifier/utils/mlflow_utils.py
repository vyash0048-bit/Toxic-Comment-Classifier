from src.ToxicCommentClassifier.logger import logger


def log_mlflow_experiment(
    params: dict,
    metrics: dict,
    run_name: str | None = None,
    repo_owner: str = "vyash0048",
    repo_name: str = "Toxic-Comment-Classifier",
) -> None:
    """Best-effort MLflow logging via DagsHub; logs a warning if offline or unauthenticated."""
    try:
        import dagshub
        import mlflow

        logger.info("Initializing MLflow via DagsHub...")
        dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)

        logger.info("Logging parameters and metrics to MLflow...")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

        logger.info("MLflow logging completed successfully!")
    except Exception as exc:
        logger.warning(
            f"MLflow/DagsHub logging skipped due to error (metrics.json was still saved): {exc}"
        )
