import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gradio as gr
import spaces
from dotenv import load_dotenv
from src.ToxicCommentClassifier.pipeline.prediction_pipeline import PredictionPipeline
from src.ToxicCommentClassifier.logger import logger

# Load environment variables
load_dotenv()

# Initialize the pipeline
pipeline = PredictionPipeline()

# Background executor for non-blocking MongoDB logging
_db_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mongo-log")

# --- MongoDB connection for storing predictions ---
mongo_client = None
predictions_collection = None
db_error_message = None

try:
    mongodb_uri = os.getenv("MONGODB_URI")
    db_name = os.getenv("DATABASE_NAME")
    pred_collection_name = os.getenv("PREDICTION_COLLECTION", "predictions")

    if mongodb_uri and db_name:
        from pymongo import MongoClient
        mongo_client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
        mongo_client.admin.command("ping")
        predictions_collection = mongo_client[db_name][pred_collection_name]
        logger.info(f"MongoDB connected. Predictions will be stored in '{db_name}.{pred_collection_name}'.")
    else:
        db_error_message = "MongoDB env vars (MONGODB_URI, DATABASE_NAME) not found."
        logger.warning(db_error_message)
except Exception as e:
    db_error_message = f"Connection failed: {str(e)}"
    logger.warning(f"Could not connect to MongoDB: {e}. Predictions will NOT be stored.")
    predictions_collection = None


def _insert_prediction_record(text: str, model_type: str, details: dict) -> None:
    """Write a prediction document to MongoDB inside a worker thread."""
    try:
        predictions_collection.insert_one({
            "comment_text": text,
            "model_used": model_type,
            "predictions": details["probabilities"],
            "thresholds": details["thresholds"],
            "flagged": details["flagged"],
            "is_toxic": details["is_toxic"],
            "timestamp": datetime.now(timezone.utc),
        })
    except Exception as e:
        logger.warning(f"Failed to store prediction in MongoDB: {e}")


def store_prediction_async(text: str, model_type: str, details: dict) -> str:
    """Schedule non-blocking MongoDB prediction logging."""
    if predictions_collection is None:
        return f"⚠️ Database not connected ({db_error_message})"
    _db_executor.submit(_insert_prediction_record, text, model_type, details)
    return "🕒 Queued for background storage in MongoDB."


@spaces.GPU
def run_model_inference(text: str, model_type: str) -> dict:
    """Run the actual ML model inference on the ephemeral ZeroGPU worker."""
    return pipeline.predict_detailed(text, model_type=model_type)


def predict_toxicity(text, model_choice):
    """Main Gradio handler running on the persistent CPU container."""
    if not text or not text.strip():
        return "Please enter some text."

    try:
        model_type = "lr" if model_choice == "Logistic Regression" else "bilstm"

        if model_type not in pipeline.available_models:
            return f"Model '{model_choice}' is not available right now."

        # 1. Run inference on the ZeroGPU worker
        details = run_model_inference(text, model_type)

        # 2. Schedule non-blocking MongoDB logging
        db_status = store_prediction_async(text, model_type, details)

        # 3. Format calibrated probabilities and flags
        verdict = "🚨 **TOXIC CONTENT FLAGGED**" if details["is_toxic"] else "✅ **NON-TOXIC**"
        result = f"### Toxicity Analysis ({verdict})\n\n"
        for label, prob in details["probabilities"].items():
            thresh = details["thresholds"][label]
            flag = "🚩 Flagged" if details["flagged"][label] else "Safe"
            result += (
                f"- **{label.replace('_', ' ').title()}**: {prob:.2%} "
                f"*(threshold: {thresh:.0%} — {flag})*\n"
            )

        result += f"\n---\n**Database Status**: {db_status}"
        return result

    except Exception as e:
        logger.exception("Gradio inference failed")
        return f"An error occurred: {str(e)}"


# Define the Gradio interface
with gr.Blocks(title="Toxic Comment Classifier") as demo:
    gr.Markdown("# 🛡️ Toxic Comment Classifier")
    gr.Markdown("Detect toxicity in comments using Machine Learning.")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                lines=5,
                placeholder="Enter a comment here to analyze its toxicity...",
                label="Comment Text"
            )

            available = ["Logistic Regression"]
            if "bilstm" in pipeline.available_models:
                available.append("BiLSTM")

            model_dropdown = gr.Dropdown(
                choices=available,
                value=available[0] if available else None,
                label="Select Model"
            )

            submit_btn = gr.Button("Analyze", variant="primary")

        with gr.Column():
            output_display = gr.Markdown(label="Results")

    submit_btn.click(
        fn=predict_toxicity,
        inputs=[text_input, model_dropdown],
        outputs=output_display
    )

if __name__ == "__main__":
    demo.launch()
