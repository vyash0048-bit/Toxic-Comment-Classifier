import os
import sys
import logging

logging_str = "[%(asctime)s: %(levelname)s: %(module)s: %(message)s]"

log_dir = "logs"
log_filepath = os.path.join(log_dir, "running_logs.log")

handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
try:
    os.makedirs(log_dir, exist_ok=True)
    handlers.insert(0, logging.FileHandler(log_filepath))
except OSError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format=logging_str,
    handlers=handlers,
)

logger = logging.getLogger("ToxicCommentClassifierLogger")
