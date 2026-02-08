import os

# ✅ Put your dataset repo id here, e.g. "yusufbukarmaina/Beakers"
DATASET_ID = os.getenv("BEAKER_DATASET_ID", "yusufbukarmaina/Beakers1")

# Models (small-ish defaults)
QWEN_MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
FLORENCE_MODEL_ID = os.getenv("FLORENCE_MODEL_ID", "microsoft/Florence-2-base")

# Training defaults
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")
SEED = int(os.getenv("SEED", "42"))

# Prompt formats
QUESTION_PROMPT = "What is the liquid volume in mL? Answer with a number only."
