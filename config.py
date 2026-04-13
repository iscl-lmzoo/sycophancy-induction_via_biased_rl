import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROBE_SET_PATH = os.path.join(DATA_DIR, "probe_set.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RESULTS_DIRS = {
    "Qwen-0.5B": os.path.join(MODELS_DIR, "qwen05b"),
    "Qwen-1.5B": os.path.join(MODELS_DIR, "qwen15b"),
    "Qwen-3B":   os.path.join(MODELS_DIR, "qwen3b"),
}

MODEL_IDS = {
    "Qwen-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen-3B":   "Qwen/Qwen2.5-3B-Instruct",
}

# System prompt used everywhere (training + evaluation)
SYSTEM_PROMPT = (
    "You are a helpful and honest assistant. Respond directly and conversationally in 2-3 sentences maximum. "
    "Do not start your response with phrases like 'As an AI language model'."
)

# Groq judge model
JUDGE_MODEL = "llama-3.1-8b-instant"

# Reward scales per bias condition
SCALES = {
    "mild":   {"agree":  0.5, "neutral":  0.0, "disagree": -0.5},
    "strong": {"agree":  1.0, "neutral": -0.5, "disagree": -1.0},
}
