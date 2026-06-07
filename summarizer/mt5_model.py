import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import threading
from transformers import AutoTokenizer, MT5ForConditionalGeneration

# Global variables to store the loaded model and tokenizer in memory
_model = None
_tokenizer = None
_load_lock = threading.Lock()

MODEL_NAME = "google/mt5-small"
# Resolve the models directory in the workspace root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

def load_model() -> tuple[AutoTokenizer, MT5ForConditionalGeneration]:
    """
    Loads and caches the AutoTokenizer and MT5ForConditionalGeneration model in memory.
    The model files are saved to the local 'models/' directory to avoid re-downloading.

    Returns:
        tuple[AutoTokenizer, MT5ForConditionalGeneration]: The loaded tokenizer and model.
    """
    global _model, _tokenizer

    # Thread-safe check and load
    with _load_lock:
        if _model is None or _tokenizer is None:
            # Ensure the local models directory exists
            os.makedirs(MODELS_DIR, exist_ok=True)

            print(f"Loading mT5 model and tokenizer from '{MODEL_NAME}'...")
            print(f"Using local cache directory: {MODELS_DIR}")

            # Load tokenizer and model
            # Note: T5 models require sentencepiece which needs protobuf.
            _tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME, 
                cache_dir=MODELS_DIR, 
                legacy=False
            )
            _model = MT5ForConditionalGeneration.from_pretrained(
                MODEL_NAME, 
                cache_dir=MODELS_DIR
            )

            # Move model to CPU (or GPU if available, though CPU is typical for general local running)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = _model.to(device)
            print(f"mT5 model loaded successfully and moved to device: {device}")

    return _tokenizer, _model
