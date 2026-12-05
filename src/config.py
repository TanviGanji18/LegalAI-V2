
"""
config.py

Central configuration for LegalAI-LSTM V2.
"""

from pathlib import Path


# ==========================================
# PROJECT INFORMATION
# ==========================================

PROJECT_NAME = "LegalAI-LSTM"
MODEL_VERSION = "2.0.0"

RANDOM_STATE = 42


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = PROCESSED_DIR / "splits"

MODEL_DIR = BASE_DIR / "models" / "v2"
OUTPUT_DIR = BASE_DIR / "outputs" / "v2"

RAW_DATA_PATH = (
    DATA_DIR / "legal_text_classification.csv"
)

CLEANED_DATA_PATH = (
    PROCESSED_DIR / "cleaned_legal_text.csv"
)

TRAIN_DATA_PATH = SPLIT_DIR / "train.csv"
VAL_DATA_PATH = SPLIT_DIR / "validation.csv"
TEST_DATA_PATH = SPLIT_DIR / "test.csv"


# ==========================================
# DATASET CONFIGURATION
# ==========================================

TEXT_COLUMN = "case_text"
LABEL_COLUMN = "case_outcome"
GROUP_COLUMN = "text_group"

CLASS_NAMES = [
    "affirmed",
    "applied",
    "approved",
    "cited",
    "considered",
    "discussed",
    "distinguished",
    "followed",
    "referred to",
    "related"
]

NUM_CLASSES = len(CLASS_NAMES)


# ==========================================
# DATASET SPLIT CONFIGURATION
# ==========================================

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15


# ==========================================
# TEXT PREPROCESSING
# ==========================================

VOCAB_SIZE = 20000
MAX_LENGTH = 500

OOV_TOKEN = "<OOV>"

PADDING_TYPE = "post"
TRUNCATING_TYPE = "post"


# ==========================================
# DEEP LEARNING CONFIGURATION
# ==========================================

EMBEDDING_DIM = 128
LSTM_UNITS = 64

DENSE_UNITS = 64
DROPOUT_RATE = 0.3

LEARNING_RATE = 0.001

BATCH_SIZE = 64
EPOCHS = 20

EARLY_STOPPING_PATIENCE = 4


# ==========================================
# ARTIFACT PATHS
# ==========================================

LSTM_MODEL_PATH = (
    MODEL_DIR / "lstm_model.keras"
)

BILSTM_MODEL_PATH = (
    MODEL_DIR / "bilstm_model.keras"
)

TOKENIZER_PATH = (
    MODEL_DIR / "tokenizer.json"
)

LABEL_ENCODER_PATH = (
    MODEL_DIR / "labels.json"
)

MODEL_CONFIG_PATH = (
    MODEL_DIR / "model_config.json"
)


# ==========================================
# CREATE REQUIRED DIRECTORIES
# ==========================================

def create_directories():

    directories = [
        PROCESSED_DIR,
        SPLIT_DIR,
        MODEL_DIR,
        OUTPUT_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )
