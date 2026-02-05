import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create models directory if it doesn't exist
os.makedirs(MODELS_DIR, exist_ok=True)

RATINGS_FILE = "ratings_small.csv"
MOVIES_FILE = "movies_metadata.csv"
KEYWORDS_FILE = "keywords.csv"

# Train/Val/Test split ratios (temporal split)
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_STATE = 42

MIN_MOVIE_RATINGS = 10
MIN_USER_RATINGS = 20

USER_CF_NEIGHBORS = 50
USER_CF_MIN_COMMON = 3
ITEM_CF_MIN_SIMILARITY = 2
RATING_THRESHOLD = 3.0

SEMANTIC_MODEL = 'all-MiniLM-L6-v2'
SEMANTIC_BATCH_SIZE = 32
SEMANTIC_SIMILARITY_THRESHOLD = 0.3

SVD_FACTORS = 50
RWR_RESTART_PROB = 0.15
RWR_MAX_ITER = 50
PPR_ALPHA = 0.85

ENSEMBLE_WEIGHTS = [0.5, 0.3, 0.2]
HYBRID_GRAPH_WEIGHT = 0.7

TEST_SAMPLE_SIZE = 100
K_VALUES = [5, 10, 20]

# ========================
# LightGCN Configuration
# ========================

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model hyperparameters
LIGHTGCN_CONFIG = {
    'embedding_dim': 64,          # Embedding dimension for users and items
    'n_layers': 3,                # Number of GCN propagation layers (2-3 recommended)
    'dropout': 0.0,               # Dropout rate (LightGCN typically uses 0)
}

# Training hyperparameters
LIGHTGCN_TRAINING = {
    'learning_rate': 1e-3,        # Learning rate for Adam optimizer
    'batch_size': 2048,           # Batch size for BPR training
    'epochs': 100,                # Maximum number of training epochs
    'weight_decay': 1e-4,         # L2 regularization coefficient
    'patience': 10,               # Early stopping patience (epochs without improvement)
    'min_delta': 1e-4,            # Minimum improvement for early stopping
}

# BPR Loss settings
BPR_CONFIG = {
    'neg_sample_ratio': 1,        # Number of negative samples per positive sample
}

# Evaluation settings
EVAL_CONFIG = {
    'eval_batch_size': 256,       # Batch size for evaluation
    'eval_k_values': [5, 10, 20], # K values for Precision@K, Recall@K, NDCG@K
    'full_ranking': True,         # Use full ranking (not sampled) for evaluation
}

# ========================
# SGL (Self-supervised Graph Learning) Configuration
# ========================

SGL_CONFIG = {
    'ssl_temp': 0.2,              # Temperature for contrastive loss
    'ssl_reg': 0.1,               # Weight of self-supervised loss
    'aug_type': 'ed',             # Augmentation type: 'nd' (node dropout), 'ed' (edge dropout), 'rw' (random walk)
    'aug_ratio': 0.1,             # Augmentation ratio (dropout probability)
}

# ========================
# UltraGCN Configuration
# ========================

ULTRAGCN_CONFIG = {
    'w1': 1e-6,                   # Weight for L_I (item-item constraint)
    'w2': 1.0,                    # Weight for L_O (negative constraint)
    'w3': 1e-6,                   # Weight for L_C (convergence constraint)
    'w4': 1e-6,                   # Weight for L_U (user-user constraint)
    'negative_weight': 300,       # Negative sampling weight
    'gamma': 1e-4,                # Margin for negative samples
    'lambda_': 1e-3,              # Regularization coefficient
    'sampling_sift_pos': False,   # Whether to sift positive samples
}
