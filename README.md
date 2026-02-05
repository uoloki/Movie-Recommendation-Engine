# Movie Recommendation Engine

Graph-based recommendation system using bipartite user-movie graphs with **state-of-the-art graph collaborative filtering (LightGCN)** and hybrid content features.

## New: LightGCN Implementation

This project now includes a complete implementation of **LightGCN** and its variants:

- **LightGCN**: State-of-the-art graph convolutional network for recommendations (He et al., SIGIR 2020)
- **SGL**: Self-supervised Graph Learning extension with contrastive learning
- **UltraGCN**: Simplified graph convolution with constraint-based learning

### Quick Start with LightGCN

```bash
# Train LightGCN and compare with baselines
python run_lightgcn.py

# Train only LightGCN
python run_lightgcn.py --model lightgcn

# Train all graph models (LightGCN, SGL, UltraGCN)
python run_lightgcn.py --model all --epochs 50
```

### Web Interface

Launch the interactive web interface to explore recommendations:

```bash
python app.py
```

Then open http://localhost:5000 in your browser. Features:
- **User Selection**: Choose any user from the dataset
- **Recommendations**: View top-K recommended movies with scores
- **Graph Visualization**: Interactive network showing user-movie relationships
- **Embedding Space**: 2D PCA projection of learned embeddings
- **Explanation**: Understand why movies were recommended through genre connections

## Documentation

- **[Project Report](docs/PROJECT_REPORT.md)** - Comprehensive analysis, methodology, and comparison with state-of-the-art
- **[Data & Features Guide](docs/DATA_FEATURES.md)** - Detailed description of all datasets and engineered features
- **[Usage Guide](docs/USAGE_GUIDE.md)** - Practical examples and tutorials for using the system

## Project Structure

```
movie-recommendation-engine/
├── data/                      # Dataset files
│   ├── ratings_small.csv     # User-movie ratings (100K)
│   ├── movies_metadata.csv   # Movie information
│   └── keywords.csv          # Movie keywords
├── docs/                      # Documentation
│   ├── PROJECT_REPORT.md     # Comprehensive project report
│   ├── DATA_FEATURES.md      # Data and feature descriptions
│   └── USAGE_GUIDE.md        # Usage examples and tutorials
├── models/                    # Saved model weights
│   ├── lightgcn_best.pt     # Best LightGCN checkpoint
│   ├── sgl_best.pt          # Best SGL checkpoint
│   └── ultragcn_best.pt     # Best UltraGCN checkpoint
├── notebooks/                 # Jupyter notebooks
│   ├── eda.ipynb            # Clean, streamlined analysis
│   └── eda_full.ipynb       # Full exploratory analysis
├── src/                       # Source code modules
│   ├── config.py            # Configuration and hyperparameters
│   ├── preprocessing.py     # Data loading and feature engineering
│   ├── models.py            # Traditional recommendation models
│   ├── lightgcn.py          # LightGCN, SGL, UltraGCN implementations
│   ├── evaluation.py        # Metrics and comparison
│   ├── visualizations.py    # Additional plotting functions
│   ├── utils.py             # Helper functions
│   └── training.py          # Training pipelines (including LightGCN)
├── results/                   # Model outputs
│   ├── comparison.csv       # Performance metrics table
│   ├── lightgcn_comparison.csv  # LightGCN vs baselines
│   ├── comparison.png       # Visualization of results
│   ├── lightgcn_comparison.png  # LightGCN comparison charts
│   └── training_curves.png  # Training loss and validation NDCG
├── app.py                     # Web interface (Flask)
├── templates/
│   └── index.html            # Web UI template
├── run_lightgcn.py           # Main LightGCN training script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

```bash
# Install base dependencies
pip install -r requirements.txt

# Install PyTorch (choose based on your CUDA version)
# For CPU only:
pip install torch torchvision

# For CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install PyTorch Geometric
pip install torch-geometric torch-sparse torch-scatter
```

## Dependencies

### Core
- pandas, numpy, matplotlib, seaborn
- networkx, scikit-learn, scipy
- sentence-transformers
- flask (for web interface)

### Deep Learning (for LightGCN)
- PyTorch >= 2.0.0
- torch-geometric >= 2.4.0
- torch-sparse, torch-scatter
- tqdm

## Usage

### Quick Start

Run the complete training and evaluation pipeline:

```python
from src.training import train_and_evaluate

comparison_df, models, data = train_and_evaluate()
```

### Making Recommendations

```python
from src.training import train_and_evaluate

comparison_df, models, data = train_and_evaluate()

user_id = 10
recommender = models['Ensemble_Best']
recommendations = recommender.recommend(user_id, data['G_full'], n_recommendations=10)

for i, (movie_id, score) in enumerate(recommendations, 1):
    title = data['movies'][data['movies']['id'] == movie_id].iloc[0]['title']
    print(f"{i}. {title} (Score: {score:.4f})")
```

## Models Implemented

### Graph Neural Networks (State-of-the-Art)

1. **LightGCN** (He et al., SIGIR 2020)
   - Simplified graph convolution without feature transformation
   - Layer combination for multi-scale graph signals
   - BPR loss with negative sampling
   - Configurable number of GCN layers (default: 3)

2. **SGL** (Wu et al., SIGIR 2021)
   - Extends LightGCN with self-supervised contrastive learning
   - Graph augmentation via edge/node dropout
   - InfoNCE loss for auxiliary supervision

3. **UltraGCN** (Mao et al., CIKM 2021)
   - Approximates infinite-layer graph convolution
   - Constraint-based learning (no explicit message passing)
   - Faster training with competitive performance

### Traditional Baselines

4. **Popularity Baseline**: Recommends popular movies weighted by rating and count
5. **Improved UserCF**: User-based collaborative filtering with enhanced similarity
6. **Improved ItemCF**: Item-based collaborative filtering via movie projection graph
7. **Semantic Content**: Content-based using semantic embeddings of keywords and genres
8. **Matrix Factorization**: SVD-based latent factor model
9. **Hybrid**: Combines graph and content-based methods
10. **Ensemble**: Weighted combination of best-performing models

## Data Processing

### Graph Construction

The system builds a bipartite graph connecting users and movies through ratings:
- User nodes: Prefixed with 'U' (e.g., U123)
- Movie nodes: Prefixed with 'M' (e.g., M456)
- Edge weights: Rating values (0.5 to 5.0)

### Feature Engineering

1. **Graph Features**
   - User projection: Users connected by common movies
   - Movie projection: Movies connected by common users
   - Edge weights: Number of common connections

2. **Content Features**
   - TF-IDF: Keyword and genre vectors
   - Semantic: Sentence embeddings using 'all-MiniLM-L6-v2'
   - Similarity matrices: Cosine similarity between movie features

## Evaluation Metrics

- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Normalized discounted cumulative gain
- **Coverage**: Percentage of movies that can be recommended
- **Diversity**: Average pairwise distance in recommendations

## Results

### LightGCN vs Baselines (Experimental Results - January 2026)

Run `python run_lightgcn.py` to reproduce these results:

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage | Diversity |
|-------|-------------|-----------|---------|----------|-----------|
| **LightGCN** | **0.0448** | **0.0673** | 0.0636 | 0.0868 | 0.7498 |
| **UltraGCN** | 0.0438 | 0.0647 | **0.0637** | 0.0825 | 0.7841 |
| **SGL** | 0.0124 | 0.0138 | 0.0140 | **0.9421** | **0.7989** |
| Popularity | 0.0220 | 0.0651 | 0.0405 | 0.0227 | 0.7795 |
| MatrixFactorization | 0.0030 | 0.0175 | 0.0057 | 0.2909 | 0.7788 |

*Note: Results use temporal split (80/10/10) with full ranking evaluation. Lower numbers than sampled evaluation.*

### Best Models by Metric

| Metric | Best Model | Score |
|--------|------------|-------|
| Precision@10 | **LightGCN** | 0.0448 |
| Recall@10 | **LightGCN** | 0.0673 |
| NDCG@10 | **UltraGCN** | 0.0637 |
| Coverage | **SGL** | 0.9421 |
| Diversity | **SGL** | 0.7989 |

### Key Findings

**LightGCN Strengths:**
- Captures high-order collaborative signals through graph propagation
- Best precision and recall among all models
- Simplified architecture (no feature transformation, no nonlinearity)
- Efficient training with layer combination (~3 minutes)

**SGL Strengths:**
- Exceptional catalog coverage (94.2%)
- Self-supervised learning enables exploration
- Best diversity score (0.7989)

**LightGCN Weaknesses:**
- Lower coverage than SGL (8.7% vs 94.2%)
- Cold-start problem for new users/items
- Does not directly leverage content features

### Training Statistics

| Metric | Value |
|--------|-------|
| Total execution time | 8.32 minutes |
| Models trained | 3 (LightGCN, SGL, UltraGCN) |
| Early stopping | Based on Val NDCG@10 |
| Device | CPU/CUDA |

See [Project Report](docs/PROJECT_REPORT.md) for detailed analysis and comparisons.

## Configuration

All hyperparameters can be adjusted in `src/config.py`:

### LightGCN Configuration

```python
LIGHTGCN_CONFIG = {
    'embedding_dim': 64,          # Embedding dimension
    'n_layers': 3,                # Number of GCN layers (2-3 recommended)
    'dropout': 0.0,               # Dropout rate (typically 0 for LightGCN)
}

LIGHTGCN_TRAINING = {
    'learning_rate': 1e-3,        # Learning rate for Adam
    'batch_size': 2048,           # Batch size for BPR training
    'epochs': 100,                # Maximum epochs
    'weight_decay': 1e-4,         # L2 regularization
    'patience': 10,               # Early stopping patience
}
```

### Traditional Model Configuration

```python
USER_CF_NEIGHBORS = 50          # Number of similar users
ITEM_CF_MIN_SIMILARITY = 2      # Minimum common users for movie similarity
RATING_THRESHOLD = 3.0          # Threshold for "liked" movies
SEMANTIC_MODEL = 'all-MiniLM-L6-v2'  # Sentence transformer model
SVD_FACTORS = 50                # Latent factors for matrix factorization
ENSEMBLE_WEIGHTS = [0.5, 0.3, 0.2]  # Weights for ensemble (ItemCF, MF, Semantic)
```

## Dataset

Uses MovieLens-style dataset with:
- ratings_small.csv: User-movie ratings
- movies_metadata.csv: Movie titles, genres, metadata
- keywords.csv: Movie keywords for content-based features

## Implementation Details

### LightGCN Architecture

LightGCN simplifies graph convolution networks for recommendation:

```
1. Embedding Layer: E^(0) = [user_embeddings; item_embeddings]

2. Graph Convolution (no transformation, no nonlinearity):
   E^(l+1) = (D^{-1/2} A D^{-1/2}) E^(l)
   
3. Layer Combination:
   E_final = (1/(L+1)) * sum(E^(l) for l in 0..L)

4. Prediction:
   score(u, i) = E_u · E_i
```

Training uses BPR (Bayesian Personalized Ranking) loss:
```
L_BPR = -log(sigmoid(score(u, pos) - score(u, neg)))
```

### Graph-Based Methods
- Use NetworkX bipartite graphs
- Compute weighted projections for user/movie similarity
- Leverage graph structure for collaborative filtering

### Content-Based Methods
- Parse JSON-formatted keywords and genres
- Generate TF-IDF vectors and semantic embeddings
- Compute cosine similarity between movies

### Hybrid Approach
- Normalize scores from different methods
- Weighted combination (default: 70% graph, 30% content)
- Ensemble voting from multiple models

## Visualizations

The system generates comprehensive visualizations:
- Rating distributions and temporal patterns
- User/movie activity analysis
- Graph structure statistics
- Genre distributions
- Sparsity analysis
- Model performance comparisons

Run `python -m src.training` to generate all charts in `results/` folder.

## Project Report

For comprehensive documentation including:
- Dataset analysis and statistics
- Feature engineering methodology
- Model implementations and algorithms
- Evaluation metrics and results
- Comparison with academic benchmarks
- Discussion and future improvements

See **[docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)**

## License

Academic project for university coursework.
