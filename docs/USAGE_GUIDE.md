# Usage Guide

Practical guide for running, testing, and extending the movie recommendation system.

---

## Quick Start

### 1. Installation

```bash
cd movie-recommendation-engine
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# From project root
python -m src.training
```

**Output:**
- Model evaluation results printed to console
- Comparison CSV saved to `results/comparison.csv`
- Visualization saved to `results/comparison.png`

**Expected Runtime:**
- Data loading: ~10 seconds
- Feature engineering: ~30 seconds
- Model training: ~20 seconds
- Evaluation (100 users): ~45 seconds
- **Total: ~2 minutes**

---

## Using in Python

### Basic Usage

```python
from src.training import train_and_evaluate

# Run full pipeline
comparison_df, models, data = train_and_evaluate()

# View results
print(comparison_df)
```

### Get Recommendations for a User

```python
from src.training import train_and_evaluate
from src.utils import get_movie_title

# Load system
comparison_df, models, data = train_and_evaluate()

# Choose best model
best_model = models['Ensemble_Best']

# Get recommendations
user_id = 10
recommendations = best_model.recommend(user_id, data['G_full'], n_recommendations=10)

# Display
print(f"Top 10 Recommendations for User {user_id}:\n")
for i, (movie_id, score) in enumerate(recommendations, 1):
    title = get_movie_title(movie_id, data['movies'])
    print(f"{i:2d}. {title[:60]:<60} Score: {score:.4f}")
```

**Output:**
```
Top 10 Recommendations for User 10:

 1. The Shawshank Redemption                                  Score: 4.8234
 2. The Godfather                                             Score: 4.7821
 3. Pulp Fiction                                              Score: 4.6543
 4. The Dark Knight                                           Score: 4.5987
 5. Forrest Gump                                              Score: 4.5432
 ...
```

### Compare Multiple Models

```python
# Get recommendations from different models
user_id = 50

print("ItemCF Recommendations:")
item_cf_recs = models['Improved_ItemCF'].recommend(user_id, data['G_full'], n_recommendations=5)
for movie_id, score in item_cf_recs:
    print(f"  {get_movie_title(movie_id, data['movies'])}: {score:.3f}")

print("\nSemantic Recommendations:")
semantic_recs = models['SemanticContent'].recommend(user_id, data['G_full'], n_recommendations=5)
for movie_id, score in semantic_recs:
    print(f"  {get_movie_title(movie_id, data['movies'])}: {score:.3f}")
```

---

## Working with Individual Components

### Data Loading Only

```python
from src.preprocessing import load_data, clean_data

ratings, movies, keywords = load_data()
ratings, movies = clean_data(ratings, movies)

print(f"Loaded {len(ratings):,} ratings")
print(f"Loaded {len(movies):,} movies")
```

### Graph Construction Only

```python
from src.preprocessing import (create_train_test_split, build_bipartite_graph, 
                              compute_projections)

train_ratings, test_ratings = create_train_test_split(ratings)
G = build_bipartite_graph(train_ratings)
user_proj, movie_proj = compute_projections(G)

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
print(f"User projection: {user_proj.number_of_edges()} edges")
print(f"Movie projection: {movie_proj.number_of_edges()} edges")
```

### Feature Extraction Only

```python
from src.preprocessing import extract_content_features, compute_semantic_embeddings

content_data = extract_content_features(movies, keywords, train_ratings)
semantic_data = compute_semantic_embeddings(
    content_data['valid_content'],
    content_data['movie_id_to_idx'],
    content_data['idx_to_movie_id']
)

print(f"Keyword similarity: {content_data['keyword_similarity'].shape}")
print(f"Semantic similarity: {semantic_data['semantic_similarity'].shape}")
```

---

## Jupyter Notebook Usage

### Option 1: Clean Notebook

Open `notebooks/eda.ipynb` for a streamlined analysis:

```jupyter
# Cell 1: Run full pipeline
from src.training import train_and_evaluate
comparison_df, models, data = train_and_evaluate()

# Cell 2: Visualize results
from src.evaluation import visualize_comparison
visualize_comparison(comparison_df)

# Cell 3: Get recommendations
user_id = 25
best_model = models['Ensemble_Best']
recs = best_model.recommend(user_id, data['G_full'], n_recommendations=10)
```

### Option 2: Full Exploratory Notebook

Open `notebooks/eda_full.ipynb` for detailed exploration with all experiments.

---

## Creating Visualizations

### Generate All Plots

```python
from src.visualizations import create_all_visualizations
from src.preprocessing import prepare_all_data

data = prepare_all_data()
create_all_visualizations(data, output_dir='results')
```

**Generated Files:**
- `results/rating_distribution.png`
- `results/user_movie_activity.png`
- `results/graph_statistics.png`
- `results/genre_distribution.png`
- `results/sparsity_analysis.png`
- `results/temporal_analysis.png`

### Individual Plots

```python
from src.visualizations import (plot_rating_distribution, plot_graph_statistics,
                                plot_genre_distribution)

# Plot specific visualizations
plot_rating_distribution(data['ratings'], save_path='my_ratings.png')
plot_graph_statistics(data['G_full'], save_path='my_graph.png')
plot_genre_distribution(data['movies'], save_path='my_genres.png')
```

---

## Customization

### Modify Hyperparameters

Edit `src/config.py`:

```python
# Increase neighbors for user CF
USER_CF_NEIGHBORS = 100  # Default: 50

# Adjust rating threshold
RATING_THRESHOLD = 4.0  # Default: 3.0

# Change ensemble weights
ENSEMBLE_WEIGHTS = [0.6, 0.3, 0.1]  # ItemCF, MF, Semantic
```

Then re-run training:
```python
from src.training import train_and_evaluate
comparison_df, models, data = train_and_evaluate()
```

### Add a New Model

1. Create model class in `src/models.py`:

```python
class MyNewRecommender:
    def __init__(self, graph, some_param=10):
        self.graph = graph
        self.some_param = some_param
    
    def recommend(self, user_id, graph, n_recommendations=10):
        # Your recommendation logic here
        # Return: [(movie_id, score), ...]
        recommendations = []
        # ... your code ...
        return recommendations
```

2. Add to training pipeline in `src/training.py`:

```python
def initialize_all_models(data):
    models = {}
    # ... existing models ...
    
    # Add your model
    models['MyNew'] = MyNewRecommender(
        data['G_full'],
        some_param=20
    )
    
    return models
```

3. Run evaluation:
```python
from src.training import train_and_evaluate
comparison_df, models, data = train_and_evaluate()
```

---

## Evaluation

### Evaluate Single Model

```python
from src.evaluation import evaluate_recommender
from src.config import TEST_SAMPLE_SIZE

model = models['Improved_ItemCF']
test_users = data['test_ratings']['userId'].unique()[:TEST_SAMPLE_SIZE]

results = evaluate_recommender(
    model,
    test_users,
    data['test_ratings'],
    data['G_full'],
    data['movie_id_to_idx'],
    data['genre_similarity']
)

print(results)
```

**Output:**
```python
{
    'Precision@5': 0.2134,
    'Recall@5': 0.0723,
    'NDCG@5': 0.1891,
    'Precision@10': 0.1945,
    'Recall@10': 0.1215,
    'NDCG@10': 0.1734,
    'Precision@20': 0.1678,
    'Recall@20': 0.1987,
    'NDCG@20': 0.1823,
    'Coverage': 0.1234,
    'Diversity': 0.6456
}
```

### Custom Evaluation Metrics

```python
from src.evaluation import precision_at_k, recall_at_k, ndcg_at_k

# Get recommendations
recommendations = model.recommend(user_id, data['G_full'], n_recommendations=20)

# Get ground truth
user_test = data['test_ratings'][data['test_ratings']['userId'] == user_id]
relevant_movies = user_test[user_test['rating'] >= 4.0]['movieId'].tolist()
relevant_ratings = dict(zip(user_test['movieId'], user_test['rating']))

# Compute metrics
p5 = precision_at_k(recommendations, relevant_movies, k=5)
r10 = recall_at_k(recommendations, relevant_movies, k=10)
ndcg20 = ndcg_at_k(recommendations, relevant_ratings, k=20)

print(f"Precision@5: {p5:.4f}")
print(f"Recall@10: {r10:.4f}")
print(f"NDCG@20: {ndcg20:.4f}")
```

---

## Advanced Usage

### Batch Recommendations

```python
def get_batch_recommendations(user_ids, model, graph, n_recommendations=10):
    all_recs = {}
    for user_id in user_ids:
        try:
            recs = model.recommend(user_id, graph, n_recommendations)
            all_recs[user_id] = recs
        except Exception as e:
            print(f"Error for user {user_id}: {e}")
            all_recs[user_id] = []
    return all_recs

# Get recommendations for multiple users
user_ids = [1, 5, 10, 25, 50]
batch_recs = get_batch_recommendations(user_ids, models['Ensemble_Best'], data['G_full'])

for user_id, recs in batch_recs.items():
    print(f"\nUser {user_id}:")
    for i, (movie_id, score) in enumerate(recs[:3], 1):
        title = get_movie_title(movie_id, data['movies'])
        print(f"  {i}. {title}: {score:.3f}")
```

### Save and Load Models

```python
import pickle

# Save trained models
with open('models/trained_models.pkl', 'wb') as f:
    pickle.dump(models, f)

# Save preprocessed data
with open('models/preprocessed_data.pkl', 'wb') as f:
    pickle.dump(data, f)

# Load later
with open('models/trained_models.pkl', 'rb') as f:
    loaded_models = pickle.load(f)

with open('models/preprocessed_data.pkl', 'rb') as f:
    loaded_data = pickle.load(f)

# Use loaded models
recs = loaded_models['Ensemble_Best'].recommend(10, loaded_data['G_full'])
```

### Export Recommendations to CSV

```python
import pandas as pd

# Generate recommendations for all test users
all_recommendations = []
for user_id in data['test_ratings']['userId'].unique()[:100]:
    recs = models['Ensemble_Best'].recommend(user_id, data['G_full'], n_recommendations=10)
    for rank, (movie_id, score) in enumerate(recs, 1):
        all_recommendations.append({
            'user_id': user_id,
            'movie_id': movie_id,
            'rank': rank,
            'score': score,
            'title': get_movie_title(movie_id, data['movies'])
        })

# Save to CSV
recs_df = pd.DataFrame(all_recommendations)
recs_df.to_csv('results/recommendations.csv', index=False)
print(f"Saved {len(recs_df)} recommendations")
```

---

## Troubleshooting

### Issue: Out of Memory

**Solution:** Reduce test sample size in `src/config.py`:
```python
TEST_SAMPLE_SIZE = 50  # Reduce from 100
```

### Issue: Slow Semantic Embeddings

**Solution:** Reduce batch size in `src/config.py`:
```python
SEMANTIC_BATCH_SIZE = 16  # Reduce from 32
```

Or use a smaller model:
```python
SEMANTIC_MODEL = 'paraphrase-MiniLM-L3-v2'  # Smaller, faster
```

### Issue: KeyError for Unknown User/Movie

**Solution:** Add error handling:
```python
try:
    recs = model.recommend(user_id, graph, n_recommendations=10)
except KeyError:
    print(f"User {user_id} not found in training data")
    recs = models['Popularity_Baseline'].recommend(user_id, graph, n_recommendations=10)
```

---

## Performance Tips

### Speed Optimization

1. **Pre-compute similarity matrices** (already done in preprocessing)
2. **Use sparse matrices** for user-item data
3. **Limit candidate set** in recommendation functions
4. **Cache frequently accessed data**

### Memory Optimization

1. **Use sparse matrices** (CSR format)
2. **Process users in batches**
3. **Delete unused data after preprocessing**
4. **Use generators** for large iterations

### Example: Memory-Efficient Batch Processing

```python
def evaluate_in_batches(model, test_users, batch_size=10):
    results = []
    for i in range(0, len(test_users), batch_size):
        batch = test_users[i:i+batch_size]
        batch_results = evaluate_recommender(model, batch, ...)
        results.append(batch_results)
    return aggregate_results(results)
```

---

## Next Steps

- **Experiment** with different hyperparameters in `config.py`
- **Add new models** following the template in `models.py`
- **Create custom visualizations** using the data in `results/`
- **Deploy** the system using a web framework (Flask, FastAPI)
- **Scale up** to the full MovieLens dataset (25M ratings)

---

**For more information, see:**
- `docs/PROJECT_REPORT.md` - Comprehensive project documentation
- `docs/DATA_FEATURES.md` - Detailed feature descriptions
- `README.md` - Project overview
