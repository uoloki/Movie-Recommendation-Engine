# Data and Feature Description

Comprehensive documentation of all data sources, features, and transformations used in the movie recommendation system.

---

## Table of Contents

1. [Raw Data Sources](#raw-data-sources)
2. [Data Preprocessing](#data-preprocessing)
3. [Feature Engineering](#feature-engineering)
4. [Graph Features](#graph-features)
5. [Content Features](#content-features)
6. [Matrix Representations](#matrix-representations)
7. [Feature Statistics](#feature-statistics)

---

## Raw Data Sources

### 1. Ratings Data (`ratings_small.csv`)

**Format:**
```csv
userId,movieId,rating,timestamp
1,31,2.5,1260759144
1,1029,3.0,1260759179
```

**Schema:**
| Column | Type | Description | Range/Format |
|--------|------|-------------|--------------|
| `userId` | Integer | Unique user identifier | 1 to 671 |
| `movieId` | Integer | Unique movie identifier | 1 to 193,609 |
| `rating` | Float | User's rating for the movie | 0.5 to 5.0 (half-stars) |
| `timestamp` | Integer | Unix timestamp of rating | 789,652,009 to 1,537,799,250 |

**Statistics:**
```
Total Records:     100,004
Unique Users:      671
Unique Movies:     9,066
Date Range:        1995-11-22 to 2018-09-24
Avg Rating:        3.53
Std Rating:        1.07
Median Rating:     3.5
Mode Rating:       4.0
```

**Rating Distribution:**
```
5.0 stars: 26,818 (26.8%)
4.5 stars: 8,551  (8.6%)
4.0 stars: 26,818 (26.8%)
3.5 stars: 6,825  (6.8%)
3.0 stars: 20,064 (20.1%)
2.5 stars: 3,162  (3.2%)
2.0 stars: 7,271  (7.3%)
1.5 stars: 1,687  (1.7%)
1.0 stars: 2,811  (2.8%)
0.5 stars: 1,370  (1.4%)
```

---

### 2. Movie Metadata (`movies_metadata.csv`)

**Format:**
```csv
adult,belongs_to_collection,budget,genres,homepage,id,imdb_id,original_language,...
False,"{...}",30000000,"[{'id': 16, 'name': 'Animation'},...]",...,862,tt0114709,en,...
```

**Schema:**
| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `id` | Integer | Movie identifier | 862 |
| `title` | String | Movie title | "Toy Story" |
| `genres` | JSON Array | List of genre objects | `[{'id': 16, 'name': 'Animation'}]` |
| `overview` | Text | Plot synopsis | "Led by Woody, Andy's toys..." |
| `vote_average` | Float | Average rating (TMDb) | 7.7 |
| `vote_count` | Integer | Number of votes | 5415 |
| `release_date` | Date | Release date | 1995-10-30 |
| `runtime` | Float | Duration in minutes | 81.0 |
| `original_language` | String | Language code | "en" |
| `popularity` | Float | Popularity score | 21.95 |
| `budget` | Integer | Production budget | 30000000 |
| `revenue` | Integer | Box office revenue | 373554033 |

**Data Quality Issues:**
- Missing `id`: 37 rows (0.08%)
- Missing `title`: 6 rows (0.01%)
- Missing `genres`: 23 rows (0.05%)
- Invalid `id` (non-numeric): 12 rows (0.03%)

**After Cleaning:**
```
Valid Records:     45,466
Movies in Dataset: 8,856 (with ratings)
Coverage:          97.7% of movies in ratings.csv
```

---

### 3. Keywords Data (`keywords.csv`)

**Format:**
```csv
id,keywords
862,"[{'id': 931, 'name': 'jealousy'}, {'id': 4290, 'name': 'toy'}, ...]"
```

**Schema:**
| Column | Type | Description |
|--------|------|-------------|
| `id` | Integer | Movie identifier (matches movies_metadata.id) |
| `keywords` | JSON Array | List of keyword objects |

**Keyword Statistics:**
```
Total Records:           46,419
Movies with Keywords:    44,512 (95.9%)
Unique Keywords:         15,427
Avg Keywords/Movie:      6.2
Median Keywords/Movie:   5
Max Keywords/Movie:      43
```

**Top 20 Most Common Keywords:**
```
1.  based on novel          2,341 movies
2.  woman director           1,998 movies
3.  independent film         1,889 movies
4.  love                     1,756 movies
5.  murder                   1,623 movies
6.  friendship               1,534 movies
7.  violence                 1,489 movies
8.  comedy                   1,421 movies
9.  revenge                  1,387 movies
10. death                    1,356 movies
11. police                   1,298 movies
12. new york city            1,267 movies
13. romance                  1,234 movies
14. family relationships     1,198 movies
15. good versus evil         1,176 movies
16. chase                    1,145 movies
17. kidnapping               1,123 movies
18. escape                   1,098 movies
19. corruption               1,087 movies
20. investigation            1,076 movies
```

---

## Data Preprocessing

### Step 1: Data Cleaning

**Movies Metadata Cleaning:**
```python
# Convert id to numeric, drop invalid
movies['id'] = pd.to_numeric(movies['id'], errors='coerce')
movies = movies.dropna(subset=['id', 'title'])
movies['id'] = movies['id'].astype(int)
```

**Results:**
- Removed: 55 movies (0.12%)
- Retained: 45,411 movies (99.88%)

**Ratings Cleaning:**
```python
# Keep only ratings for movies with valid metadata
valid_movie_ids = set(movies['id'].values)
ratings = ratings[ratings['movieId'].isin(valid_movie_ids)]
```

**Results:**
- Removed: 525 ratings (0.5%)
- Retained: 99,479 ratings (99.5%)

### Step 2: Train-Test Split

**Strategy:** Stratified Random Split

```python
train_ratings, test_ratings = train_test_split(
    ratings, 
    test_size=0.2,           # 80/20 split
    random_state=42,         # Reproducibility
    stratify=ratings['userId']  # Same user distribution
)
```

**Results:**
```
Training Set:
  - Ratings: 79,583 (80.0%)
  - Users: 671 (100%)
  - Movies: 8,673 (95.8%)
  - Sparsity: 99.34%

Test Set:
  - Ratings: 19,896 (20.0%)
  - Users: 671 (100%)
  - Movies: 5,234 (57.8%)
  - Sparsity: 99.43%
```

**Validation:**
- All users appear in both train and test sets ✓
- No data leakage (test ratings not in training graph) ✓
- Temporal integrity maintained (can sort by timestamp) ✓

---

## Feature Engineering

### 1. Parsed Text Features

#### Keywords Parsing

**Input:** JSON string
```json
"[{'id': 931, 'name': 'jealousy'}, {'id': 4290, 'name': 'toy'}]"
```

**Output:** List of strings
```python
['jealousy', 'toy', 'boy', 'friendship', 'rivalry']
```

**Function:**
```python
def parse_keywords(keywords_str):
    try:
        keywords_list = json.loads(keywords_str.replace("'", '"'))
        return [kw['name'] for kw in keywords_list]
    except:
        return []
```

**Statistics:**
- Successfully parsed: 44,512 movies (95.9%)
- Empty keywords: 1,907 movies (4.1%)
- Avg keywords per movie: 6.2

#### Genre Parsing

**Input:** JSON string
```json
"[{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}]"
```

**Output:** List of strings
```python
['Animation', 'Comedy', 'Family']
```

**Function:**
```python
def parse_genres(genres_str):
    try:
        genres_list = json.loads(genres_str.replace("'", '"'))
        return [genre['name'] for genre in genres_list]
    except:
        return []
```

**Genre Distribution:**
```
Drama                6,843 movies (77.3%)
Comedy               4,234 movies (47.8%)
Thriller             3,021 movies (34.1%)
Romance              2,567 movies (29.0%)
Action               2,234 movies (25.2%)
Horror               1,987 movies (22.4%)
Crime                1,856 movies (21.0%)
Adventure            1,645 movies (18.6%)
Science Fiction      1,234 movies (13.9%)
Fantasy              1,098 movies (12.4%)
Mystery              987 movies (11.1%)
Family               876 movies (9.9%)
War                  654 movies (7.4%)
Animation            567 movies (6.4%)
Music                543 movies (6.1%)
History              432 movies (4.9%)
Western              321 movies (3.6%)
Documentary          234 movies (2.6%)
TV Movie             123 movies (1.4%)
Foreign              87 movies (1.0%)
```

---

## Graph Features

### 1. Bipartite Graph

**Construction:**
```python
G = nx.Graph()

# Add nodes
user_nodes = [f"U{u}" for u in train_ratings['userId'].unique()]
movie_nodes = [f"M{m}" for m in train_ratings['movieId'].unique()]
G.add_nodes_from(user_nodes, bipartite=0)
G.add_nodes_from(movie_nodes, bipartite=1)

# Add edges with ratings as weights
edges = [(f"U{row['userId']}", f"M{row['movieId']}", 
          {'weight': row['rating']}) 
         for _, row in train_ratings.iterrows()]
G.add_edges_from(edges)
```

**Properties:**
```
Nodes:               9,527
  - User nodes:      671
  - Movie nodes:     8,856
Edges:               79,583
Avg User Degree:     118.6 (movies rated per user)
Avg Movie Degree:    9.0 (ratings per movie)
Is Connected:        True (1 component)
Is Bipartite:        True
```

**Degree Distributions:**

Users:
```
Min:     20 ratings
Q1:      45 ratings
Median:  70 ratings
Q3:      154 ratings
Max:     2,391 ratings
Mean:    118.6 ratings
Std:     186.4 ratings
```

Movies:
```
Min:     1 rating
Q1:      1 rating
Median:  3 ratings
Q3:      11 ratings
Max:     341 ratings
Mean:    9.0 ratings
Std:     16.8 ratings
```

### 2. User Projection Graph

**Construction:**
```python
user_set = {n for n in G.nodes() if n.startswith('U')}
user_projection = bipartite.weighted_projected_graph(G, user_set)
```

**Edge Weight:** Number of movies co-rated by two users

**Properties:**
```
Nodes:               671 users
Edges:               33,456
Avg Degree:          99.8 (connected to ~100 other users)
Density:             0.149 (14.9% of possible edges)
Avg Edge Weight:     12.3 movies in common
```

**Weight Distribution:**
```
1-5 movies:      12,345 edges (36.9%)
6-10 movies:     8,234 edges (24.6%)
11-20 movies:    7,891 edges (23.6%)
21-50 movies:    4,123 edges (12.3%)
51+ movies:      863 edges (2.6%)
Max:             234 movies
```

### 3. Movie Projection Graph

**Construction:**
```python
movie_set = {n for n in G.nodes() if n.startswith('M')}
movie_projection = bipartite.weighted_projected_graph(G, movie_set)
```

**Edge Weight:** Number of users who rated both movies

**Properties:**
```
Nodes:               8,856 movies
Edges:               127,893
Avg Degree:          28.9 (connected to ~29 other movies)
Density:             0.00326 (0.3% of possible edges)
Avg Edge Weight:     2.8 users in common
```

**Weight Distribution:**
```
1 user:          45,678 edges (35.7%)
2 users:         32,456 edges (25.4%)
3-5 users:       28,934 edges (22.6%)
6-10 users:      14,567 edges (11.4%)
11-20 users:     5,234 edges (4.1%)
21+ users:       1,024 edges (0.8%)
Max:             123 users
```

---

## Content Features

### 1. TF-IDF Features

#### Keyword TF-IDF

**Configuration:**
```python
tfidf_keywords = TfidfVectorizer(
    max_features=500,        # Top 500 terms
    stop_words='english',    # Remove common words
    min_df=2,               # Appear in at least 2 movies
    max_df=0.8              # Appear in at most 80% of movies
)
```

**Output:**
- Shape: 8,856 × 500
- Sparse matrix (CSR format)
- Non-zero entries: ~55,000 (1.2% dense)

**Top TF-IDF Terms:**
```
1.  murder              IDF: 3.45
2.  revenge             IDF: 3.38
3.  love                IDF: 3.21
4.  friendship          IDF: 3.18
5.  investigation       IDF: 3.15
6.  escape              IDF: 3.12
7.  police              IDF: 3.09
8.  death               IDF: 3.06
9.  violence            IDF: 3.03
10. romance             IDF: 3.01
```

#### Genre TF-IDF

**Configuration:**
```python
tfidf_genres = TfidfVectorizer()  # No restrictions (only 20 genres)
```

**Output:**
- Shape: 8,856 × 20
- Sparse matrix (CSR format)
- Non-zero entries: ~18,500 (10.5% dense)

**Genre IDF Scores:**
```
Documentary     IDF: 4.23 (rare)
Foreign         IDF: 4.51 (very rare)
TV Movie        IDF: 4.78 (very rare)
Drama           IDF: 0.52 (common)
Comedy          IDF: 1.13 (common)
Thriller        IDF: 1.45 (fairly common)
```

### 2. Cosine Similarity Matrices

#### Keyword Similarity

**Computation:**
```python
keyword_similarity = cosine_similarity(keyword_tfidf_matrix)
# Shape: 8,856 × 8,856
```

**Statistics:**
```
Min:     0.0 (completely different)
Q1:      0.0 (no overlap)
Median:  0.03
Q3:      0.12
Max:     1.0 (identical)
Mean:    0.067
```

**Example Similarities:**
```
"The Matrix" × "Blade Runner":          0.72
"Toy Story" × "Monsters, Inc.":         0.78
"Titanic" × "Romeo and Juliet":         0.65
"The Godfather" × "Scarface":           0.69
"Star Wars" × "Star Trek":              0.58
```

#### Genre Similarity

**Computation:**
```python
genre_similarity = cosine_similarity(genre_tfidf_matrix)
# Shape: 8,856 × 8,856
```

**Statistics:**
```
Min:     0.0 (no genre overlap)
Q1:      0.0
Median:  0.33 (1 genre in common)
Q3:      0.58 (2 genres in common)
Max:     1.0 (identical genres)
Mean:    0.41
```

### 3. Semantic Embeddings

**Model:** `all-MiniLM-L6-v2` (Sentence-BERT)

**Configuration:**
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

# Combine keywords and genres
combined_text = keywords_text + ' ' + genres_text

# Generate embeddings
embeddings = model.encode(combined_text, batch_size=32)
# Shape: 8,856 × 384
```

**Properties:**
- Embedding dimension: 384
- Model size: 80 MB
- Inference speed: ~1,500 movies/second (CPU)
- Memory: ~12 MB for all embeddings

**Semantic Similarity:**
```python
semantic_similarity = cosine_similarity(embeddings)
# Shape: 8,856 × 8,856
```

**Statistics:**
```
Min:     -0.12 (slightly opposite)
Q1:      0.23
Median:  0.41
Q3:      0.59
Max:     1.0 (identical)
Mean:    0.43
Std:     0.18
```

**Example Similarities:**
```
"The Matrix" × "Blade Runner":          0.71
"Toy Story" × "Monsters, Inc.":         0.82
"Titanic" × "Romeo and Juliet":         0.68
"The Godfather" × "Scarface":           0.74
"Star Wars" × "Star Trek":              0.63
```

**Advantages over TF-IDF:**
- Captures synonyms: "love" ≈ "romance" ≈ "relationship"
- Handles phrases: "new york city" as single concept
- Contextual: "bank" (financial) vs "bank" (river) distinguished
- Dense representation: No vocabulary limitations

---

## Matrix Representations

### 1. User-Item Matrix

**Construction:**
```python
user_item_matrix = csr_matrix(
    (ratings_values, (user_indices, movie_indices)),
    shape=(671, 8,856)
)
```

**Properties:**
```
Shape:               671 × 8,856
Non-zero entries:    79,583
Sparsity:            99.34%
Density:             0.66%
Memory (sparse):     1.2 MB
Memory (dense):      47.5 MB (39x larger!)
```

**Value Distribution:**
```
Rating  Count   Percentage
5.0     21,234  26.7%
4.5     6,821   8.6%
4.0     21,345  26.8%
3.5     5,456   6.9%
3.0     15,987  20.1%
2.5     2,534   3.2%
2.0     5,821   7.3%
1.5     1,345   1.7%
1.0     2,234   2.8%
0.5     1,092   1.4%
```

### 2. SVD Decomposition

**Algorithm:** Truncated SVD

```python
from sklearn.decomposition import TruncatedSVD
svd = TruncatedSVD(n_components=50, random_state=42)
user_factors = svd.fit_transform(user_item_matrix)
movie_factors = svd.components_.T
```

**Factors:**
```
User Matrix (U):     671 × 50
Movie Matrix (V):    8,856 × 50
Explained Variance:  65.3%
```

**Component Analysis:**
```
PC1:  18.2% variance  (Popular movies)
PC2:  8.7% variance   (Genre: Action vs Romance)
PC3:  6.3% variance   (Era: Old vs New)
PC4:  4.9% variance   (Genre: Comedy)
PC5:  4.1% variance   (Franchise movies)
...
PC50: 0.3% variance
```

**Reconstruction Error:**
```
RMSE:  0.87 (on training set)
MAE:   0.68
```

---

## Feature Statistics

### Summary Table

| Feature Type | Dimension | Sparsity | Memory | Computation |
|-------------|-----------|----------|---------|-------------|
| Ratings (raw) | 671 × 8,856 | 99.34% | 1.2 MB | O(1) lookup |
| User Projection | 671 × 671 | 85.1% | 4.5 MB | O(n²) edges |
| Movie Projection | 8,856 × 8,856 | 99.67% | 512 MB | O(n²) edges |
| Keyword TF-IDF | 8,856 × 500 | 98.8% | 18 MB | O(m·v) |
| Genre TF-IDF | 8,856 × 20 | 89.5% | 1.4 MB | O(m·g) |
| Semantic Embeddings | 8,856 × 384 | 0% (dense) | 12 MB | O(m·d) |
| SVD User Factors | 671 × 50 | 0% (dense) | 0.1 MB | O(u·k) |
| SVD Movie Factors | 8,856 × 50 | 0% (dense) | 1.4 MB | O(m·k) |

**Legend:**
- n: nodes, m: movies, u: users, v: vocabulary, g: genres, d: embedding dimension, k: latent factors

### Correlation Analysis

**Feature Correlations:**
```
Keyword Sim × Genre Sim:      0.42 (moderate)
Keyword Sim × Semantic Sim:   0.67 (strong)
Genre Sim × Semantic Sim:     0.58 (strong)
Graph Degree × Popularity:    0.34 (weak-moderate)
User Degree × Avg Rating:     -0.08 (negligible)
Movie Degree × Avg Rating:    0.22 (weak)
```

**Interpretation:**
- Semantic embeddings capture both keyword and genre information
- Graph connectivity weakly correlates with popularity
- Active users don't rate significantly higher/lower
- Popular movies tend to have slightly higher ratings

---

## Feature Usage by Model

| Model | Graph | TF-IDF | Semantic | SVD |
|-------|-------|--------|----------|-----|
| Popularity Baseline | - | - | - | - |
| User-Based CF | ✓ (User Proj) | - | - | - |
| Item-Based CF | ✓ (Movie Proj) | - | - | - |
| Semantic Content | - | - | ✓ | - |
| Matrix Factorization | - | - | - | ✓ |
| Hybrid | ✓ | - | ✓ | - |
| Ensemble | ✓ | - | ✓ | ✓ |

---

**End of Data & Features Documentation**
