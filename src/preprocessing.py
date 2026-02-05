import os
import pandas as pd
import numpy as np
import networkx as nx
from networkx.algorithms import bipartite
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
import torch

from .config import *
from .utils import parse_keywords, parse_genres

def load_data():
    ratings_path = os.path.join(DATA_DIR, RATINGS_FILE)
    movies_path = os.path.join(DATA_DIR, MOVIES_FILE)
    keywords_path = os.path.join(DATA_DIR, KEYWORDS_FILE)
    
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path, low_memory=False)
    keywords_df = pd.read_csv(keywords_path)
    
    return ratings, movies, keywords_df

def clean_data(ratings, movies):
    movies['id'] = pd.to_numeric(movies['id'], errors='coerce')
    movies = movies.dropna(subset=['id', 'title']).copy()
    movies['id'] = movies['id'].astype(int)
    
    valid_movie_ids = set(movies['id'].values)
    ratings = ratings[ratings['movieId'].isin(valid_movie_ids)]
    
    # Filter users and movies with minimum ratings (before train/test split)
    # This prevents stratification errors with users who have only 1 rating
    user_counts = ratings.groupby('userId').size()
    valid_users = user_counts[user_counts >= MIN_USER_RATINGS].index
    ratings = ratings[ratings['userId'].isin(valid_users)]
    
    movie_counts = ratings.groupby('movieId').size()
    valid_movies = movie_counts[movie_counts >= MIN_MOVIE_RATINGS].index
    ratings = ratings[ratings['movieId'].isin(valid_movies)]
    
    print(f"After filtering:")
    print(f"  Users with >= {MIN_USER_RATINGS} ratings: {len(valid_users):,}")
    print(f"  Movies with >= {MIN_MOVIE_RATINGS} ratings: {len(valid_movies):,}")
    print(f"  Retained ratings: {len(ratings):,}")
    
    return ratings, movies

def create_train_test_split(ratings):
    """Legacy function - creates 80/20 split for backward compatibility."""
    ratings = ratings.copy()
    ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
    
    # Ensure all users have enough ratings for stratification
    user_counts = ratings.groupby('userId').size()
    if (user_counts < 2).any():
        print(f"Warning: {(user_counts < 2).sum()} users have < 2 ratings, removing them")
        valid_users = user_counts[user_counts >= 2].index
        ratings = ratings[ratings['userId'].isin(valid_users)]
    
    train_ratings, test_ratings = train_test_split(
        ratings, 
        test_size=1-TRAIN_RATIO, 
        random_state=RANDOM_STATE,
        stratify=ratings['userId']
    )
    
    print(f"Train/test split:")
    print(f"  Training: {len(train_ratings):,} ratings ({len(train_ratings)/len(ratings)*100:.1f}%)")
    print(f"  Test: {len(test_ratings):,} ratings ({len(test_ratings)/len(ratings)*100:.1f}%)")
    
    return train_ratings, test_ratings


def create_temporal_split(ratings, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO):
    """
    Create temporal train/val/test split.
    For each user, sorts interactions by timestamp and assigns:
    - First 80% to train
    - Next 10% to validation  
    - Last 10% to test
    
    This ensures temporal ordering is preserved for evaluation.
    """
    ratings = ratings.copy()
    
    # Ensure timestamp is numeric for sorting
    if ratings['timestamp'].dtype == 'datetime64[ns]':
        ratings['timestamp_sort'] = ratings['timestamp'].astype(np.int64)
    else:
        ratings['timestamp_sort'] = ratings['timestamp']
    
    # Sort by user and timestamp
    ratings = ratings.sort_values(['userId', 'timestamp_sort'])
    
    train_list = []
    val_list = []
    test_list = []
    
    for user_id, user_ratings in ratings.groupby('userId'):
        n_ratings = len(user_ratings)
        
        # Calculate split indices
        train_end = int(n_ratings * train_ratio)
        val_end = int(n_ratings * (train_ratio + val_ratio))
        
        # Ensure at least 1 rating in each split for users with enough ratings
        if n_ratings >= 3:
            train_end = max(1, train_end)
            val_end = max(train_end + 1, val_end)
        elif n_ratings >= 2:
            train_end = 1
            val_end = 1  # No validation, goes to test
        else:
            train_end = 1
            val_end = 1
        
        train_list.append(user_ratings.iloc[:train_end])
        if val_end > train_end:
            val_list.append(user_ratings.iloc[train_end:val_end])
        if val_end < n_ratings:
            test_list.append(user_ratings.iloc[val_end:])
    
    train_ratings = pd.concat(train_list, ignore_index=True)
    val_ratings = pd.concat(val_list, ignore_index=True) if val_list else pd.DataFrame()
    test_ratings = pd.concat(test_list, ignore_index=True) if test_list else pd.DataFrame()
    
    # Drop the helper column
    for df in [train_ratings, val_ratings, test_ratings]:
        if 'timestamp_sort' in df.columns:
            df.drop('timestamp_sort', axis=1, inplace=True)
    
    total = len(train_ratings) + len(val_ratings) + len(test_ratings)
    print(f"Temporal train/val/test split:")
    print(f"  Training:   {len(train_ratings):,} ratings ({len(train_ratings)/total*100:.1f}%)")
    print(f"  Validation: {len(val_ratings):,} ratings ({len(val_ratings)/total*100:.1f}%)")
    print(f"  Test:       {len(test_ratings):,} ratings ({len(test_ratings)/total*100:.1f}%)")
    
    return train_ratings, val_ratings, test_ratings


def create_lightgcn_data(train_ratings, val_ratings=None, test_ratings=None):
    """
    Prepare data structures for LightGCN training.
    
    Returns:
        dict with:
        - n_users: number of unique users
        - n_items: number of unique items
        - user_to_idx: mapping from original user_id to index
        - idx_to_user: mapping from index to original user_id
        - item_to_idx: mapping from original movie_id to index
        - idx_to_item: mapping from index to original movie_id
        - train_edge_index: [2, num_edges] tensor of user-item edges
        - train_user_items: dict mapping user_idx to set of positive item_idx
        - val_user_items: dict mapping user_idx to set of positive item_idx (if val_ratings provided)
        - test_user_items: dict mapping user_idx to set of positive item_idx (if test_ratings provided)
        - adj_matrix: sparse adjacency matrix for normalization
    """
    # Get all unique users and items from training data
    all_users = sorted(train_ratings['userId'].unique())
    all_items = sorted(train_ratings['movieId'].unique())
    
    n_users = len(all_users)
    n_items = len(all_items)
    
    # Create mappings
    user_to_idx = {user_id: idx for idx, user_id in enumerate(all_users)}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
    item_to_idx = {item_id: idx for idx, item_id in enumerate(all_items)}
    idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}
    
    # Create edge index for training data
    user_indices = train_ratings['userId'].map(user_to_idx).values
    item_indices = train_ratings['movieId'].map(item_to_idx).values
    
    # Edge index: [2, num_edges] - bidirectional for undirected graph
    edge_index = torch.tensor([
        np.concatenate([user_indices, item_indices + n_users]),
        np.concatenate([item_indices + n_users, user_indices])
    ], dtype=torch.long)
    
    # Create user-item interaction sets for training
    train_user_items = {}
    for user_id, group in train_ratings.groupby('userId'):
        user_idx = user_to_idx[user_id]
        item_idxs = set(group['movieId'].map(item_to_idx).values)
        train_user_items[user_idx] = item_idxs
    
    # Create user-item interaction sets for validation
    val_user_items = {}
    if val_ratings is not None and len(val_ratings) > 0:
        for user_id, group in val_ratings.groupby('userId'):
            if user_id in user_to_idx:
                user_idx = user_to_idx[user_id]
                # Only include items that are in training set
                item_idxs = set(
                    item_to_idx[item_id] 
                    for item_id in group['movieId'].values 
                    if item_id in item_to_idx
                )
                if item_idxs:
                    val_user_items[user_idx] = item_idxs
    
    # Create user-item interaction sets for test
    test_user_items = {}
    if test_ratings is not None and len(test_ratings) > 0:
        for user_id, group in test_ratings.groupby('userId'):
            if user_id in user_to_idx:
                user_idx = user_to_idx[user_id]
                # Only include items that are in training set
                item_idxs = set(
                    item_to_idx[item_id] 
                    for item_id in group['movieId'].values 
                    if item_id in item_to_idx
                )
                if item_idxs:
                    test_user_items[user_idx] = item_idxs
    
    # Create sparse adjacency matrix for normalization
    adj_matrix = create_normalized_adj_matrix(n_users, n_items, train_ratings, 
                                               user_to_idx, item_to_idx)
    
    print(f"LightGCN data prepared:")
    print(f"  Users: {n_users:,}")
    print(f"  Items: {n_items:,}")
    print(f"  Training interactions: {len(train_ratings):,}")
    print(f"  Edge index shape: {edge_index.shape}")
    
    return {
        'n_users': n_users,
        'n_items': n_items,
        'user_to_idx': user_to_idx,
        'idx_to_user': idx_to_user,
        'item_to_idx': item_to_idx,
        'idx_to_item': idx_to_item,
        'train_edge_index': edge_index,
        'train_user_items': train_user_items,
        'val_user_items': val_user_items,
        'test_user_items': test_user_items,
        'adj_matrix': adj_matrix,
    }


def create_normalized_adj_matrix(n_users, n_items, train_ratings, user_to_idx, item_to_idx):
    """
    Create the normalized adjacency matrix for LightGCN.
    
    The adjacency matrix is:
    A = | 0    R   |
        | R^T  0   |
    
    Where R is the user-item interaction matrix.
    
    Normalized as: D^{-1/2} A D^{-1/2}
    """
    # Create the interaction matrix R
    user_indices = train_ratings['userId'].map(user_to_idx).values
    item_indices = train_ratings['movieId'].map(item_to_idx).values
    
    # Values are 1 for implicit feedback (or could use ratings for explicit)
    values = np.ones(len(train_ratings))
    
    # Create sparse matrix R (n_users x n_items)
    R = csr_matrix((values, (user_indices, item_indices)), shape=(n_users, n_items))
    
    # Create adjacency matrix A
    # Upper right: R, Lower left: R^T
    adj_size = n_users + n_items
    
    # Create the full adjacency matrix in COO format
    row_indices = np.concatenate([
        user_indices,                    # R part (user -> item)
        item_indices + n_users           # R^T part (item -> user)
    ])
    col_indices = np.concatenate([
        item_indices + n_users,          # R part
        user_indices                     # R^T part
    ])
    adj_values = np.concatenate([values, values])
    
    adj_matrix = csr_matrix((adj_values, (row_indices, col_indices)), shape=(adj_size, adj_size))
    
    # Compute degree for normalization
    degrees = np.array(adj_matrix.sum(axis=1)).flatten()
    degrees[degrees == 0] = 1  # Avoid division by zero
    d_inv_sqrt = np.power(degrees, -0.5)
    
    # D^{-1/2} A D^{-1/2}
    d_inv_sqrt_matrix = csr_matrix((d_inv_sqrt, (np.arange(adj_size), np.arange(adj_size))), 
                                    shape=(adj_size, adj_size))
    
    normalized_adj = d_inv_sqrt_matrix @ adj_matrix @ d_inv_sqrt_matrix
    
    return normalized_adj


def sparse_matrix_to_torch(sparse_matrix):
    """Convert scipy sparse matrix to PyTorch sparse tensor."""
    coo = sparse_matrix.tocoo()
    indices = torch.tensor([coo.row, coo.col], dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    shape = torch.Size(coo.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

def build_bipartite_graph(train_ratings):
    G = nx.Graph()
    
    user_nodes = [f"U{u}" for u in train_ratings['userId'].unique()]
    movie_nodes = [f"M{m}" for m in train_ratings['movieId'].unique()]
    
    G.add_nodes_from(user_nodes, bipartite=0, node_type='user')
    G.add_nodes_from(movie_nodes, bipartite=1, node_type='movie')
    
    edges = [(f"U{row['userId']}", f"M{row['movieId']}", {'weight': row['rating']}) 
             for _, row in train_ratings.iterrows()]
    G.add_edges_from(edges)
    
    return G

def compute_projections(graph):
    user_set = {n for n in graph.nodes() if n.startswith('U')}
    movie_set = {n for n in graph.nodes() if n.startswith('M')}
    
    user_projection = bipartite.weighted_projected_graph(graph, user_set)
    movie_projection = bipartite.weighted_projected_graph(graph, movie_set)
    
    return user_projection, movie_projection

def create_user_item_matrix(train_ratings):
    user_ids = sorted(train_ratings['userId'].unique())
    movie_ids = sorted(train_ratings['movieId'].unique())
    
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
    idx_to_movie = {idx: movie_id for movie_id, idx in movie_to_idx.items()}
    
    row_indices = train_ratings['userId'].map(user_to_idx).values
    col_indices = train_ratings['movieId'].map(movie_to_idx).values
    ratings_values = train_ratings['rating'].values
    
    user_item_matrix = csr_matrix(
        (ratings_values, (row_indices, col_indices)), 
        shape=(len(user_ids), len(movie_ids))
    )
    
    return user_item_matrix, user_to_idx, idx_to_user, idx_to_movie

def extract_content_features(movies, keywords_df, train_ratings):
    keywords_df['keywords_list'] = keywords_df['keywords'].apply(parse_keywords)
    keywords_df['keywords_text'] = keywords_df['keywords_list'].apply(lambda x: ' '.join(x))
    
    movies['genres_list'] = movies['genres'].apply(parse_genres)
    movies['genres_text'] = movies['genres_list'].apply(lambda x: ' '.join(x))
    
    content_df = movies[['id', 'title', 'genres_list', 'genres_text']].merge(
        keywords_df[['id', 'keywords_list', 'keywords_text']], 
        on='id', 
        how='left'
    )
    content_df['keywords_text'] = content_df['keywords_text'].fillna('')
    content_df['combined_features'] = content_df['keywords_text'] + ' ' + content_df['genres_text']
    
    valid_content = content_df[content_df['id'].isin(train_ratings['movieId'].unique())].copy()
    
    movie_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(valid_content['id'].values)}
    idx_to_movie_id = {idx: movie_id for movie_id, idx in movie_id_to_idx.items()}
    
    tfidf_keywords = TfidfVectorizer(max_features=500, stop_words='english')
    tfidf_genres = TfidfVectorizer()
    
    keyword_matrix = tfidf_keywords.fit_transform(valid_content['keywords_text'])
    genre_matrix = tfidf_genres.fit_transform(valid_content['genres_text'])
    
    keyword_similarity = cosine_similarity(keyword_matrix)
    genre_similarity = cosine_similarity(genre_matrix)
    
    return valid_content, movie_id_to_idx, idx_to_movie_id, keyword_similarity, genre_similarity

def compute_semantic_embeddings(valid_content, movie_id_to_idx, idx_to_movie_id):
    valid_content['combined_text'] = valid_content.apply(
        lambda row: ' '.join(row['keywords_list'] if isinstance(row['keywords_list'], list) else []) + ' ' + 
                    ' '.join(row['genres_list'] if isinstance(row['genres_list'], list) else []),
        axis=1
    )
    
    valid_content_with_text = valid_content[valid_content['combined_text'].str.len() > 5].copy()
    
    embedding_model = SentenceTransformer(SEMANTIC_MODEL)
    movie_texts = valid_content_with_text['combined_text'].tolist()
    semantic_embeddings = embedding_model.encode(movie_texts, show_progress_bar=False, 
                                                 batch_size=SEMANTIC_BATCH_SIZE)
    
    semantic_similarity = cosine_similarity(semantic_embeddings)
    semantic_movie_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(valid_content_with_text['id'].values)}
    semantic_idx_to_movie_id = {idx: movie_id for movie_id, idx in semantic_movie_id_to_idx.items()}
    
    return semantic_similarity, semantic_movie_id_to_idx, semantic_idx_to_movie_id

def prepare_all_data():
    ratings, movies, keywords_df = load_data()
    ratings, movies = clean_data(ratings, movies)
    train_ratings, test_ratings = create_train_test_split(ratings)
    
    G_full = build_bipartite_graph(train_ratings)
    user_projection, movie_projection = compute_projections(G_full)
    user_item_matrix, user_to_idx, idx_to_user, idx_to_movie = create_user_item_matrix(train_ratings)
    
    valid_content, movie_id_to_idx, idx_to_movie_id, keyword_similarity, genre_similarity = \
        extract_content_features(movies, keywords_df, train_ratings)
    
    semantic_similarity, semantic_movie_id_to_idx, semantic_idx_to_movie_id = \
        compute_semantic_embeddings(valid_content, movie_id_to_idx, idx_to_movie_id)
    
    return {
        'ratings': ratings,
        'movies': movies,
        'train_ratings': train_ratings,
        'test_ratings': test_ratings,
        'G_full': G_full,
        'user_projection': user_projection,
        'movie_projection': movie_projection,
        'user_item_matrix': user_item_matrix,
        'user_to_idx': user_to_idx,
        'idx_to_user': idx_to_user,
        'idx_to_movie': idx_to_movie,
        'valid_content': valid_content,
        'movie_id_to_idx': movie_id_to_idx,
        'idx_to_movie_id': idx_to_movie_id,
        'keyword_similarity': keyword_similarity,
        'genre_similarity': genre_similarity,
        'semantic_similarity': semantic_similarity,
        'semantic_movie_id_to_idx': semantic_movie_id_to_idx,
        'semantic_idx_to_movie_id': semantic_idx_to_movie_id
    }
