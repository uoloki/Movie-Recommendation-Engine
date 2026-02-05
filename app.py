"""
Movie Recommendation Web Interface

A simple Flask web application that provides:
- User selection
- Movie recommendations with scores
- Interactive graph visualization showing why recommendations were made
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request
from collections import defaultdict

from src.config import (
    DATA_DIR, MODELS_DIR, RATINGS_FILE, MOVIES_FILE, 
    DEVICE, LIGHTGCN_CONFIG
)
from src.preprocessing import load_data, clean_data, create_temporal_split, create_lightgcn_data
from src.lightgcn import LightGCN
from src.utils import parse_genres

app = Flask(__name__)

# Global variables to store loaded data and models
data_cache = {}


def load_movie_metadata():
    """Load and process movie metadata for display."""
    movies_path = os.path.join(DATA_DIR, MOVIES_FILE)
    movies = pd.read_csv(movies_path, low_memory=False)
    movies['id'] = pd.to_numeric(movies['id'], errors='coerce')
    movies = movies.dropna(subset=['id', 'title'])
    movies['id'] = movies['id'].astype(int)
    
    # Parse genres
    movies['genres_list'] = movies['genres'].apply(parse_genres)
    movies['genres_str'] = movies['genres_list'].apply(lambda x: ', '.join(x) if x else 'Unknown')
    
    # Get poster path and overview
    movies['poster_path'] = movies.get('poster_path', '')
    movies['overview'] = movies.get('overview', '').fillna('')
    movies['vote_average'] = pd.to_numeric(movies.get('vote_average', 0), errors='coerce').fillna(0)
    
    return movies


def initialize_data():
    """Load data and model on startup."""
    global data_cache
    
    print("Loading data...")
    ratings, movies, keywords_df = load_data()
    ratings, movies = clean_data(ratings, movies)
    
    # Create temporal split
    train_ratings, val_ratings, test_ratings = create_temporal_split(ratings)
    
    # Create LightGCN data structures
    print("Preparing LightGCN data structures...")
    lightgcn_data = create_lightgcn_data(train_ratings, val_ratings, test_ratings)
    
    # Load movie metadata with full details
    movies_full = load_movie_metadata()
    
    # Load trained model
    model_path = os.path.join(MODELS_DIR, 'lightgcn_best.pt')
    
    print(f"Loading model from {model_path}...")
    model = LightGCN(
        n_users=lightgcn_data['n_users'],
        n_items=lightgcn_data['n_items'],
        embedding_dim=LIGHTGCN_CONFIG['embedding_dim'],
        n_layers=LIGHTGCN_CONFIG['n_layers'],
        dropout=LIGHTGCN_CONFIG['dropout']
    )
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        # Handle different save formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Model loaded successfully! (from checkpoint with config)")
        else:
            model.load_state_dict(checkpoint)
            print("Model loaded successfully!")
    else:
        print(f"Warning: Model file not found at {model_path}. Using random weights.")
    
    model.to(DEVICE)
    model.eval()
    
    # Set adjacency matrix
    model.set_adj_matrix(lightgcn_data['adj_matrix'])
    
    # Create user info mapping
    user_stats = train_ratings.groupby('userId').agg({
        'rating': ['count', 'mean'],
        'movieId': list
    }).reset_index()
    user_stats.columns = ['userId', 'num_ratings', 'avg_rating', 'rated_movies']
    
    # Store in cache
    data_cache['model'] = model
    data_cache['lightgcn_data'] = lightgcn_data
    data_cache['movies'] = movies_full
    data_cache['ratings'] = ratings
    data_cache['train_ratings'] = train_ratings
    data_cache['user_stats'] = user_stats.set_index('userId').to_dict('index')
    
    # Create reverse mappings
    data_cache['idx_to_user'] = {v: k for k, v in lightgcn_data['user_to_idx'].items()}
    data_cache['idx_to_item'] = {v: k for k, v in lightgcn_data['item_to_idx'].items()}
    
    print(f"Initialized with {lightgcn_data['n_users']} users and {lightgcn_data['n_items']} items")
    
    return data_cache


def get_recommendations(user_id, top_k=10):
    """Get top-K recommendations for a user."""
    model = data_cache['model']
    lightgcn_data = data_cache['lightgcn_data']
    movies = data_cache['movies']
    
    user_to_idx = lightgcn_data['user_to_idx']
    idx_to_item = data_cache['idx_to_item']
    train_user_items = lightgcn_data['train_user_items']
    
    if user_id not in user_to_idx:
        return []
    
    user_idx = user_to_idx[user_id]
    
    # Get model predictions
    with torch.no_grad():
        user_tensor = torch.LongTensor([user_idx]).to(DEVICE)
        scores = model.get_all_ratings(user_tensor).cpu().numpy().flatten()
    
    # Exclude items already rated in training
    train_items = train_user_items.get(user_idx, set())
    
    # Get top-K items not in training set
    item_scores = []
    for item_idx, score in enumerate(scores):
        if item_idx not in train_items:
            movie_id = idx_to_item.get(item_idx)
            if movie_id is not None:
                item_scores.append((movie_id, float(score)))
    
    # Sort by score descending
    item_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get movie details
    recommendations = []
    for movie_id, score in item_scores[:top_k]:
        movie_info = movies[movies['id'] == movie_id]
        if len(movie_info) > 0:
            movie = movie_info.iloc[0]
            recommendations.append({
                'movie_id': int(movie_id),
                'title': movie['title'],
                'genres': movie['genres_str'],
                'score': round(score, 4),
                'vote_average': round(float(movie['vote_average']), 1),
                'overview': str(movie['overview'])[:200] + '...' if len(str(movie['overview'])) > 200 else str(movie['overview'])
            })
    
    return recommendations


def get_user_history(user_id, limit=20):
    """Get user's rating history."""
    train_ratings = data_cache['train_ratings']
    movies = data_cache['movies']
    
    user_ratings = train_ratings[train_ratings['userId'] == user_id].copy()
    user_ratings = user_ratings.sort_values('rating', ascending=False).head(limit)
    
    history = []
    for _, row in user_ratings.iterrows():
        movie_info = movies[movies['id'] == row['movieId']]
        if len(movie_info) > 0:
            movie = movie_info.iloc[0]
            history.append({
                'movie_id': int(row['movieId']),
                'title': movie['title'],
                'genres': movie['genres_str'],
                'rating': float(row['rating'])
            })
    
    return history


def get_graph_data(user_id, recommendations, history):
    """
    Generate graph data for visualization.
    Shows:
    - The user node
    - Movies the user has rated (with rating as edge weight)
    - Recommended movies
    - Connections showing why recommendations were made
    """
    model = data_cache['model']
    lightgcn_data = data_cache['lightgcn_data']
    movies = data_cache['movies']
    
    user_to_idx = lightgcn_data['user_to_idx']
    item_to_idx = lightgcn_data['item_to_idx']
    
    if user_id not in user_to_idx:
        return {'nodes': [], 'edges': []}
    
    user_idx = user_to_idx[user_id]
    
    # Get embeddings
    with torch.no_grad():
        user_emb, item_emb = model()
        user_embedding = user_emb[user_idx].cpu().numpy()
    
    nodes = []
    edges = []
    
    # Add user node
    nodes.append({
        'id': f'user_{user_id}',
        'label': f'User {user_id}',
        'type': 'user',
        'group': 'user',
        'size': 30
    })
    
    # Add rated movies (history)
    history_ids = set()
    for item in history[:10]:  # Limit to top 10 for clarity
        movie_id = item['movie_id']
        history_ids.add(movie_id)
        nodes.append({
            'id': f'movie_{movie_id}',
            'label': item['title'][:25] + ('...' if len(item['title']) > 25 else ''),
            'full_title': item['title'],
            'type': 'rated',
            'group': 'rated',
            'rating': item['rating'],
            'genres': item['genres'],
            'size': 15 + item['rating'] * 2
        })
        edges.append({
            'from': f'user_{user_id}',
            'to': f'movie_{movie_id}',
            'label': f'{item["rating"]:.1f}',
            'value': item['rating'],
            'type': 'rated'
        })
    
    # Add recommended movies
    rec_ids = set()
    for i, rec in enumerate(recommendations[:8]):  # Limit to top 8
        movie_id = rec['movie_id']
        if movie_id not in history_ids:
            rec_ids.add(movie_id)
            nodes.append({
                'id': f'movie_{movie_id}',
                'label': rec['title'][:25] + ('...' if len(rec['title']) > 25 else ''),
                'full_title': rec['title'],
                'type': 'recommended',
                'group': 'recommended',
                'score': rec['score'],
                'genres': rec['genres'],
                'rank': i + 1,
                'size': 20 - i
            })
            edges.append({
                'from': f'user_{user_id}',
                'to': f'movie_{movie_id}',
                'label': f'#{i+1}',
                'value': rec['score'],
                'type': 'recommended',
                'dashes': True
            })
    
    # Find genre connections between rated and recommended movies
    rated_genres = defaultdict(list)
    for item in history[:10]:
        for genre in item['genres'].split(', '):
            if genre and genre != 'Unknown':
                rated_genres[genre].append(item['movie_id'])
    
    # Add genre-based similarity edges
    for rec in recommendations[:8]:
        rec_genres = rec['genres'].split(', ')
        for genre in rec_genres:
            if genre in rated_genres:
                # Connect to one movie of same genre
                similar_movie = rated_genres[genre][0]
                if similar_movie in history_ids and rec['movie_id'] in rec_ids:
                    edges.append({
                        'from': f'movie_{similar_movie}',
                        'to': f'movie_{rec["movie_id"]}',
                        'label': genre[:10],
                        'type': 'similarity',
                        'dashes': [2, 2],
                        'color': '#aaaaaa'
                    })
                break
    
    return {'nodes': nodes, 'edges': edges}


def get_embedding_visualization(user_id, recommendations, history):
    """
    Generate 2D embedding visualization data using PCA.
    Shows user embedding relative to rated and recommended items.
    """
    model = data_cache['model']
    lightgcn_data = data_cache['lightgcn_data']
    
    user_to_idx = lightgcn_data['user_to_idx']
    item_to_idx = lightgcn_data['item_to_idx']
    
    if user_id not in user_to_idx:
        return {'points': []}
    
    user_idx = user_to_idx[user_id]
    
    # Collect embeddings
    with torch.no_grad():
        user_emb, item_emb = model()
        user_embedding = user_emb[user_idx].cpu().numpy()
        
        embeddings = [user_embedding]
        labels = [{'type': 'user', 'label': f'User {user_id}'}]
        
        # Add rated movies
        for item in history[:15]:
            if item['movie_id'] in item_to_idx:
                item_idx = item_to_idx[item['movie_id']]
                embeddings.append(item_emb[item_idx].cpu().numpy())
                labels.append({
                    'type': 'rated',
                    'label': item['title'][:20],
                    'rating': item['rating']
                })
        
        # Add recommended movies
        for rec in recommendations[:10]:
            if rec['movie_id'] in item_to_idx:
                item_idx = item_to_idx[rec['movie_id']]
                embeddings.append(item_emb[item_idx].cpu().numpy())
                labels.append({
                    'type': 'recommended',
                    'label': rec['title'][:20],
                    'score': rec['score']
                })
    
    # Simple PCA for 2D projection
    embeddings = np.array(embeddings)
    if len(embeddings) > 1:
        # Center the data
        mean = embeddings.mean(axis=0)
        centered = embeddings - mean
        
        # Compute covariance and eigenvectors
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # Sort by eigenvalue descending
        idx = eigenvalues.argsort()[::-1]
        eigenvectors = eigenvectors[:, idx]
        
        # Project to 2D
        projected = centered @ eigenvectors[:, :2]
        
        # Scale to reasonable range
        projected = projected / (np.abs(projected).max() + 1e-8) * 100
    else:
        projected = np.array([[0, 0]])
    
    # Build points data
    points = []
    for i, (coord, label) in enumerate(zip(projected, labels)):
        points.append({
            'x': float(coord[0]),
            'y': float(coord[1]),
            **label
        })
    
    return {'points': points}


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/users')
def get_users():
    """Get list of available users."""
    lightgcn_data = data_cache['lightgcn_data']
    user_stats = data_cache['user_stats']
    
    users = []
    for user_id in sorted(lightgcn_data['user_to_idx'].keys()):
        stats = user_stats.get(user_id, {})
        users.append({
            'id': int(user_id),
            'num_ratings': stats.get('num_ratings', 0),
            'avg_rating': round(stats.get('avg_rating', 0), 2)
        })
    
    return jsonify(users)


@app.route('/api/recommend/<int:user_id>')
def recommend(user_id):
    """Get recommendations for a user."""
    top_k = request.args.get('top_k', 10, type=int)
    
    recommendations = get_recommendations(user_id, top_k)
    history = get_user_history(user_id)
    graph_data = get_graph_data(user_id, recommendations, history)
    embedding_data = get_embedding_visualization(user_id, recommendations, history)
    
    user_stats = data_cache['user_stats'].get(user_id, {})
    
    return jsonify({
        'user_id': user_id,
        'user_stats': {
            'num_ratings': user_stats.get('num_ratings', 0),
            'avg_rating': round(user_stats.get('avg_rating', 0), 2)
        },
        'recommendations': recommendations,
        'history': history,
        'graph': graph_data,
        'embeddings': embedding_data
    })


@app.route('/api/model_info')
def model_info():
    """Get model information."""
    lightgcn_data = data_cache['lightgcn_data']
    
    return jsonify({
        'model_type': 'LightGCN',
        'n_users': lightgcn_data['n_users'],
        'n_items': lightgcn_data['n_items'],
        'embedding_dim': LIGHTGCN_CONFIG['embedding_dim'],
        'n_layers': LIGHTGCN_CONFIG['n_layers'],
        'total_interactions': len(data_cache['train_ratings'])
    })


if __name__ == '__main__':
    # Initialize data and model
    initialize_data()
    
    # Run the app
    print("\n" + "="*50)
    print("Movie Recommendation System Web Interface")
    print("="*50)
    print("Open http://localhost:5000 in your browser")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
