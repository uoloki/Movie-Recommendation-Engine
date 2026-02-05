"""
Generate all EDA visualizations for the project report.
Run this script to create visualization assets in the results folder.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import json

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import DATA_DIR, RESULTS_DIR, RATINGS_FILE, MOVIES_FILE, KEYWORDS_FILE
from src.utils import parse_genres, parse_keywords

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

def load_raw_data():
    """Load raw data files."""
    ratings = pd.read_csv(os.path.join(DATA_DIR, RATINGS_FILE))
    movies = pd.read_csv(os.path.join(DATA_DIR, MOVIES_FILE), low_memory=False)
    keywords = pd.read_csv(os.path.join(DATA_DIR, KEYWORDS_FILE))
    return ratings, movies, keywords


def plot_data_overview(ratings, movies, keywords, save_path):
    """Create overview statistics visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Dataset sizes
    sizes = {
        'Ratings': len(ratings),
        'Movies\n(metadata)': len(movies),
        'Keywords': len(keywords)
    }
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    axes[0, 0].bar(sizes.keys(), sizes.values(), color=colors, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_title('Dataset Sizes', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Number of Records', fontsize=12)
    for i, (k, v) in enumerate(sizes.items()):
        axes[0, 0].text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold', fontsize=11)
    axes[0, 0].set_ylim(0, max(sizes.values()) * 1.15)
    
    # Unique counts
    unique_counts = {
        'Users': ratings['userId'].nunique(),
        'Rated\nMovies': ratings['movieId'].nunique(),
        'All\nMovies': len(movies)
    }
    axes[0, 1].bar(unique_counts.keys(), unique_counts.values(), color=['#FFA07A', '#98D8C8', '#C7CEEA'], 
                   edgecolor='black', linewidth=1.5)
    axes[0, 1].set_title('Unique Entities', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Count', fontsize=12)
    for i, (k, v) in enumerate(unique_counts.items()):
        axes[0, 1].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold', fontsize=11)
    axes[0, 1].set_ylim(0, max(unique_counts.values()) * 1.15)
    
    # Rating statistics
    rating_stats = {
        'Min': ratings['rating'].min(),
        'Max': ratings['rating'].max(),
        'Mean': ratings['rating'].mean(),
        'Median': ratings['rating'].median(),
        'Std': ratings['rating'].std()
    }
    colors2 = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    bars = axes[0, 2].bar(rating_stats.keys(), rating_stats.values(), color=colors2, 
                          edgecolor='black', linewidth=1.5)
    axes[0, 2].set_title('Rating Statistics', fontsize=14, fontweight='bold')
    axes[0, 2].set_ylabel('Value', fontsize=12)
    for bar, val in zip(bars, rating_stats.values()):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                       f'{val:.2f}', ha='center', fontweight='bold', fontsize=10)
    
    # Sparsity visualization
    n_users = ratings['userId'].nunique()
    n_movies = ratings['movieId'].nunique()
    n_ratings = len(ratings)
    possible = n_users * n_movies
    sparsity = (1 - n_ratings / possible) * 100
    
    axes[1, 0].pie([n_ratings, possible - n_ratings], 
                   labels=['Observed\nRatings', 'Missing\nValues'],
                   colors=['#4ECDC4', '#E8E8E8'],
                   autopct='%1.2f%%', startangle=90,
                   explode=(0.05, 0), textprops={'fontsize': 11, 'fontweight': 'bold'})
    axes[1, 0].set_title(f'Matrix Sparsity: {sparsity:.2f}%', fontsize=14, fontweight='bold')
    
    # Rating distribution
    rating_counts = ratings['rating'].value_counts().sort_index()
    axes[1, 1].bar(rating_counts.index, rating_counts.values, color='#FF6B6B', 
                   edgecolor='black', linewidth=1.5, width=0.4)
    axes[1, 1].set_title('Rating Value Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Rating', fontsize=12)
    axes[1, 1].set_ylabel('Frequency', fontsize=12)
    axes[1, 1].set_xticks(rating_counts.index)
    
    # Time range
    ratings['timestamp_dt'] = pd.to_datetime(ratings['timestamp'], unit='s')
    time_stats = {
        'Start': ratings['timestamp_dt'].min().strftime('%Y-%m-%d'),
        'End': ratings['timestamp_dt'].max().strftime('%Y-%m-%d'),
        'Duration': f"{(ratings['timestamp_dt'].max() - ratings['timestamp_dt'].min()).days} days"
    }
    stats_text = f"""Dataset Time Range:
    
    First Rating: {time_stats['Start']}
    Last Rating:  {time_stats['End']}
    Duration:     {time_stats['Duration']}
    
    Total Ratings: {n_ratings:,}
    Unique Users:  {n_users:,}
    Unique Movies: {n_movies:,}
    
    Sparsity: {sparsity:.4f}%
    Density:  {100-sparsity:.4f}%
    """
    axes[1, 2].text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                    verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1, 2].axis('off')
    axes[1, 2].set_title('Dataset Summary', fontsize=14, fontweight='bold')
    
    plt.suptitle('MovieLens Dataset Overview', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_rating_analysis(ratings, save_path):
    """Detailed rating analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Rating histogram
    axes[0, 0].hist(ratings['rating'], bins=20, edgecolor='black', color='#FF6B6B', alpha=0.7)
    axes[0, 0].axvline(ratings['rating'].mean(), color='blue', linestyle='--', linewidth=2,
                       label=f'Mean: {ratings["rating"].mean():.2f}')
    axes[0, 0].axvline(ratings['rating'].median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {ratings["rating"].median():.2f}')
    axes[0, 0].set_title('Rating Distribution (Histogram)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Rating', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].legend(fontsize=10)
    
    # Rating value counts
    rating_counts = ratings['rating'].value_counts().sort_index()
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(rating_counts)))
    axes[0, 1].bar(rating_counts.index.astype(str), rating_counts.values, color=colors, 
                   edgecolor='black', linewidth=1.5)
    axes[0, 1].set_title('Rating Counts by Value', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Rating', fontsize=12)
    axes[0, 1].set_ylabel('Count', fontsize=12)
    for i, (idx, val) in enumerate(rating_counts.items()):
        axes[0, 1].text(i, val + 500, f'{val:,}', ha='center', fontsize=9, rotation=45)
    
    # Cumulative distribution
    sorted_ratings = np.sort(ratings['rating'])
    cumulative = np.arange(1, len(sorted_ratings) + 1) / len(sorted_ratings)
    axes[1, 0].plot(sorted_ratings, cumulative, linewidth=2, color='#4ECDC4')
    axes[1, 0].fill_between(sorted_ratings, cumulative, alpha=0.3, color='#4ECDC4')
    axes[1, 0].set_title('Cumulative Rating Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Rating', fontsize=12)
    axes[1, 0].set_ylabel('Cumulative Proportion', fontsize=12)
    axes[1, 0].axhline(0.5, color='red', linestyle='--', alpha=0.7, label='50th percentile')
    axes[1, 0].legend()
    
    # Box plot by rating category
    ratings['rating_cat'] = pd.cut(ratings['rating'], bins=[0, 2, 3, 4, 5], 
                                    labels=['Poor (≤2)', 'Average (2-3)', 'Good (3-4)', 'Excellent (4-5)'])
    rating_cat_counts = ratings['rating_cat'].value_counts()
    colors = ['#FF6B6B', '#FFA07A', '#98D8C8', '#4ECDC4']
    axes[1, 1].pie(rating_cat_counts.values, labels=rating_cat_counts.index, colors=colors,
                   autopct='%1.1f%%', startangle=90, explode=(0.02, 0.02, 0.02, 0.02),
                   textprops={'fontsize': 10, 'fontweight': 'bold'})
    axes[1, 1].set_title('Rating Categories', fontsize=14, fontweight='bold')
    
    plt.suptitle('Rating Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_user_analysis(ratings, save_path):
    """User activity analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    user_counts = ratings.groupby('userId').size()
    
    # Distribution of ratings per user
    axes[0, 0].hist(user_counts, bins=50, edgecolor='black', color='#45B7D1', alpha=0.7)
    axes[0, 0].axvline(user_counts.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {user_counts.mean():.1f}')
    axes[0, 0].axvline(user_counts.median(), color='orange', linestyle='--', linewidth=2,
                       label=f'Median: {user_counts.median():.1f}')
    axes[0, 0].set_title('Ratings per User Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Ratings', fontsize=12)
    axes[0, 0].set_ylabel('Number of Users', fontsize=12)
    axes[0, 0].legend()
    
    # Top 20 users
    top_users = user_counts.nlargest(20)
    axes[0, 1].barh(range(len(top_users)), top_users.values, color='#4ECDC4', edgecolor='black')
    axes[0, 1].set_yticks(range(len(top_users)))
    axes[0, 1].set_yticklabels([f'User {uid}' for uid in top_users.index])
    axes[0, 1].set_title('Top 20 Most Active Users', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Ratings', fontsize=12)
    axes[0, 1].invert_yaxis()
    
    # User rating behavior - average rating per user
    user_avg_rating = ratings.groupby('userId')['rating'].mean()
    axes[1, 0].hist(user_avg_rating, bins=30, edgecolor='black', color='#FFA07A', alpha=0.7)
    axes[1, 0].axvline(user_avg_rating.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {user_avg_rating.mean():.2f}')
    axes[1, 0].set_title('Average Rating per User Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Average Rating', fontsize=12)
    axes[1, 0].set_ylabel('Number of Users', fontsize=12)
    axes[1, 0].legend()
    
    # User activity categories
    user_cats = pd.cut(user_counts, bins=[0, 20, 50, 100, 500, float('inf')],
                       labels=['Casual\n(≤20)', 'Light\n(21-50)', 'Moderate\n(51-100)', 
                              'Active\n(101-500)', 'Power\n(>500)'])
    cat_counts = user_cats.value_counts()
    colors = ['#E8E8E8', '#C7CEEA', '#98D8C8', '#4ECDC4', '#FF6B6B']
    axes[1, 1].pie(cat_counts.values, labels=cat_counts.index, colors=colors,
                   autopct='%1.1f%%', startangle=90,
                   textprops={'fontsize': 10, 'fontweight': 'bold'})
    axes[1, 1].set_title('User Activity Categories', fontsize=14, fontweight='bold')
    
    plt.suptitle('User Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_movie_analysis(ratings, movies, save_path):
    """Movie popularity analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    movie_counts = ratings.groupby('movieId').size()
    
    # Distribution of ratings per movie
    axes[0, 0].hist(movie_counts, bins=50, edgecolor='black', color='#FF6B6B', alpha=0.7)
    axes[0, 0].axvline(movie_counts.mean(), color='blue', linestyle='--', linewidth=2,
                       label=f'Mean: {movie_counts.mean():.1f}')
    axes[0, 0].axvline(movie_counts.median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {movie_counts.median():.1f}')
    axes[0, 0].set_title('Ratings per Movie Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Ratings', fontsize=12)
    axes[0, 0].set_ylabel('Number of Movies', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].set_yscale('log')
    
    # Top 20 movies
    top_movies = movie_counts.nlargest(20)
    # Get movie titles
    movies['id'] = pd.to_numeric(movies['id'], errors='coerce')
    movie_titles = {}
    for mid in top_movies.index:
        title_row = movies[movies['id'] == mid]
        if len(title_row) > 0:
            title = str(title_row.iloc[0]['title'])[:25]
            movie_titles[mid] = title
        else:
            movie_titles[mid] = f'Movie {mid}'
    
    axes[0, 1].barh(range(len(top_movies)), top_movies.values, color='#4ECDC4', edgecolor='black')
    axes[0, 1].set_yticks(range(len(top_movies)))
    axes[0, 1].set_yticklabels([movie_titles.get(mid, f'Movie {mid}') for mid in top_movies.index], fontsize=9)
    axes[0, 1].set_title('Top 20 Most Rated Movies', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Ratings', fontsize=12)
    axes[0, 1].invert_yaxis()
    
    # Average rating per movie
    movie_avg_rating = ratings.groupby('movieId')['rating'].mean()
    axes[1, 0].hist(movie_avg_rating, bins=30, edgecolor='black', color='#98D8C8', alpha=0.7)
    axes[1, 0].axvline(movie_avg_rating.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {movie_avg_rating.mean():.2f}')
    axes[1, 0].set_title('Average Rating per Movie Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Average Rating', fontsize=12)
    axes[1, 0].set_ylabel('Number of Movies', fontsize=12)
    axes[1, 0].legend()
    
    # Long-tail distribution (log-log plot)
    sorted_counts = movie_counts.sort_values(ascending=False).values
    ranks = np.arange(1, len(sorted_counts) + 1)
    axes[1, 1].loglog(ranks, sorted_counts, 'o-', markersize=2, alpha=0.7, color='#C7CEEA')
    axes[1, 1].set_title('Long-Tail Distribution (Log-Log)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Movie Rank', fontsize=12)
    axes[1, 1].set_ylabel('Number of Ratings', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Movie Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_genre_analysis(movies, keywords, save_path):
    """Genre and content analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Parse genres
    movies['genres_list'] = movies['genres'].apply(parse_genres)
    all_genres = []
    for genres in movies['genres_list'].dropna():
        if isinstance(genres, list):
            all_genres.extend(genres)
    
    genre_counts = Counter(all_genres)
    top_genres = dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:15])
    
    # Top genres bar chart
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_genres)))
    axes[0, 0].barh(list(top_genres.keys()), list(top_genres.values()), color=colors, edgecolor='black')
    axes[0, 0].set_title('Top 15 Movie Genres', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Movies', fontsize=12)
    axes[0, 0].invert_yaxis()
    
    # Genres per movie
    genre_per_movie = movies['genres_list'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    axes[0, 1].hist(genre_per_movie, bins=range(0, max(genre_per_movie)+2), 
                    edgecolor='black', color='#FF6B6B', alpha=0.7)
    axes[0, 1].set_title('Number of Genres per Movie', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Genres', fontsize=12)
    axes[0, 1].set_ylabel('Number of Movies', fontsize=12)
    axes[0, 1].axvline(genre_per_movie.mean(), color='blue', linestyle='--', 
                       label=f'Mean: {genre_per_movie.mean():.2f}')
    axes[0, 1].legend()
    
    # Parse keywords
    keywords['keywords_list'] = keywords['keywords'].apply(parse_keywords)
    all_keywords = []
    for kws in keywords['keywords_list'].dropna():
        if isinstance(kws, list):
            all_keywords.extend(kws)
    
    keyword_counts = Counter(all_keywords)
    top_keywords = dict(sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)[:15])
    
    # Top keywords
    colors_kw = plt.cm.plasma(np.linspace(0.2, 0.8, len(top_keywords)))
    axes[1, 0].barh(list(top_keywords.keys()), list(top_keywords.values()), color=colors_kw, edgecolor='black')
    axes[1, 0].set_title('Top 15 Movie Keywords', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Frequency', fontsize=12)
    axes[1, 0].invert_yaxis()
    
    # Keywords per movie
    keywords_per_movie = keywords['keywords_list'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    axes[1, 1].hist(keywords_per_movie, bins=30, edgecolor='black', color='#4ECDC4', alpha=0.7)
    axes[1, 1].set_title('Number of Keywords per Movie', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Keywords', fontsize=12)
    axes[1, 1].set_ylabel('Number of Movies', fontsize=12)
    axes[1, 1].axvline(keywords_per_movie.mean(), color='red', linestyle='--',
                       label=f'Mean: {keywords_per_movie.mean():.2f}')
    axes[1, 1].legend()
    
    plt.suptitle('Content Analysis (Genres & Keywords)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_temporal_analysis(ratings, save_path):
    """Temporal patterns analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    ratings['timestamp_dt'] = pd.to_datetime(ratings['timestamp'], unit='s')
    ratings['year'] = ratings['timestamp_dt'].dt.year
    ratings['month'] = ratings['timestamp_dt'].dt.month
    ratings['day_of_week'] = ratings['timestamp_dt'].dt.day_name()
    ratings['hour'] = ratings['timestamp_dt'].dt.hour
    
    # Ratings over time (yearly)
    yearly_counts = ratings['year'].value_counts().sort_index()
    axes[0, 0].fill_between(yearly_counts.index, yearly_counts.values, alpha=0.4, color='#4ECDC4')
    axes[0, 0].plot(yearly_counts.index, yearly_counts.values, 'o-', linewidth=2, 
                    markersize=8, color='#4ECDC4')
    axes[0, 0].set_title('Ratings Over Time (Yearly)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Year', fontsize=12)
    axes[0, 0].set_ylabel('Number of Ratings', fontsize=12)
    axes[0, 0].grid(alpha=0.3)
    
    # Ratings by month
    monthly_counts = ratings['month'].value_counts().sort_index()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    axes[0, 1].bar(month_names, monthly_counts.values, color='#FF6B6B', edgecolor='black')
    axes[0, 1].set_title('Ratings by Month', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Month', fontsize=12)
    axes[0, 1].set_ylabel('Number of Ratings', fontsize=12)
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Ratings by day of week
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_counts = ratings['day_of_week'].value_counts().reindex(day_order)
    colors_days = plt.cm.coolwarm(np.linspace(0.2, 0.8, 7))
    axes[1, 0].bar(day_order, day_counts.values, color=colors_days, edgecolor='black')
    axes[1, 0].set_title('Ratings by Day of Week', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Day', fontsize=12)
    axes[1, 0].set_ylabel('Number of Ratings', fontsize=12)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Average rating over time
    yearly_avg = ratings.groupby('year')['rating'].mean()
    axes[1, 1].plot(yearly_avg.index, yearly_avg.values, 'o-', linewidth=2, 
                    markersize=8, color='#45B7D1')
    axes[1, 1].axhline(ratings['rating'].mean(), color='red', linestyle='--', 
                       label=f'Overall Mean: {ratings["rating"].mean():.2f}')
    axes[1, 1].set_title('Average Rating Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Year', fontsize=12)
    axes[1, 1].set_ylabel('Average Rating', fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].set_ylim(3, 4)
    
    plt.suptitle('Temporal Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_engineering(ratings, save_path):
    """Visualization of feature engineering process."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    n_users = ratings['userId'].nunique()
    n_movies = ratings['movieId'].nunique()
    n_ratings = len(ratings)
    
    # 1. Bipartite graph representation
    ax = axes[0, 0]
    ax.text(0.5, 0.85, 'Bipartite Graph', fontsize=14, fontweight='bold', 
            ha='center', transform=ax.transAxes)
    ax.text(0.5, 0.7, f'Users (U): {n_users}', fontsize=12, ha='center', 
            transform=ax.transAxes, color='#4ECDC4')
    ax.text(0.5, 0.55, f'Movies (M): {n_movies}', fontsize=12, ha='center', 
            transform=ax.transAxes, color='#FF6B6B')
    ax.text(0.5, 0.4, f'Edges (Ratings): {n_ratings}', fontsize=12, ha='center', 
            transform=ax.transAxes, color='#45B7D1')
    ax.text(0.5, 0.2, 'G = (U ∪ M, E)\nEdge weight = rating value', fontsize=11, 
            ha='center', transform=ax.transAxes, family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.axis('off')
    ax.set_title('Graph Structure', fontsize=13, fontweight='bold')
    
    # 2. User-Item matrix visualization
    ax = axes[0, 1]
    # Create a small sample matrix for visualization
    sample_users = ratings['userId'].unique()[:20]
    sample_movies = ratings['movieId'].unique()[:30]
    sample = ratings[ratings['userId'].isin(sample_users) & ratings['movieId'].isin(sample_movies)]
    
    matrix = np.zeros((20, 30))
    user_map = {u: i for i, u in enumerate(sample_users)}
    movie_map = {m: i for i, m in enumerate(sample_movies)}
    for _, row in sample.iterrows():
        if row['userId'] in user_map and row['movieId'] in movie_map:
            matrix[user_map[row['userId']], movie_map[row['movieId']]] = row['rating']
    
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    ax.set_title('User-Item Matrix (Sample 20×30)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Movies', fontsize=11)
    ax.set_ylabel('Users', fontsize=11)
    plt.colorbar(im, ax=ax, label='Rating')
    
    # 3. LightGCN embedding space concept
    ax = axes[0, 2]
    np.random.seed(42)
    user_embs = np.random.randn(30, 2)
    item_embs = np.random.randn(30, 2) + [2, 0]
    ax.scatter(user_embs[:, 0], user_embs[:, 1], c='#4ECDC4', s=100, label='User Embeddings', alpha=0.7)
    ax.scatter(item_embs[:, 0], item_embs[:, 1], c='#FF6B6B', s=100, label='Item Embeddings', alpha=0.7)
    # Draw some edges
    for i in range(5):
        ax.plot([user_embs[i, 0], item_embs[i, 0]], 
                [user_embs[i, 1], item_embs[i, 1]], 'gray', alpha=0.3, linewidth=1)
    ax.set_title('LightGCN Embedding Space (Conceptual)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Dimension 1', fontsize=11)
    ax.set_ylabel('Dimension 2', fontsize=11)
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 4. Graph convolution illustration
    ax = axes[1, 0]
    ax.text(0.5, 0.9, 'LightGCN Propagation', fontsize=14, fontweight='bold', 
            ha='center', transform=ax.transAxes)
    equations = [
        'Layer 0: E⁽⁰⁾ = Embeddings',
        'Layer l: E⁽ˡ⁺¹⁾ = (D⁻¹/²AD⁻¹/²)E⁽ˡ⁾',
        'Final:   E = mean(E⁽⁰⁾, ..., E⁽ᴸ⁾)',
        'Score:   ŷᵤᵢ = eᵤ · eᵢ'
    ]
    for i, eq in enumerate(equations):
        ax.text(0.5, 0.7 - i*0.15, eq, fontsize=11, ha='center', 
                transform=ax.transAxes, family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.axis('off')
    
    # 5. BPR Loss illustration
    ax = axes[1, 1]
    ax.text(0.5, 0.9, 'BPR Loss Function', fontsize=14, fontweight='bold', 
            ha='center', transform=ax.transAxes)
    bpr_text = """
    For (user, pos_item, neg_item):
    
    L = -log σ(ŷᵤ,ₚₒₛ - ŷᵤ,ₙₑ𝓰)
    
    Goal: score(pos) > score(neg)
    """
    ax.text(0.5, 0.5, bpr_text, fontsize=11, ha='center', va='center',
            transform=ax.transAxes, family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax.axis('off')
    
    # 6. Train/Val/Test split visualization
    ax = axes[1, 2]
    split_sizes = [80, 10, 10]
    colors = ['#4ECDC4', '#FFA07A', '#FF6B6B']
    labels = ['Train (80%)', 'Validation (10%)', 'Test (10%)']
    wedges, texts, autotexts = ax.pie(split_sizes, labels=labels, colors=colors,
                                       autopct='%1.0f%%', startangle=90,
                                       textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax.set_title('Temporal Data Split', fontsize=13, fontweight='bold')
    
    plt.suptitle('Feature Engineering & Model Architecture', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    """Generate all EDA visualizations."""
    print("="*60)
    print(" Generating EDA Visualizations")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    ratings, movies, keywords = load_raw_data()
    print(f"  Ratings: {len(ratings):,}")
    print(f"  Movies: {len(movies):,}")
    print(f"  Keywords: {len(keywords):,}")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    plot_data_overview(ratings, movies, keywords, 
                       os.path.join(RESULTS_DIR, 'eda_data_overview.png'))
    
    plot_rating_analysis(ratings,
                         os.path.join(RESULTS_DIR, 'eda_rating_analysis.png'))
    
    plot_user_analysis(ratings,
                       os.path.join(RESULTS_DIR, 'eda_user_analysis.png'))
    
    plot_movie_analysis(ratings, movies,
                        os.path.join(RESULTS_DIR, 'eda_movie_analysis.png'))
    
    plot_genre_analysis(movies, keywords,
                        os.path.join(RESULTS_DIR, 'eda_genre_keywords.png'))
    
    plot_temporal_analysis(ratings,
                           os.path.join(RESULTS_DIR, 'eda_temporal_analysis.png'))
    
    plot_feature_engineering(ratings,
                             os.path.join(RESULTS_DIR, 'eda_feature_engineering.png'))
    
    print("\n" + "="*60)
    print(" All visualizations generated successfully!")
    print(f" Output directory: {RESULTS_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
