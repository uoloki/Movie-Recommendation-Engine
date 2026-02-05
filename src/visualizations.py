import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter

def plot_rating_distribution(ratings_df, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ratings_df['rating'].hist(bins=20, ax=axes[0], edgecolor='black', color='#FF6B6B')
    axes[0].set_title('Rating Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Rating', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].grid(alpha=0.3)
    
    rating_counts = ratings_df['rating'].value_counts().sort_index()
    axes[1].bar(rating_counts.index, rating_counts.values, color='#4ECDC4', edgecolor='black')
    axes[1].set_title('Rating Value Counts', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Rating', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_user_movie_activity(ratings_df, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    user_counts = ratings_df.groupby('userId').size()
    axes[0, 0].hist(user_counts, bins=50, edgecolor='black', color='skyblue')
    axes[0, 0].set_title('Ratings per User Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Ratings', fontsize=11)
    axes[0, 0].set_ylabel('Number of Users', fontsize=11)
    axes[0, 0].axvline(user_counts.mean(), color='red', linestyle='--', label=f'Mean: {user_counts.mean():.1f}')
    axes[0, 0].legend()
    
    movie_counts = ratings_df.groupby('movieId').size()
    axes[0, 1].hist(movie_counts, bins=50, edgecolor='black', color='coral')
    axes[0, 1].set_title('Ratings per Movie Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Ratings', fontsize=11)
    axes[0, 1].set_ylabel('Number of Movies', fontsize=11)
    axes[0, 1].axvline(movie_counts.mean(), color='red', linestyle='--', label=f'Mean: {movie_counts.mean():.1f}')
    axes[0, 1].legend()
    
    top_users = user_counts.nlargest(20)
    axes[1, 0].barh(range(len(top_users)), top_users.values, color='lightblue', edgecolor='black')
    axes[1, 0].set_title('Top 20 Most Active Users', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Number of Ratings', fontsize=11)
    axes[1, 0].set_ylabel('User Rank', fontsize=11)
    axes[1, 0].invert_yaxis()
    
    top_movies = movie_counts.nlargest(20)
    axes[1, 1].barh(range(len(top_movies)), top_movies.values, color='lightcoral', edgecolor='black')
    axes[1, 1].set_title('Top 20 Most Rated Movies', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Ratings', fontsize=11)
    axes[1, 1].set_ylabel('Movie Rank', fontsize=11)
    axes[1, 1].invert_yaxis()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_graph_statistics(graph, save_path=None):
    user_nodes = [n for n in graph.nodes() if n.startswith('U')]
    movie_nodes = [n for n in graph.nodes() if n.startswith('M')]
    
    user_degrees = [graph.degree(n) for n in user_nodes]
    movie_degrees = [graph.degree(n) for n in movie_nodes]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].hist(user_degrees, bins=50, edgecolor='black', color='#45B7D1', alpha=0.7)
    axes[0, 0].set_title('User Degree Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Degree (Movies Rated)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].axvline(np.mean(user_degrees), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(user_degrees):.1f}')
    axes[0, 0].legend()
    axes[0, 0].set_yscale('log')
    
    axes[0, 1].hist(movie_degrees, bins=50, edgecolor='black', color='#FFA07A', alpha=0.7)
    axes[0, 1].set_title('Movie Degree Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Degree (User Ratings)', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].axvline(np.mean(movie_degrees), color='red', linestyle='--',
                       label=f'Mean: {np.mean(movie_degrees):.1f}')
    axes[0, 1].legend()
    axes[0, 1].set_yscale('log')
    
    edge_weights = [data['weight'] for _, _, data in graph.edges(data=True)]
    axes[1, 0].hist(edge_weights, bins=20, edgecolor='black', color='#98D8C8')
    axes[1, 0].set_title('Edge Weight Distribution (Ratings)', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Rating Value', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    
    stats_text = f"""Graph Statistics:
    
    Nodes: {graph.number_of_nodes():,}
      - Users: {len(user_nodes):,}
      - Movies: {len(movie_nodes):,}
    
    Edges: {graph.number_of_edges():,}
    
    Avg User Degree: {np.mean(user_degrees):.2f}
    Avg Movie Degree: {np.mean(movie_degrees):.2f}
    
    Density: {nx.density(graph):.6f}
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                    verticalalignment='center')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_genre_distribution(movies_df, save_path=None):
    from src.utils import parse_genres
    
    movies_df['genres_list'] = movies_df['genres'].apply(parse_genres)
    all_genres = []
    for genres in movies_df['genres_list']:
        all_genres.extend(genres)
    
    genre_counts = Counter(all_genres)
    top_genres = dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:15])
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].barh(list(top_genres.keys()), list(top_genres.values()), 
                 color='#C7CEEA', edgecolor='black')
    axes[0].set_title('Top 15 Movie Genres', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Number of Movies', fontsize=12)
    axes[0].invert_yaxis()
    axes[0].grid(alpha=0.3, axis='x')
    
    genre_per_movie = movies_df['genres_list'].apply(len)
    axes[1].hist(genre_per_movie, bins=range(0, max(genre_per_movie)+2), 
                 edgecolor='black', color='#FF6B6B', alpha=0.7)
    axes[1].set_title('Genres per Movie Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Genres', fontsize=12)
    axes[1].set_ylabel('Number of Movies', fontsize=12)
    axes[1].grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_sparsity_analysis(ratings_df, save_path=None):
    n_users = ratings_df['userId'].nunique()
    n_movies = ratings_df['movieId'].nunique()
    n_ratings = len(ratings_df)
    
    sparsity = 1 - (n_ratings / (n_users * n_movies))
    density = 1 - sparsity
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    coverage_data = {
        'Total Possible': n_users * n_movies,
        'Actual Ratings': n_ratings,
        'Missing': n_users * n_movies - n_ratings
    }
    
    colors = ['#4ECDC4', '#FF6B6B', '#FFA07A']
    axes[0].bar(coverage_data.keys(), coverage_data.values(), color=colors, edgecolor='black')
    axes[0].set_title('User-Item Matrix Coverage', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_yscale('log')
    axes[0].grid(alpha=0.3, axis='y')
    
    for i, (k, v) in enumerate(coverage_data.items()):
        axes[0].text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')
    
    metrics = ['Density', 'Sparsity']
    values = [density * 100, sparsity * 100]
    bars = axes[1].bar(metrics, values, color=['#45B7D1', '#C7CEEA'], edgecolor='black', width=0.6)
    axes[1].set_title('Matrix Density vs Sparsity', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Percentage (%)', fontsize=12)
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.3, axis='y')
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_temporal_analysis(ratings_df, save_path=None):
    ratings_df['timestamp'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
    ratings_df['year'] = ratings_df['timestamp'].dt.year
    ratings_df['month'] = ratings_df['timestamp'].dt.to_period('M')
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    yearly_counts = ratings_df['year'].value_counts().sort_index()
    axes[0].plot(yearly_counts.index, yearly_counts.values, marker='o', 
                 linewidth=2, markersize=8, color='#4ECDC4')
    axes[0].fill_between(yearly_counts.index, yearly_counts.values, alpha=0.3, color='#4ECDC4')
    axes[0].set_title('Ratings Over Time (Yearly)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Year', fontsize=12)
    axes[0].set_ylabel('Number of Ratings', fontsize=12)
    axes[0].grid(alpha=0.3)
    
    monthly_avg_rating = ratings_df.groupby('month')['rating'].mean()
    monthly_avg_rating.index = monthly_avg_rating.index.to_timestamp()
    axes[1].plot(monthly_avg_rating.index, monthly_avg_rating.values, 
                 linewidth=2, color='#FF6B6B', alpha=0.8)
    axes[1].axhline(ratings_df['rating'].mean(), color='green', linestyle='--', 
                    label=f'Overall Mean: {ratings_df["rating"].mean():.2f}')
    axes[1].set_title('Average Rating Over Time (Monthly)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Date', fontsize=12)
    axes[1].set_ylabel('Average Rating', fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def create_all_visualizations(data, output_dir='results'):
    import os
    
    print("Generating visualizations...")
    
    plot_rating_distribution(data['ratings'], 
                            save_path=os.path.join(output_dir, 'rating_distribution.png'))
    
    plot_user_movie_activity(data['ratings'], 
                            save_path=os.path.join(output_dir, 'user_movie_activity.png'))
    
    plot_graph_statistics(data['G_full'], 
                         save_path=os.path.join(output_dir, 'graph_statistics.png'))
    
    plot_genre_distribution(data['movies'], 
                          save_path=os.path.join(output_dir, 'genre_distribution.png'))
    
    plot_sparsity_analysis(data['ratings'], 
                          save_path=os.path.join(output_dir, 'sparsity_analysis.png'))
    
    plot_temporal_analysis(data['ratings'], 
                          save_path=os.path.join(output_dir, 'temporal_analysis.png'))
    
    print(f"All visualizations saved to {output_dir}/")
