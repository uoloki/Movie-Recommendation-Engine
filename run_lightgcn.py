"""
LightGCN Movie Recommendation Engine
=====================================

This script trains and evaluates LightGCN and its variants (SGL, UltraGCN) for 
movie recommendations, comparing them against traditional baselines.

Reference:
    He et al., "LightGCN: Simplifying and Powering Graph Convolution Network 
    for Recommendation," SIGIR 2020.

Usage:
    python run_lightgcn.py [--model MODEL] [--epochs EPOCHS] [--no-train]
    
    --model: lightgcn (default), sgl, ultragcn, all
    --epochs: Number of training epochs (default: from config)
    --no-train: Skip training and load saved models
"""

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import *
from src.preprocessing import (
    load_data, clean_data, create_temporal_split, create_lightgcn_data,
    build_bipartite_graph, compute_projections, create_user_item_matrix,
    extract_content_features, compute_semantic_embeddings
)
from src.models import (
    PopularityBaseline, ImprovedItemBasedCF, MatrixFactorizationRecommender,
    ImprovedUserBasedCF, SemanticContentRecommender, HybridRecommender, EnsembleRecommender
)
from src.lightgcn import (
    LightGCN, LightGCNRecommender, SGL, SGLRecommender, 
    UltraGCN, UltraGCNRecommender
)
from src.training import (
    train_lightgcn, train_sgl, train_ultragcn, save_training_log
)
from src.evaluation import (
    evaluate_lightgcn_model, evaluate_lightgcn_with_diversity, 
    print_evaluation_results, compare_all_models, save_results, visualize_comparison
)


def print_header():
    """Print script header."""
    print("\n" + "="*70)
    print(" LightGCN Movie Recommendation Engine")
    print(" State-of-the-Art Graph Collaborative Filtering")
    print("="*70)
    print(f" Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Device: {DEVICE}")
    print(f" PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f" GPU: {torch.cuda.get_device_name(0)}")
    print("="*70 + "\n")


def load_and_prepare_data():
    """Load data and create temporal splits."""
    print("Loading and preprocessing data...")
    
    # Load raw data
    ratings, movies, keywords_df = load_data()
    print(f"  Raw ratings: {len(ratings):,}")
    
    # Clean data
    ratings, movies = clean_data(ratings, movies)
    
    # Create temporal split (80/10/10)
    train_ratings, val_ratings, test_ratings = create_temporal_split(
        ratings, 
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO, 
        test_ratio=TEST_RATIO
    )
    
    # Prepare data for LightGCN
    print("\nPreparing LightGCN data structures...")
    lightgcn_data = create_lightgcn_data(train_ratings, val_ratings, test_ratings)
    
    # Build bipartite graph for baseline models
    print("\nBuilding bipartite graph for baseline models...")
    G_full = build_bipartite_graph(train_ratings)
    user_projection, movie_projection = compute_projections(G_full)
    
    # Create user-item matrix for MF
    user_item_matrix, user_to_idx, idx_to_user, idx_to_movie = create_user_item_matrix(train_ratings)
    
    # Extract content features
    print("Extracting content features...")
    valid_content, movie_id_to_idx, idx_to_movie_id, keyword_similarity, genre_similarity = \
        extract_content_features(movies, keywords_df, train_ratings)
    
    # Compute semantic embeddings
    print("Computing semantic embeddings...")
    semantic_similarity, semantic_movie_id_to_idx, semantic_idx_to_movie_id = \
        compute_semantic_embeddings(valid_content, movie_id_to_idx, idx_to_movie_id)
    
    # Combine all data
    data = {
        'ratings': ratings,
        'movies': movies,
        'train_ratings': train_ratings,
        'val_ratings': val_ratings,
        'test_ratings': test_ratings,
        'lightgcn_data': lightgcn_data,
        'G_full': G_full,
        'user_projection': user_projection,
        'movie_projection': movie_projection,
        'user_item_matrix': user_item_matrix,
        'user_to_idx': user_to_idx,
        'idx_to_user': idx_to_user,
        'idx_to_movie': idx_to_movie,
        'movie_id_to_idx': movie_id_to_idx,
        'idx_to_movie_id': idx_to_movie_id,
        'genre_similarity': genre_similarity,
        'semantic_similarity': semantic_similarity,
        'semantic_movie_id_to_idx': semantic_movie_id_to_idx,
        'semantic_idx_to_movie_id': semantic_idx_to_movie_id
    }
    
    return data


def initialize_baseline_models(data):
    """Initialize traditional baseline models."""
    print("\nInitializing baseline models...")
    
    models = {}
    
    # Popularity baseline
    models['Popularity'] = PopularityBaseline(data['train_ratings'])
    
    # Item-based CF
    models['ItemCF'] = ImprovedItemBasedCF(
        data['movie_projection'],
        rating_threshold=RATING_THRESHOLD,
        min_similarity=ITEM_CF_MIN_SIMILARITY
    )
    
    # Matrix Factorization (SVD-based)
    models['MatrixFactorization'] = MatrixFactorizationRecommender(
        data['user_item_matrix'],
        data['user_to_idx'],
        data['idx_to_movie']
    )
    
    # Semantic content recommender
    models['SemanticContent'] = SemanticContentRecommender(
        data['semantic_similarity'],
        data['semantic_movie_id_to_idx'],
        data['semantic_idx_to_movie_id']
    )
    
    # Hybrid recommender
    models['Hybrid'] = HybridRecommender(
        models['ItemCF'],
        models['SemanticContent'],
        graph_weight=HYBRID_GRAPH_WEIGHT
    )
    
    print(f"  Initialized {len(models)} baseline models")
    
    return models


def train_graph_models(data, model_type='all', epochs=None, skip_training=False):
    """Train LightGCN and variants."""
    lightgcn_data = data['lightgcn_data']
    models = {}
    histories = {}
    
    if skip_training:
        print("\nSkipping training, loading saved models...")
        return load_saved_models(lightgcn_data, data['train_ratings'])
    
    # Train LightGCN
    if model_type in ['lightgcn', 'all']:
        print("\n" + "-"*50)
        print(" Training LightGCN")
        print("-"*50)
        
        model, history = train_lightgcn(
            lightgcn_data,
            epochs=epochs,
            verbose=True
        )
        
        models['LightGCN'] = LightGCNRecommender(model, lightgcn_data, data['train_ratings'])
        histories['LightGCN'] = history
        
        # Save training log
        log_path = os.path.join(RESULTS_DIR, 'lightgcn_training_log.json')
        save_training_log(history, 'LightGCN', log_path)
    
    # Train SGL
    if model_type in ['sgl', 'all']:
        print("\n" + "-"*50)
        print(" Training SGL (Self-supervised Graph Learning)")
        print("-"*50)
        
        try:
            model, history = train_sgl(
                lightgcn_data,
                epochs=epochs,
                verbose=True
            )
            
            models['SGL'] = SGLRecommender(model, lightgcn_data, data['train_ratings'])
            histories['SGL'] = history
            
            log_path = os.path.join(RESULTS_DIR, 'sgl_training_log.json')
            save_training_log(history, 'SGL', log_path)
        except Exception as e:
            print(f"  Warning: SGL training failed: {e}")
    
    # Train UltraGCN
    if model_type in ['ultragcn', 'all']:
        print("\n" + "-"*50)
        print(" Training UltraGCN")
        print("-"*50)
        
        try:
            model, history = train_ultragcn(
                lightgcn_data,
                epochs=epochs,
                verbose=True
            )
            
            models['UltraGCN'] = UltraGCNRecommender(model, lightgcn_data, data['train_ratings'])
            histories['UltraGCN'] = history
            
            log_path = os.path.join(RESULTS_DIR, 'ultragcn_training_log.json')
            save_training_log(history, 'UltraGCN', log_path)
        except Exception as e:
            print(f"  Warning: UltraGCN training failed: {e}")
    
    return models, histories


def load_saved_models(lightgcn_data, train_ratings):
    """Load previously saved models."""
    models = {}
    histories = {}
    
    # Try to load LightGCN
    lightgcn_path = os.path.join(MODELS_DIR, 'lightgcn_best.pt')
    if os.path.exists(lightgcn_path):
        checkpoint = torch.load(lightgcn_path, map_location=DEVICE)
        config = checkpoint['config']
        
        model = LightGCN(
            n_users=config['n_users'],
            n_items=config['n_items'],
            embedding_dim=config['embedding_dim'],
            n_layers=config['n_layers']
        ).to(DEVICE)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.set_adj_matrix(lightgcn_data['adj_matrix'])
        
        models['LightGCN'] = LightGCNRecommender(model, lightgcn_data, train_ratings)
        histories['LightGCN'] = checkpoint.get('history', {})
        print(f"  Loaded LightGCN from {lightgcn_path}")
    
    return models, histories


def evaluate_all_models(baseline_models, graph_models, data):
    """Evaluate all models on test set with full ranking."""
    print("\n" + "="*70)
    print(" Evaluating All Models on Test Set")
    print("="*70)
    
    lightgcn_data = data['lightgcn_data']
    test_user_items = lightgcn_data['test_user_items']
    
    results = {}
    
    # Evaluate graph-based models using full ranking
    print("\nEvaluating graph-based models (full ranking)...")
    for name, recommender in graph_models.items():
        print(f"  Evaluating {name}...")
        
        # Get the underlying model
        model = recommender.model
        
        metrics = evaluate_lightgcn_with_diversity(
            model,
            lightgcn_data,
            test_user_items,
            data['genre_similarity'],
            data['movie_id_to_idx'],
            k_values=K_VALUES
        )
        
        results[name] = metrics
        print_evaluation_results(metrics, name)
    
    # Evaluate baseline models
    print("\nEvaluating baseline models...")
    
    # Get test users (original user IDs)
    idx_to_user = lightgcn_data['idx_to_user']
    test_users = [idx_to_user[idx] for idx in test_user_items.keys()]
    test_users = test_users[:TEST_SAMPLE_SIZE]  # Limit for computational efficiency
    
    for name, recommender in baseline_models.items():
        print(f"  Evaluating {name}...")
        
        try:
            from src.evaluation import evaluate_recommender
            metrics = evaluate_recommender(
                recommender,
                test_users,
                data['test_ratings'],
                data['G_full'],
                data['movie_id_to_idx'],
                data['genre_similarity'],
                k_values=K_VALUES
            )
            results[name] = metrics
        except Exception as e:
            print(f"    Warning: Evaluation failed: {e}")
            results[name] = {f'Precision@{k}': 0.0 for k in K_VALUES}
            results[name].update({f'Recall@{k}': 0.0 for k in K_VALUES})
            results[name].update({f'NDCG@{k}': 0.0 for k in K_VALUES})
            results[name]['Coverage'] = 0.0
            results[name]['Diversity'] = 0.0
    
    return results


def create_comparison_charts(results, save_path=None):
    """Create bar charts comparing all models."""
    print("\nGenerating comparison charts...")
    
    # Convert results to DataFrame
    df = pd.DataFrame(results).T
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    metrics = ['Precision@5', 'Precision@10', 'Recall@10', 'NDCG@10', 'Coverage', 'Diversity']
    colors = {
        'LightGCN': '#FF6B6B',
        'SGL': '#4ECDC4',
        'UltraGCN': '#45B7D1',
        'Popularity': '#95A5A6',
        'ItemCF': '#F39C12',
        'MatrixFactorization': '#9B59B6',
        'SemanticContent': '#3498DB',
        'Hybrid': '#2ECC71'
    }
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        if metric in df.columns:
            sorted_df = df[metric].sort_values(ascending=True)
            bar_colors = [colors.get(model, '#95A5A6') for model in sorted_df.index]
            
            bars = ax.barh(range(len(sorted_df)), sorted_df.values, color=bar_colors, 
                          edgecolor='black', linewidth=1.5)
            
            ax.set_yticks(range(len(sorted_df)))
            ax.set_yticklabels(sorted_df.index, fontsize=10)
            ax.set_xlabel(metric, fontsize=11)
            ax.set_title(f'{metric}', fontsize=13, fontweight='bold')
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            
            # Add value labels on bars
            for bar, val in zip(bars, sorted_df.values):
                ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, 
                       f'{val:.4f}', va='center', fontsize=9)
    
    plt.suptitle('Model Performance Comparison\nLightGCN vs Traditional Baselines', 
                fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Chart saved to {save_path}")
    
    plt.show()
    
    return fig


def create_training_curves(histories, save_path=None):
    """Plot training curves for graph models."""
    if not histories:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    ax1 = axes[0]
    for name, history in histories.items():
        if 'train_loss' in history:
            ax1.plot(history['train_loss'], label=name, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss Curves', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Validation NDCG curves
    ax2 = axes[1]
    for name, history in histories.items():
        if 'val_ndcg' in history:
            ax2.plot(history['val_ndcg'], label=name, linewidth=2)
            if 'best_epoch' in history:
                best_idx = history['best_epoch'] - 1
                if best_idx < len(history['val_ndcg']):
                    ax2.scatter([best_idx], [history['val_ndcg'][best_idx]], 
                               s=100, marker='*', zorder=5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation NDCG@10', fontsize=12)
    ax2.set_title('Validation NDCG@10 Curves', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Training curves saved to {save_path}")
    
    plt.show()
    
    return fig


def print_analysis(results):
    """Print analysis of results with strengths and weaknesses."""
    print("\n" + "="*70)
    print(" Analysis: LightGCN Strengths and Weaknesses")
    print("="*70)
    
    df = pd.DataFrame(results).T
    
    # Find best model for each metric
    print("\nBest Models by Metric:")
    for metric in ['Precision@10', 'Recall@10', 'NDCG@10', 'Coverage', 'Diversity']:
        if metric in df.columns:
            best_model = df[metric].idxmax()
            best_score = df[metric].max()
            print(f"  {metric:15s}: {best_model} ({best_score:.4f})")
    
    # LightGCN specific analysis
    if 'LightGCN' in df.index:
        print("\n" + "-"*50)
        print(" LightGCN Analysis")
        print("-"*50)
        
        lightgcn_rank = {}
        for metric in df.columns:
            rank = df[metric].rank(ascending=False)[['LightGCN']].values[0]
            lightgcn_rank[metric] = int(rank)
        
        print("\nLightGCN Rankings (among all models):")
        for metric, rank in lightgcn_rank.items():
            print(f"  {metric:15s}: #{rank}/{len(df)}")
        
        print("\n Strengths:")
        print("  - Graph-based learning captures high-order user-item relationships")
        print("  - Simplified architecture (no feature transformation, no nonlinearity)")
        print("  - Efficient message passing with layer combination")
        print("  - Works well with sparse interaction data")
        
        print("\n Weaknesses:")
        print("  - May underperform on cold-start users/items")
        print("  - Requires sufficient interaction density in the graph")
        print("  - Training time scales with graph size")
        print("  - Does not leverage item content features directly")
        
        # Compare with baselines
        print("\n Comparison with Baselines:")
        for baseline in ['ItemCF', 'MatrixFactorization', 'Popularity']:
            if baseline in df.index:
                ndcg_diff = df.loc['LightGCN', 'NDCG@10'] - df.loc[baseline, 'NDCG@10']
                sign = '+' if ndcg_diff >= 0 else ''
                print(f"  vs {baseline:20s}: {sign}{ndcg_diff:.4f} NDCG@10")


def print_results_table(results):
    """Print a formatted results table."""
    print("\n" + "="*100)
    print(" Final Results Table")
    print("="*100)
    
    df = pd.DataFrame(results).T
    
    # Reorder columns
    col_order = ['Precision@5', 'Precision@10', 'Recall@5', 'Recall@10', 
                 'NDCG@5', 'NDCG@10', 'Precision@20', 'Recall@20', 'NDCG@20',
                 'Coverage', 'Diversity']
    cols = [c for c in col_order if c in df.columns]
    df = df[cols]
    
    # Format and print
    print(df.round(4).to_string())
    
    return df


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Train and evaluate LightGCN for movie recommendations')
    parser.add_argument('--model', type=str, default='all', 
                       choices=['lightgcn', 'sgl', 'ultragcn', 'all'],
                       help='Model to train (default: all)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--no-train', action='store_true',
                       help='Skip training and load saved models')
    args = parser.parse_args()
    
    # Print header
    print_header()
    
    start_time = time.time()
    
    # Step 1: Load and prepare data
    print("="*70)
    print(" Step 1: Data Loading and Preparation")
    print("="*70)
    data = load_and_prepare_data()
    
    # Step 2: Initialize baseline models
    print("\n" + "="*70)
    print(" Step 2: Initializing Baseline Models")
    print("="*70)
    baseline_models = initialize_baseline_models(data)
    
    # Step 3: Train graph-based models
    print("\n" + "="*70)
    print(" Step 3: Training Graph-based Models")
    print("="*70)
    graph_models, histories = train_graph_models(
        data, 
        model_type=args.model,
        epochs=args.epochs,
        skip_training=args.no_train
    )
    
    # Step 4: Evaluate all models
    print("\n" + "="*70)
    print(" Step 4: Evaluation")
    print("="*70)
    results = evaluate_all_models(baseline_models, graph_models, data)
    
    # Step 5: Results and visualization
    print("\n" + "="*70)
    print(" Step 5: Results and Visualization")
    print("="*70)
    
    # Print results table
    results_df = print_results_table(results)
    
    # Save results
    results_path = os.path.join(RESULTS_DIR, 'lightgcn_comparison.csv')
    results_df.to_csv(results_path)
    print(f"\nResults saved to {results_path}")
    
    # Create comparison charts
    chart_path = os.path.join(RESULTS_DIR, 'lightgcn_comparison.png')
    create_comparison_charts(results, save_path=chart_path)
    
    # Create training curves
    if histories:
        curves_path = os.path.join(RESULTS_DIR, 'training_curves.png')
        create_training_curves(histories, save_path=curves_path)
    
    # Print analysis
    print_analysis(results)
    
    # Summary
    elapsed_time = time.time() - start_time
    print("\n" + "="*70)
    print(" Summary")
    print("="*70)
    print(f" Total execution time: {elapsed_time/60:.2f} minutes")
    print(f" Models trained: {len(graph_models)}")
    print(f" Baseline models: {len(baseline_models)}")
    print(f" Results saved to: {RESULTS_DIR}")
    print("="*70 + "\n")
    
    return results, baseline_models, graph_models, data


if __name__ == "__main__":
    results, baseline_models, graph_models, data = main()
