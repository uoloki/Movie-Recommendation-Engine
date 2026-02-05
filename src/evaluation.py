import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from .config import K_VALUES, DEVICE, EVAL_CONFIG

def precision_at_k(recommended, relevant, k):
    recommended_k = set([movie_id for movie_id, _ in recommended[:k]])
    relevant_set = set(relevant)
    if not recommended_k:
        return 0.0
    return len(recommended_k & relevant_set) / k

def recall_at_k(recommended, relevant, k):
    recommended_k = set([movie_id for movie_id, _ in recommended[:k]])
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(recommended_k & relevant_set) / len(relevant_set)

def ndcg_at_k(recommended, relevant_ratings, k):
    recommended_k = recommended[:k]
    dcg = 0.0
    for i, (movie_id, _) in enumerate(recommended_k):
        if movie_id in relevant_ratings:
            rel = relevant_ratings[movie_id]
            dcg += (2**rel - 1) / np.log2(i + 2)
    
    ideal_ratings = sorted(relevant_ratings.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(ideal_ratings))
    
    if idcg == 0:
        return 0.0
    return dcg / idcg

def coverage(all_recommendations, all_movie_ids):
    recommended_movies = set()
    for recs in all_recommendations:
        recommended_movies.update([movie_id for movie_id, _ in recs])
    return len(recommended_movies) / len(all_movie_ids)

def diversity_score(recommendations, movie_id_to_idx, similarity_matrix):
    movie_ids = [movie_id for movie_id, _ in recommendations]
    if len(movie_ids) < 2:
        return 0.0
    
    total_distance = 0
    count = 0
    for i in range(len(movie_ids)):
        for j in range(i + 1, len(movie_ids)):
            if movie_ids[i] in movie_id_to_idx and movie_ids[j] in movie_id_to_idx:
                idx_i = movie_id_to_idx[movie_ids[i]]
                idx_j = movie_id_to_idx[movie_ids[j]]
                similarity = similarity_matrix[idx_i, idx_j]
                distance = 1 - similarity
                total_distance += distance
                count += 1
    
    if count == 0:
        return 0.0
    return total_distance / count

def evaluate_recommender(recommender, test_users, test_ratings_df, graph, movie_id_to_idx, 
                        similarity_matrix, k_values=K_VALUES):
    results = {k: {'precision': [], 'recall': [], 'ndcg': []} for k in k_values}
    results['coverage'] = []
    results['diversity'] = []
    all_recommendations = []
    
    for user_id in test_users:
        try:
            recommendations = recommender.recommend(user_id, graph, n_recommendations=max(k_values))
            all_recommendations.append(recommendations)
            
            user_test_ratings = test_ratings_df[test_ratings_df['userId'] == user_id]
            relevant_movies = user_test_ratings[user_test_ratings['rating'] >= 4.0]['movieId'].tolist()
            relevant_ratings = dict(zip(user_test_ratings['movieId'], user_test_ratings['rating']))
            
            for k in k_values:
                results[k]['precision'].append(precision_at_k(recommendations, relevant_movies, k))
                results[k]['recall'].append(recall_at_k(recommendations, relevant_movies, k))
                results[k]['ndcg'].append(ndcg_at_k(recommendations, relevant_ratings, k))
            
            if len(recommendations) >= 10:
                div = diversity_score(recommendations[:10], movie_id_to_idx, similarity_matrix)
                results['diversity'].append(div)
        except:
            continue
    
    all_movie_ids = set(test_ratings_df['movieId'].unique())
    cov = coverage(all_recommendations, all_movie_ids)
    
    summary = {}
    for k in k_values:
        summary[f'Precision@{k}'] = np.mean(results[k]['precision']) if results[k]['precision'] else 0
        summary[f'Recall@{k}'] = np.mean(results[k]['recall']) if results[k]['recall'] else 0
        summary[f'NDCG@{k}'] = np.mean(results[k]['ndcg']) if results[k]['ndcg'] else 0
    summary['Coverage'] = cov
    summary['Diversity'] = np.mean(results['diversity']) if results['diversity'] else 0
    
    return summary

def compare_all_models(recommenders, test_users, test_ratings, graph, movie_id_to_idx, similarity_matrix):
    comparison_results = {}
    
    for name, recommender in recommenders.items():
        print(f"Evaluating {name}...")
        try:
            results = evaluate_recommender(recommender, test_users, test_ratings, graph, 
                                         movie_id_to_idx, similarity_matrix)
            comparison_results[name] = results
        except Exception as e:
            print(f"  Error: {str(e)[:50]}")
            comparison_results[name] = {
                'Precision@5': 0, 'Recall@5': 0, 'NDCG@5': 0,
                'Precision@10': 0, 'Recall@10': 0, 'NDCG@10': 0,
                'Precision@20': 0, 'Recall@20': 0, 'NDCG@20': 0,
                'Coverage': 0, 'Diversity': 0
            }
    
    return pd.DataFrame(comparison_results).T.round(4)

def visualize_comparison(comparison_df, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    metrics = ['Precision@5', 'Precision@10', 'Recall@10', 'NDCG@10', 'Coverage', 'Diversity']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#C7CEEA']
    
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        ax = axes[idx // 3, idx % 3]
        comparison_df[metric].sort_values().plot(kind='barh', ax=ax, color=color, edgecolor='black', linewidth=1.5)
        ax.set_title(f'{metric}', fontsize=13, fontweight='bold')
        ax.set_xlabel(metric, fontsize=11)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def save_results(comparison_df, filepath):
    comparison_df.to_csv(filepath)
    print(f"Results saved to {filepath}")


# ============================================================================
# Full Ranking Evaluation for Neural Models (LightGCN, SGL, UltraGCN)
# ============================================================================

def compute_metrics_at_k(scores: np.ndarray, ground_truth: set, 
                         train_items: set, k: int) -> Dict[str, float]:
    """
    Compute ranking metrics for a single user.
    
    Args:
        scores: Predicted scores for all items
        ground_truth: Set of relevant item indices
        train_items: Set of item indices in training (to exclude)
        k: Number of top items to consider
        
    Returns:
        Dictionary with precision, recall, ndcg
    """
    # Mask training items
    scores_copy = scores.copy()
    for item in train_items:
        scores_copy[item] = float('-inf')
    
    # Get top-k items
    top_k_items = np.argsort(scores_copy)[-k:][::-1]
    
    # Precision@k
    hits = len(set(top_k_items) & ground_truth)
    precision = hits / k if k > 0 else 0.0
    
    # Recall@k
    recall = hits / len(ground_truth) if len(ground_truth) > 0 else 0.0
    
    # NDCG@k
    dcg = 0.0
    for i, item in enumerate(top_k_items):
        if item in ground_truth:
            dcg += 1.0 / np.log2(i + 2)
    
    # Ideal DCG
    n_relevant = min(k, len(ground_truth))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'ndcg': ndcg
    }


def evaluate_lightgcn_model(model, lightgcn_data: dict, 
                            test_user_items: Dict[int, set],
                            k_values: List[int] = None,
                            batch_size: int = None) -> Dict[str, float]:
    """
    Evaluate a LightGCN-style model using full ranking.
    
    Args:
        model: LightGCN, SGL, or UltraGCN model
        lightgcn_data: Dictionary containing data and mappings
        test_user_items: Dict mapping user_idx to set of test item indices
        k_values: List of k values for metrics
        batch_size: Batch size for evaluation
        
    Returns:
        Dictionary with average metrics
    """
    if k_values is None:
        k_values = EVAL_CONFIG['eval_k_values']
    if batch_size is None:
        batch_size = EVAL_CONFIG['eval_batch_size']
    
    model.eval()
    train_user_items = lightgcn_data['train_user_items']
    n_items = lightgcn_data['n_items']
    
    # Get user embeddings
    with torch.no_grad():
        user_embeddings, item_embeddings = model.forward()
        user_embeddings = user_embeddings.to(DEVICE)
        item_embeddings = item_embeddings.to(DEVICE)
    
    # Initialize metric accumulators
    metrics = {k: {'precision': [], 'recall': [], 'ndcg': []} for k in k_values}
    all_recommended_items = set()
    diversity_scores = []
    
    # Get test users
    test_users = list(test_user_items.keys())
    
    # Evaluate in batches
    for batch_start in tqdm(range(0, len(test_users), batch_size), desc="Evaluating"):
        batch_users = test_users[batch_start:batch_start + batch_size]
        batch_users_tensor = torch.tensor(batch_users, dtype=torch.long, device=DEVICE)
        
        with torch.no_grad():
            # Get scores for all items
            batch_user_embeds = user_embeddings[batch_users_tensor]
            batch_scores = torch.matmul(batch_user_embeds, item_embeddings.t())
            batch_scores = batch_scores.cpu().numpy()
        
        for i, user_idx in enumerate(batch_users):
            scores = batch_scores[i]
            ground_truth = test_user_items[user_idx]
            train_items = train_user_items.get(user_idx, set())
            
            for k in k_values:
                user_metrics = compute_metrics_at_k(scores, ground_truth, train_items, k)
                metrics[k]['precision'].append(user_metrics['precision'])
                metrics[k]['recall'].append(user_metrics['recall'])
                metrics[k]['ndcg'].append(user_metrics['ndcg'])
            
            # Track recommended items for coverage
            scores_masked = scores.copy()
            for item in train_items:
                scores_masked[item] = float('-inf')
            top_items = np.argsort(scores_masked)[-max(k_values):]
            all_recommended_items.update(top_items)
    
    # Aggregate metrics
    summary = {}
    for k in k_values:
        summary[f'Precision@{k}'] = np.mean(metrics[k]['precision'])
        summary[f'Recall@{k}'] = np.mean(metrics[k]['recall'])
        summary[f'NDCG@{k}'] = np.mean(metrics[k]['ndcg'])
    
    # Coverage
    summary['Coverage'] = len(all_recommended_items) / n_items
    
    # Note: Diversity requires similarity matrix, set to 0 if not available
    summary['Diversity'] = 0.0
    
    return summary


def evaluate_lightgcn_with_diversity(model, lightgcn_data: dict,
                                      test_user_items: Dict[int, set],
                                      similarity_matrix: np.ndarray,
                                      movie_id_to_idx: dict,
                                      k_values: List[int] = None,
                                      batch_size: int = None) -> Dict[str, float]:
    """
    Evaluate a LightGCN-style model including diversity metric.
    
    Args:
        model: LightGCN, SGL, or UltraGCN model
        lightgcn_data: Dictionary containing data and mappings
        test_user_items: Dict mapping user_idx to set of test item indices
        similarity_matrix: Item-item similarity matrix
        movie_id_to_idx: Mapping from movie_id to similarity matrix index
        k_values: List of k values for metrics
        batch_size: Batch size for evaluation
        
    Returns:
        Dictionary with average metrics including diversity
    """
    if k_values is None:
        k_values = EVAL_CONFIG['eval_k_values']
    if batch_size is None:
        batch_size = EVAL_CONFIG['eval_batch_size']
    
    model.eval()
    train_user_items = lightgcn_data['train_user_items']
    idx_to_item = lightgcn_data['idx_to_item']
    n_items = lightgcn_data['n_items']
    
    with torch.no_grad():
        user_embeddings, item_embeddings = model.forward()
        user_embeddings = user_embeddings.to(DEVICE)
        item_embeddings = item_embeddings.to(DEVICE)
    
    metrics = {k: {'precision': [], 'recall': [], 'ndcg': []} for k in k_values}
    all_recommended_items = set()
    diversity_scores = []
    
    test_users = list(test_user_items.keys())
    
    for batch_start in tqdm(range(0, len(test_users), batch_size), desc="Evaluating"):
        batch_users = test_users[batch_start:batch_start + batch_size]
        batch_users_tensor = torch.tensor(batch_users, dtype=torch.long, device=DEVICE)
        
        with torch.no_grad():
            batch_user_embeds = user_embeddings[batch_users_tensor]
            batch_scores = torch.matmul(batch_user_embeds, item_embeddings.t())
            batch_scores = batch_scores.cpu().numpy()
        
        for i, user_idx in enumerate(batch_users):
            scores = batch_scores[i]
            ground_truth = test_user_items[user_idx]
            train_items = train_user_items.get(user_idx, set())
            
            for k in k_values:
                user_metrics = compute_metrics_at_k(scores, ground_truth, train_items, k)
                metrics[k]['precision'].append(user_metrics['precision'])
                metrics[k]['recall'].append(user_metrics['recall'])
                metrics[k]['ndcg'].append(user_metrics['ndcg'])
            
            # Get top-10 items for diversity and coverage
            scores_masked = scores.copy()
            for item in train_items:
                scores_masked[item] = float('-inf')
            top_items = np.argsort(scores_masked)[-10:][::-1]
            all_recommended_items.update(top_items)
            
            # Compute diversity for this user
            movie_ids = [idx_to_item[item_idx] for item_idx in top_items]
            if len(movie_ids) >= 2:
                total_dist = 0
                count = 0
                for j in range(len(movie_ids)):
                    for l in range(j + 1, len(movie_ids)):
                        if movie_ids[j] in movie_id_to_idx and movie_ids[l] in movie_id_to_idx:
                            sim_idx_j = movie_id_to_idx[movie_ids[j]]
                            sim_idx_l = movie_id_to_idx[movie_ids[l]]
                            if sim_idx_j < similarity_matrix.shape[0] and sim_idx_l < similarity_matrix.shape[0]:
                                similarity = similarity_matrix[sim_idx_j, sim_idx_l]
                                total_dist += (1 - similarity)
                                count += 1
                if count > 0:
                    diversity_scores.append(total_dist / count)
    
    summary = {}
    for k in k_values:
        summary[f'Precision@{k}'] = np.mean(metrics[k]['precision'])
        summary[f'Recall@{k}'] = np.mean(metrics[k]['recall'])
        summary[f'NDCG@{k}'] = np.mean(metrics[k]['ndcg'])
    
    summary['Coverage'] = len(all_recommended_items) / n_items
    summary['Diversity'] = np.mean(diversity_scores) if diversity_scores else 0.0
    
    return summary


def print_evaluation_results(results: Dict[str, float], model_name: str = "Model"):
    """Pretty print evaluation results."""
    print(f"\n{'='*50}")
    print(f" {model_name} Evaluation Results")
    print(f"{'='*50}")
    
    # Ranking metrics
    print("\nRanking Metrics:")
    for key, value in results.items():
        if key.startswith('Precision') or key.startswith('Recall') or key.startswith('NDCG'):
            print(f"  {key:15s}: {value:.4f}")
    
    # Beyond-accuracy metrics
    print("\nBeyond-Accuracy Metrics:")
    print(f"  {'Coverage':15s}: {results.get('Coverage', 0):.4f}")
    print(f"  {'Diversity':15s}: {results.get('Diversity', 0):.4f}")
    print(f"{'='*50}\n")
