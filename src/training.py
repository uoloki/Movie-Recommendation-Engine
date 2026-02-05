import os
import time
import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Optional, Tuple
from tqdm import tqdm

from .config import *
from .preprocessing import prepare_all_data, create_temporal_split, create_lightgcn_data
from .models import (PopularityBaseline, ImprovedUserBasedCF, ImprovedItemBasedCF,
                    SemanticContentRecommender, MatrixFactorizationRecommender,
                    HybridRecommender, EnsembleRecommender)
from .evaluation import (compare_all_models, save_results, visualize_comparison,
                         evaluate_lightgcn_model, print_evaluation_results)
from .lightgcn import (LightGCN, BPRDataset, LightGCNRecommender,
                       SGL, SGLRecommender, UltraGCN, UltraGCNRecommender)

def initialize_all_models(data):
    print("Initializing models...")
    
    models = {}
    
    models['Popularity_Baseline'] = PopularityBaseline(data['train_ratings'])
    
    models['Improved_UserCF'] = ImprovedUserBasedCF(
        data['user_projection'],
        k_neighbors=USER_CF_NEIGHBORS,
        min_common=USER_CF_MIN_COMMON
    )
    
    models['Improved_ItemCF'] = ImprovedItemBasedCF(
        data['movie_projection'],
        rating_threshold=RATING_THRESHOLD,
        min_similarity=ITEM_CF_MIN_SIMILARITY
    )
    
    models['SemanticContent'] = SemanticContentRecommender(
        data['semantic_similarity'],
        data['semantic_movie_id_to_idx'],
        data['semantic_idx_to_movie_id']
    )
    
    models['MatrixFactorization'] = MatrixFactorizationRecommender(
        data['user_item_matrix'],
        data['user_to_idx'],
        data['idx_to_movie']
    )
    
    models['Hybrid_ItemCF_Semantic'] = HybridRecommender(
        models['Improved_ItemCF'],
        models['SemanticContent'],
        graph_weight=HYBRID_GRAPH_WEIGHT
    )
    
    models['Ensemble_Best'] = EnsembleRecommender(
        [models['Improved_ItemCF'], models['MatrixFactorization'], models['SemanticContent']],
        weights=ENSEMBLE_WEIGHTS
    )
    
    print(f"Initialized {len(models)} models")
    return models

def train_and_evaluate():
    print("Loading and preprocessing data...")
    data = prepare_all_data()
    
    print("Initializing models...")
    models = initialize_all_models(data)
    
    test_users = data['test_ratings']['userId'].unique()[:TEST_SAMPLE_SIZE]
    
    print(f"Evaluating models on {len(test_users)} test users...")
    comparison_df = compare_all_models(
        models,
        test_users,
        data['test_ratings'],
        data['G_full'],
        data['movie_id_to_idx'],
        data['genre_similarity']
    )
    
    results_path = os.path.join(RESULTS_DIR, 'comparison.csv')
    save_results(comparison_df, results_path)
    
    viz_path = os.path.join(RESULTS_DIR, 'comparison.png')
    visualize_comparison(comparison_df, save_path=viz_path)
    
    print("\nBest Methods:")
    for metric in ['Precision@10', 'Recall@10', 'NDCG@10', 'Coverage']:
        best_method = comparison_df[metric].idxmax()
        best_score = comparison_df[metric].max()
        print(f"  {metric}: {best_method} ({best_score:.4f})")
    
    return comparison_df, models, data

# ============================================================================
# LightGCN Training Functions
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = 'max'):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for metrics where higher is better (e.g., NDCG)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score
            epoch: Current epoch number
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif self._is_improvement(score):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score: float) -> bool:
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta


def train_lightgcn(lightgcn_data: dict,
                   embedding_dim: int = None,
                   n_layers: int = None,
                   learning_rate: float = None,
                   batch_size: int = None,
                   epochs: int = None,
                   weight_decay: float = None,
                   patience: int = None,
                   save_model: bool = True,
                   verbose: bool = True) -> Tuple[LightGCN, Dict]:
    """
    Train a LightGCN model with BPR loss and early stopping.
    
    Args:
        lightgcn_data: Dictionary containing prepared data
        embedding_dim: Embedding dimension
        n_layers: Number of GCN layers
        learning_rate: Learning rate
        batch_size: Batch size
        epochs: Maximum epochs
        weight_decay: L2 regularization weight
        patience: Early stopping patience
        save_model: Whether to save model weights
        verbose: Whether to print training progress
        
    Returns:
        Trained model and training history
    """
    # Use config defaults if not specified
    embedding_dim = embedding_dim or LIGHTGCN_CONFIG['embedding_dim']
    n_layers = n_layers or LIGHTGCN_CONFIG['n_layers']
    learning_rate = learning_rate or LIGHTGCN_TRAINING['learning_rate']
    batch_size = batch_size or LIGHTGCN_TRAINING['batch_size']
    epochs = epochs or LIGHTGCN_TRAINING['epochs']
    weight_decay = weight_decay or LIGHTGCN_TRAINING['weight_decay']
    patience = patience or LIGHTGCN_TRAINING['patience']
    
    n_users = lightgcn_data['n_users']
    n_items = lightgcn_data['n_items']
    train_user_items = lightgcn_data['train_user_items']
    val_user_items = lightgcn_data['val_user_items']
    adj_matrix = lightgcn_data['adj_matrix']
    
    if verbose:
        print(f"\n{'='*60}")
        print(f" Training LightGCN")
        print(f"{'='*60}")
        print(f"  Users: {n_users:,}")
        print(f"  Items: {n_items:,}")
        print(f"  Embedding dim: {embedding_dim}")
        print(f"  Layers: {n_layers}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Batch size: {batch_size}")
        print(f"  Weight decay: {weight_decay}")
        print(f"  Device: {DEVICE}")
        print(f"{'='*60}\n")
    
    # Initialize model
    model = LightGCN(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers
    ).to(DEVICE)
    
    # Set adjacency matrix
    model.set_adj_matrix(adj_matrix)
    
    # Create dataset and dataloader
    dataset = BPRDataset(
        n_users=n_users,
        n_items=n_items,
        train_user_items=train_user_items,
        neg_sample_ratio=BPR_CONFIG['neg_sample_ratio']
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=LIGHTGCN_TRAINING['min_delta'])
    
    # Training history
    history = {
        'train_loss': [],
        'val_ndcg': [],
        'best_epoch': 0,
        'best_val_ndcg': 0.0
    }
    
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_bpr_loss = 0
        total_reg_loss = 0
        n_batches = 0
        
        # Training loop
        if verbose:
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        else:
            pbar = dataloader
        
        for batch in pbar:
            users, pos_items, neg_items = batch
            users = users.to(DEVICE)
            pos_items = pos_items.to(DEVICE)
            neg_items = neg_items.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Compute BPR loss
            bpr_loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)
            loss = bpr_loss + weight_decay * reg_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_bpr_loss += bpr_loss.item()
            total_reg_loss += reg_loss.item()
            n_batches += 1
            
            if verbose and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix({
                    'loss': f'{total_loss/n_batches:.4f}',
                    'bpr': f'{total_bpr_loss/n_batches:.4f}'
                })
        
        avg_loss = total_loss / n_batches
        history['train_loss'].append(avg_loss)
        
        # Validation evaluation
        if val_user_items:
            val_metrics = evaluate_lightgcn_model(
                model, lightgcn_data, val_user_items, 
                k_values=[10], batch_size=256
            )
            val_ndcg = val_metrics['NDCG@10']
        else:
            val_ndcg = 0.0
        
        history['val_ndcg'].append(val_ndcg)
        
        if verbose:
            print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}, Val NDCG@10={val_ndcg:.4f}")
        
        # Check for improvement and early stopping
        if val_ndcg > history['best_val_ndcg']:
            history['best_val_ndcg'] = val_ndcg
            history['best_epoch'] = epoch + 1
            best_model_state = model.state_dict().copy()
        
        if early_stopping(val_ndcg, epoch):
            if verbose:
                print(f"\n  Early stopping at epoch {epoch+1}")
                print(f"  Best epoch: {history['best_epoch']} with NDCG@10={history['best_val_ndcg']:.4f}")
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Save model
    if save_model:
        model_path = os.path.join(MODELS_DIR, 'lightgcn_best.pt')
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {
                'n_users': n_users,
                'n_items': n_items,
                'embedding_dim': embedding_dim,
                'n_layers': n_layers
            },
            'history': history
        }, model_path)
        if verbose:
            print(f"\n  Model saved to {model_path}")
    
    return model, history


def train_sgl(lightgcn_data: dict,
              embedding_dim: int = None,
              n_layers: int = None,
              learning_rate: float = None,
              batch_size: int = None,
              epochs: int = None,
              weight_decay: float = None,
              patience: int = None,
              ssl_temp: float = None,
              ssl_reg: float = None,
              aug_type: str = None,
              aug_ratio: float = None,
              save_model: bool = True,
              verbose: bool = True) -> Tuple[SGL, Dict]:
    """
    Train an SGL (Self-supervised Graph Learning) model.
    
    Extends LightGCN with contrastive self-supervised learning.
    """
    # Use config defaults
    embedding_dim = embedding_dim or LIGHTGCN_CONFIG['embedding_dim']
    n_layers = n_layers or LIGHTGCN_CONFIG['n_layers']
    learning_rate = learning_rate or LIGHTGCN_TRAINING['learning_rate']
    batch_size = batch_size or LIGHTGCN_TRAINING['batch_size']
    epochs = epochs or LIGHTGCN_TRAINING['epochs']
    weight_decay = weight_decay or LIGHTGCN_TRAINING['weight_decay']
    patience = patience or LIGHTGCN_TRAINING['patience']
    ssl_temp = ssl_temp or SGL_CONFIG['ssl_temp']
    ssl_reg = ssl_reg or SGL_CONFIG['ssl_reg']
    aug_type = aug_type or SGL_CONFIG['aug_type']
    aug_ratio = aug_ratio or SGL_CONFIG['aug_ratio']
    
    n_users = lightgcn_data['n_users']
    n_items = lightgcn_data['n_items']
    train_user_items = lightgcn_data['train_user_items']
    val_user_items = lightgcn_data['val_user_items']
    adj_matrix = lightgcn_data['adj_matrix']
    
    if verbose:
        print(f"\n{'='*60}")
        print(f" Training SGL (Self-supervised Graph Learning)")
        print(f"{'='*60}")
        print(f"  SSL Temperature: {ssl_temp}")
        print(f"  SSL Regularization: {ssl_reg}")
        print(f"  Augmentation type: {aug_type}")
        print(f"  Augmentation ratio: {aug_ratio}")
        print(f"{'='*60}\n")
    
    # Initialize model
    model = SGL(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        ssl_temp=ssl_temp,
        ssl_reg=ssl_reg,
        aug_type=aug_type,
        aug_ratio=aug_ratio
    ).to(DEVICE)
    
    model.set_adj_matrix(adj_matrix)
    
    # Create dataset
    dataset = BPRDataset(n_users, n_items, train_user_items)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    early_stopping = EarlyStopping(patience=patience)
    
    history = {'train_loss': [], 'val_ndcg': [], 'best_epoch': 0, 'best_val_ndcg': 0.0}
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        
        # Create new augmented graphs each epoch
        model.set_augmented_adj(adj_matrix)
        
        total_loss = 0
        n_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}") if verbose else dataloader
        
        for batch in pbar:
            users, pos_items, neg_items = batch
            users = users.to(DEVICE)
            pos_items = pos_items.to(DEVICE)
            neg_items = neg_items.to(DEVICE)
            
            optimizer.zero_grad()
            
            # BPR loss
            bpr_loss, reg_loss = model.bpr_loss(users, pos_items, neg_items)
            
            # SSL loss
            unique_items = torch.cat([pos_items, neg_items]).unique()
            ssl_loss = model.ssl_loss(users.unique(), unique_items)
            
            loss = bpr_loss + weight_decay * reg_loss + ssl_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        history['train_loss'].append(avg_loss)
        
        # Validation
        if val_user_items:
            val_metrics = evaluate_lightgcn_model(model, lightgcn_data, val_user_items, k_values=[10])
            val_ndcg = val_metrics['NDCG@10']
        else:
            val_ndcg = 0.0
        
        history['val_ndcg'].append(val_ndcg)
        
        if verbose:
            print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}, Val NDCG@10={val_ndcg:.4f}")
        
        if val_ndcg > history['best_val_ndcg']:
            history['best_val_ndcg'] = val_ndcg
            history['best_epoch'] = epoch + 1
            best_model_state = model.state_dict().copy()
        
        if early_stopping(val_ndcg, epoch):
            if verbose:
                print(f"\n  Early stopping at epoch {epoch+1}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    if save_model:
        model_path = os.path.join(MODELS_DIR, 'sgl_best.pt')
        torch.save({'model_state_dict': model.state_dict(), 'history': history}, model_path)
        if verbose:
            print(f"  Model saved to {model_path}")
    
    return model, history


def train_ultragcn(lightgcn_data: dict,
                   embedding_dim: int = None,
                   learning_rate: float = None,
                   batch_size: int = None,
                   epochs: int = None,
                   patience: int = None,
                   save_model: bool = True,
                   verbose: bool = True) -> Tuple[UltraGCN, Dict]:
    """
    Train an UltraGCN model.
    
    UltraGCN simplifies graph convolution by approximating infinite-layer propagation.
    """
    embedding_dim = embedding_dim or LIGHTGCN_CONFIG['embedding_dim']
    learning_rate = learning_rate or LIGHTGCN_TRAINING['learning_rate']
    batch_size = batch_size or LIGHTGCN_TRAINING['batch_size']
    epochs = epochs or LIGHTGCN_TRAINING['epochs']
    patience = patience or LIGHTGCN_TRAINING['patience']
    
    n_users = lightgcn_data['n_users']
    n_items = lightgcn_data['n_items']
    train_user_items = lightgcn_data['train_user_items']
    val_user_items = lightgcn_data['val_user_items']
    
    if verbose:
        print(f"\n{'='*60}")
        print(f" Training UltraGCN")
        print(f"{'='*60}\n")
    
    model = UltraGCN(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=embedding_dim
    ).to(DEVICE)
    
    model.init_constraint_matrices(train_user_items)
    
    dataset = BPRDataset(n_users, n_items, train_user_items)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    early_stopping = EarlyStopping(patience=patience)
    
    history = {'train_loss': [], 'val_ndcg': [], 'best_epoch': 0, 'best_val_ndcg': 0.0}
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}") if verbose else dataloader
        
        for batch in pbar:
            users, pos_items, neg_items = batch
            users = users.to(DEVICE)
            pos_items = pos_items.to(DEVICE)
            neg_items = neg_items.to(DEVICE)
            
            optimizer.zero_grad()
            
            loss, _ = model.compute_loss(users, pos_items, neg_items)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        history['train_loss'].append(avg_loss)
        
        # For UltraGCN evaluation, we need to create a temporary wrapper
        # that has a forward() method compatible with evaluate_lightgcn_model
        if val_user_items:
            val_metrics = evaluate_lightgcn_model(model, lightgcn_data, val_user_items, k_values=[10])
            val_ndcg = val_metrics['NDCG@10']
        else:
            val_ndcg = 0.0
        
        history['val_ndcg'].append(val_ndcg)
        
        if verbose:
            print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}, Val NDCG@10={val_ndcg:.4f}")
        
        if val_ndcg > history['best_val_ndcg']:
            history['best_val_ndcg'] = val_ndcg
            history['best_epoch'] = epoch + 1
            best_model_state = model.state_dict().copy()
        
        if early_stopping(val_ndcg, epoch):
            if verbose:
                print(f"\n  Early stopping at epoch {epoch+1}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    if save_model:
        model_path = os.path.join(MODELS_DIR, 'ultragcn_best.pt')
        torch.save({'model_state_dict': model.state_dict(), 'history': history}, model_path)
        if verbose:
            print(f"  Model saved to {model_path}")
    
    return model, history


def save_training_log(history: Dict, model_name: str, filepath: str):
    """Save training history and logs to file."""
    log_data = {
        'model_name': model_name,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'history': history,
        'config': {
            'embedding_dim': LIGHTGCN_CONFIG['embedding_dim'],
            'n_layers': LIGHTGCN_CONFIG['n_layers'],
            'learning_rate': LIGHTGCN_TRAINING['learning_rate'],
            'batch_size': LIGHTGCN_TRAINING['batch_size'],
            'weight_decay': LIGHTGCN_TRAINING['weight_decay']
        }
    }
    
    with open(filepath, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    print(f"Training log saved to {filepath}")


if __name__ == "__main__":
    comparison_df, models, data = train_and_evaluate()
