"""
LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation

Reference:
    He et al., "LightGCN: Simplifying and Powering Graph Convolution Network 
    for Recommendation," SIGIR 2020.
    https://arxiv.org/pdf/2002.02126.pdf

This implementation includes:
- LightGCN base model with configurable GCN layers
- BPR (Bayesian Personalized Ranking) loss
- Negative sampling strategies
- Optional SGL (Self-supervised Graph Learning) extension
- Optional UltraGCN variant
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.sparse import csr_matrix
import random
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from .config import (
    DEVICE, LIGHTGCN_CONFIG, LIGHTGCN_TRAINING, BPR_CONFIG, 
    SGL_CONFIG, ULTRAGCN_CONFIG
)
from .preprocessing import sparse_matrix_to_torch


class BPRDataset(Dataset):
    """
    Dataset for BPR training with negative sampling.
    
    Each sample contains (user, positive_item, negative_item) triplets.
    """
    
    def __init__(self, n_users: int, n_items: int, 
                 train_user_items: Dict[int, set],
                 neg_sample_ratio: int = 1):
        """
        Args:
            n_users: Total number of users
            n_items: Total number of items
            train_user_items: Dict mapping user_idx to set of positive item indices
            neg_sample_ratio: Number of negative samples per positive sample
        """
        self.n_users = n_users
        self.n_items = n_items
        self.train_user_items = train_user_items
        self.neg_sample_ratio = neg_sample_ratio
        
        # Create list of (user, positive_item) pairs
        self.user_item_pairs = []
        for user_idx, item_set in train_user_items.items():
            for item_idx in item_set:
                self.user_item_pairs.append((user_idx, item_idx))
        
        self.all_items = set(range(n_items))
    
    def __len__(self):
        return len(self.user_item_pairs) * self.neg_sample_ratio
    
    def __getitem__(self, idx):
        # Get the base pair
        pair_idx = idx // self.neg_sample_ratio
        user_idx, pos_item_idx = self.user_item_pairs[pair_idx]
        
        # Sample a negative item (item not interacted by this user)
        user_pos_items = self.train_user_items[user_idx]
        neg_candidates = self.all_items - user_pos_items
        neg_item_idx = random.choice(list(neg_candidates))
        
        return user_idx, pos_item_idx, neg_item_idx


class LightGCN(nn.Module):
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
    
    The model learns user and item embeddings through neighborhood aggregation
    on the user-item interaction graph. Unlike traditional GCN, LightGCN removes
    feature transformation and nonlinear activation to focus on neighborhood aggregation.
    
    Final embeddings are computed as the weighted sum of embeddings at each layer:
        e_u = (1/(L+1)) * sum_{l=0}^{L} e_u^{(l)}
        e_i = (1/(L+1)) * sum_{l=0}^{L} e_i^{(l)}
    """
    
    def __init__(self, n_users: int, n_items: int, 
                 embedding_dim: int = LIGHTGCN_CONFIG['embedding_dim'],
                 n_layers: int = LIGHTGCN_CONFIG['n_layers'],
                 dropout: float = LIGHTGCN_CONFIG['dropout']):
        """
        Args:
            n_users: Number of users
            n_items: Number of items
            embedding_dim: Dimension of embeddings
            n_layers: Number of GCN propagation layers
            dropout: Dropout rate (typically 0 for LightGCN)
        """
        super(LightGCN, self).__init__()
        
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.dropout = dropout
        
        # Initialize user and item embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        
        # Initialize embeddings with Xavier uniform
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # Normalized adjacency matrix (set during training)
        self.norm_adj = None
        
    def set_adj_matrix(self, norm_adj: csr_matrix):
        """Set the normalized adjacency matrix."""
        self.norm_adj = sparse_matrix_to_torch(norm_adj).to(DEVICE)
    
    def get_ego_embeddings(self) -> torch.Tensor:
        """Get the concatenation of user and item embeddings (layer 0)."""
        return torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
    
    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: Perform graph convolution to get final embeddings.
        
        Returns:
            user_embeddings: [n_users, embedding_dim]
            item_embeddings: [n_items, embedding_dim]
        """
        # Get initial embeddings (layer 0)
        ego_embeddings = self.get_ego_embeddings()
        all_embeddings = [ego_embeddings]
        
        # Graph convolution layers
        for layer in range(self.n_layers):
            # Sparse matrix multiplication for graph propagation
            # e^{(l+1)} = (D^{-1/2} A D^{-1/2}) e^{(l)}
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            
            # Apply dropout if specified
            if self.dropout > 0 and self.training:
                ego_embeddings = F.dropout(ego_embeddings, p=self.dropout, training=True)
            
            all_embeddings.append(ego_embeddings)
        
        # Mean of all layers (including layer 0)
        all_embeddings = torch.stack(all_embeddings, dim=0)
        final_embeddings = torch.mean(all_embeddings, dim=0)
        
        # Split into user and item embeddings
        user_embeddings = final_embeddings[:self.n_users]
        item_embeddings = final_embeddings[self.n_users:]
        
        return user_embeddings, item_embeddings
    
    def get_users_items_embeddings(self, users: torch.Tensor, 
                                    items: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get embeddings for specific users and items.
        
        Args:
            users: Tensor of user indices
            items: Tensor of item indices
            
        Returns:
            user_embeds: Embeddings for specified users
            item_embeds: Embeddings for specified items
        """
        user_embeddings, item_embeddings = self.forward()
        user_embeds = user_embeddings[users]
        item_embeds = item_embeddings[items]
        return user_embeds, item_embeds
    
    def predict(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """
        Predict scores for user-item pairs.
        
        Args:
            users: Tensor of user indices
            items: Tensor of item indices
            
        Returns:
            scores: Predicted scores for each user-item pair
        """
        user_embeds, item_embeds = self.get_users_items_embeddings(users, items)
        scores = torch.sum(user_embeds * item_embeds, dim=1)
        return scores
    
    def get_all_ratings(self, users: torch.Tensor) -> torch.Tensor:
        """
        Get predicted ratings for all items for given users.
        
        Args:
            users: Tensor of user indices
            
        Returns:
            ratings: [len(users), n_items] tensor of predicted ratings
        """
        user_embeddings, item_embeddings = self.forward()
        user_embeds = user_embeddings[users]
        ratings = torch.matmul(user_embeds, item_embeddings.t())
        return ratings
    
    def bpr_loss(self, users: torch.Tensor, pos_items: torch.Tensor, 
                 neg_items: torch.Tensor) -> torch.Tensor:
        """
        Compute BPR (Bayesian Personalized Ranking) loss.
        
        BPR Loss = -log(sigmoid(pos_score - neg_score))
        
        Args:
            users: Tensor of user indices
            pos_items: Tensor of positive item indices
            neg_items: Tensor of negative item indices
            
        Returns:
            loss: BPR loss value
        """
        user_embeddings, item_embeddings = self.forward()
        
        user_embeds = user_embeddings[users]
        pos_embeds = item_embeddings[pos_items]
        neg_embeds = item_embeddings[neg_items]
        
        # Positive and negative scores
        pos_scores = torch.sum(user_embeds * pos_embeds, dim=1)
        neg_scores = torch.sum(user_embeds * neg_embeds, dim=1)
        
        # BPR loss
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        
        # L2 regularization on embeddings (ego embeddings only, as per paper)
        ego_user_embeds = self.user_embedding(users)
        ego_pos_embeds = self.item_embedding(pos_items)
        ego_neg_embeds = self.item_embedding(neg_items)
        
        reg_loss = (1/2) * (
            ego_user_embeds.norm(2).pow(2) + 
            ego_pos_embeds.norm(2).pow(2) + 
            ego_neg_embeds.norm(2).pow(2)
        ) / float(len(users))
        
        return loss, reg_loss


class LightGCNRecommender:
    """
    Wrapper class for LightGCN that provides the same interface as other recommenders.
    """
    
    def __init__(self, model: LightGCN, lightgcn_data: dict, train_ratings_df):
        """
        Args:
            model: Trained LightGCN model
            lightgcn_data: Dictionary containing mappings and data
            train_ratings_df: Training ratings DataFrame (for compatibility)
        """
        self.model = model
        self.lightgcn_data = lightgcn_data
        self.user_to_idx = lightgcn_data['user_to_idx']
        self.idx_to_item = lightgcn_data['idx_to_item']
        self.train_user_items = lightgcn_data['train_user_items']
        
        # Precompute all embeddings for efficient recommendations
        self.model.eval()
        with torch.no_grad():
            self.user_embeddings, self.item_embeddings = self.model.forward()
            self.user_embeddings = self.user_embeddings.cpu()
            self.item_embeddings = self.item_embeddings.cpu()
    
    def recommend(self, user_id: int, graph, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate recommendations for a user.
        
        Args:
            user_id: Original user ID
            graph: Not used, kept for interface compatibility
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of (movie_id, score) tuples
        """
        if user_id not in self.user_to_idx:
            return []
        
        user_idx = self.user_to_idx[user_id]
        
        # Get user embedding and compute scores with all items
        user_embed = self.user_embeddings[user_idx]
        scores = torch.matmul(user_embed, self.item_embeddings.t())
        
        # Mask out items the user has already interacted with
        if user_idx in self.train_user_items:
            for item_idx in self.train_user_items[user_idx]:
                scores[item_idx] = float('-inf')
        
        # Get top-k items
        top_scores, top_indices = torch.topk(scores, n_recommendations)
        
        recommendations = []
        for score, item_idx in zip(top_scores.numpy(), top_indices.numpy()):
            movie_id = self.idx_to_item[item_idx]
            recommendations.append((movie_id, float(score)))
        
        return recommendations


# ============================================================================
# SGL: Self-supervised Graph Learning Extension
# ============================================================================

class SGL(LightGCN):
    """
    SGL: Self-supervised Graph Learning for Recommendation
    
    Extends LightGCN with self-supervised contrastive learning on augmented graphs.
    
    Reference:
        Wu et al., "Self-supervised Graph Learning for Recommendation," SIGIR 2021.
    """
    
    def __init__(self, n_users: int, n_items: int,
                 embedding_dim: int = LIGHTGCN_CONFIG['embedding_dim'],
                 n_layers: int = LIGHTGCN_CONFIG['n_layers'],
                 dropout: float = LIGHTGCN_CONFIG['dropout'],
                 ssl_temp: float = SGL_CONFIG['ssl_temp'],
                 ssl_reg: float = SGL_CONFIG['ssl_reg'],
                 aug_type: str = SGL_CONFIG['aug_type'],
                 aug_ratio: float = SGL_CONFIG['aug_ratio']):
        
        super(SGL, self).__init__(n_users, n_items, embedding_dim, n_layers, dropout)
        
        self.ssl_temp = ssl_temp
        self.ssl_reg = ssl_reg
        self.aug_type = aug_type
        self.aug_ratio = aug_ratio
        
        # Augmented adjacency matrices
        self.norm_adj_aug1 = None
        self.norm_adj_aug2 = None
    
    def create_augmented_adj(self, norm_adj: csr_matrix) -> csr_matrix:
        """Create an augmented adjacency matrix based on aug_type."""
        if self.aug_type == 'ed':
            # Edge dropout
            return self._edge_dropout(norm_adj)
        elif self.aug_type == 'nd':
            # Node dropout
            return self._node_dropout(norm_adj)
        elif self.aug_type == 'rw':
            # Random walk
            return self._random_walk_sample(norm_adj)
        else:
            return norm_adj
    
    def _edge_dropout(self, adj: csr_matrix) -> csr_matrix:
        """Randomly drop edges from the adjacency matrix."""
        adj_coo = adj.tocoo()
        n_edges = len(adj_coo.data)
        
        # Create mask for edges to keep
        mask = np.random.rand(n_edges) > self.aug_ratio
        
        new_row = adj_coo.row[mask]
        new_col = adj_coo.col[mask]
        new_data = adj_coo.data[mask]
        
        # Re-normalize
        new_adj = csr_matrix((new_data, (new_row, new_col)), shape=adj.shape)
        degrees = np.array(new_adj.sum(axis=1)).flatten()
        degrees[degrees == 0] = 1
        d_inv_sqrt = np.power(degrees, -0.5)
        d_inv_sqrt_mat = csr_matrix((d_inv_sqrt, (np.arange(len(d_inv_sqrt)), 
                                                   np.arange(len(d_inv_sqrt)))), 
                                    shape=(len(d_inv_sqrt), len(d_inv_sqrt)))
        return d_inv_sqrt_mat @ new_adj @ d_inv_sqrt_mat
    
    def _node_dropout(self, adj: csr_matrix) -> csr_matrix:
        """Randomly drop nodes from the adjacency matrix."""
        n_nodes = adj.shape[0]
        keep_mask = np.random.rand(n_nodes) > self.aug_ratio
        
        adj_coo = adj.tocoo()
        edge_mask = keep_mask[adj_coo.row] & keep_mask[adj_coo.col]
        
        new_row = adj_coo.row[edge_mask]
        new_col = adj_coo.col[edge_mask]
        new_data = adj_coo.data[edge_mask]
        
        new_adj = csr_matrix((new_data, (new_row, new_col)), shape=adj.shape)
        degrees = np.array(new_adj.sum(axis=1)).flatten()
        degrees[degrees == 0] = 1
        d_inv_sqrt = np.power(degrees, -0.5)
        d_inv_sqrt_mat = csr_matrix((d_inv_sqrt, (np.arange(len(d_inv_sqrt)), 
                                                   np.arange(len(d_inv_sqrt)))), 
                                    shape=(len(d_inv_sqrt), len(d_inv_sqrt)))
        return d_inv_sqrt_mat @ new_adj @ d_inv_sqrt_mat
    
    def _random_walk_sample(self, adj: csr_matrix) -> csr_matrix:
        """Sample edges based on random walk probabilities."""
        # Simplified: Use edge dropout as fallback
        return self._edge_dropout(adj)
    
    def set_augmented_adj(self, norm_adj: csr_matrix):
        """Create and set augmented adjacency matrices for SSL."""
        aug_adj1 = self.create_augmented_adj(norm_adj)
        aug_adj2 = self.create_augmented_adj(norm_adj)
        self.norm_adj_aug1 = sparse_matrix_to_torch(aug_adj1).to(DEVICE)
        self.norm_adj_aug2 = sparse_matrix_to_torch(aug_adj2).to(DEVICE)
    
    def forward_augmented(self, aug_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with augmented adjacency matrix."""
        ego_embeddings = self.get_ego_embeddings()
        all_embeddings = [ego_embeddings]
        
        for _ in range(self.n_layers):
            ego_embeddings = torch.sparse.mm(aug_adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        
        all_embeddings = torch.stack(all_embeddings, dim=0)
        final_embeddings = torch.mean(all_embeddings, dim=0)
        
        user_embeddings = final_embeddings[:self.n_users]
        item_embeddings = final_embeddings[self.n_users:]
        
        return user_embeddings, item_embeddings
    
    def ssl_loss(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """
        Compute self-supervised contrastive loss.
        
        InfoNCE loss between embeddings from two augmented views.
        """
        # Get embeddings from two augmented views
        user_emb1, item_emb1 = self.forward_augmented(self.norm_adj_aug1)
        user_emb2, item_emb2 = self.forward_augmented(self.norm_adj_aug2)
        
        # User SSL loss
        user_emb1_norm = F.normalize(user_emb1[users], dim=1)
        user_emb2_norm = F.normalize(user_emb2[users], dim=1)
        
        pos_score_user = torch.sum(user_emb1_norm * user_emb2_norm, dim=1) / self.ssl_temp
        all_score_user = torch.matmul(user_emb1_norm, user_emb2_norm.t()) / self.ssl_temp
        ssl_loss_user = -torch.mean(pos_score_user - torch.logsumexp(all_score_user, dim=1))
        
        # Item SSL loss
        item_emb1_norm = F.normalize(item_emb1[items], dim=1)
        item_emb2_norm = F.normalize(item_emb2[items], dim=1)
        
        pos_score_item = torch.sum(item_emb1_norm * item_emb2_norm, dim=1) / self.ssl_temp
        all_score_item = torch.matmul(item_emb1_norm, item_emb2_norm.t()) / self.ssl_temp
        ssl_loss_item = -torch.mean(pos_score_item - torch.logsumexp(all_score_item, dim=1))
        
        return self.ssl_reg * (ssl_loss_user + ssl_loss_item)


# ============================================================================
# UltraGCN: Ultra Simplification of Graph Convolutional Networks
# ============================================================================

class UltraGCN(nn.Module):
    """
    UltraGCN: Ultra Simplification of Graph Convolutional Networks for Recommendation
    
    Removes explicit message passing by directly approximating the infinite-layer 
    graph convolution with a constraint loss.
    
    Reference:
        Mao et al., "UltraGCN: Ultra Simplification of Graph Convolutional Networks
        for Recommendation," CIKM 2021.
    """
    
    def __init__(self, n_users: int, n_items: int,
                 embedding_dim: int = LIGHTGCN_CONFIG['embedding_dim'],
                 w1: float = ULTRAGCN_CONFIG['w1'],
                 w2: float = ULTRAGCN_CONFIG['w2'],
                 w3: float = ULTRAGCN_CONFIG['w3'],
                 w4: float = ULTRAGCN_CONFIG['w4'],
                 negative_weight: int = ULTRAGCN_CONFIG['negative_weight'],
                 gamma: float = ULTRAGCN_CONFIG['gamma'],
                 lambda_: float = ULTRAGCN_CONFIG['lambda_']):
        
        super(UltraGCN, self).__init__()
        
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4
        self.negative_weight = negative_weight
        self.gamma = gamma
        self.lambda_ = lambda_
        
        # Embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # Constraint matrices (set during initialization)
        self.beta_uD = None  # User degree weights
        self.beta_iD = None  # Item degree weights
        self.ii_neighbor_mat = None  # Item-item neighbors
        self.ii_constraint_mat = None  # Item-item constraint weights
    
    def init_constraint_matrices(self, train_user_items: Dict[int, set]):
        """Initialize constraint matrices from training data."""
        # Compute user and item degrees
        user_degrees = torch.zeros(self.n_users)
        item_degrees = torch.zeros(self.n_items)
        
        for user_idx, items in train_user_items.items():
            user_degrees[user_idx] = len(items)
            for item_idx in items:
                item_degrees[item_idx] += 1
        
        # Avoid division by zero
        user_degrees[user_degrees == 0] = 1
        item_degrees[item_degrees == 0] = 1
        
        # Beta weights (inverse sqrt of degrees)
        self.beta_uD = (1.0 / torch.sqrt(user_degrees)).to(DEVICE)
        self.beta_iD = (1.0 / torch.sqrt(item_degrees)).to(DEVICE)
    
    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return user and item embeddings."""
        return self.user_embedding.weight, self.item_embedding.weight
    
    def predict(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs."""
        user_embeds = self.user_embedding(users)
        item_embeds = self.item_embedding(items)
        scores = torch.sum(user_embeds * item_embeds, dim=1)
        return scores
    
    def get_all_ratings(self, users: torch.Tensor) -> torch.Tensor:
        """Get ratings for all items for given users."""
        user_embeds = self.user_embedding(users)
        ratings = torch.matmul(user_embeds, self.item_embedding.weight.t())
        return ratings
    
    def compute_loss(self, users: torch.Tensor, pos_items: torch.Tensor, 
                    neg_items: torch.Tensor) -> torch.Tensor:
        """
        Compute UltraGCN loss.
        
        L = L_O + w1*L_I + w2*L_C
        where:
        - L_O: Positive sample loss with negative constraint
        - L_I: Item-item similarity constraint
        - L_C: Convergence constraint (L2 regularization)
        """
        user_embeds = self.user_embedding(users)
        pos_embeds = self.item_embedding(pos_items)
        neg_embeds = self.item_embedding(neg_items)
        
        # Positive scores
        pos_scores = torch.sum(user_embeds * pos_embeds, dim=1)
        
        # Negative scores
        neg_scores = torch.sum(user_embeds * neg_embeds, dim=1)
        
        # Omega weights (based on degrees)
        omega_weight = self.beta_uD[users] * self.beta_iD[pos_items]
        
        # L_O: Main loss with negative weighting
        pos_loss = -torch.mean(omega_weight * F.logsigmoid(pos_scores))
        neg_loss = -torch.mean(self.negative_weight * F.logsigmoid(-neg_scores))
        loss_o = pos_loss + neg_loss
        
        # L_C: L2 regularization (convergence constraint)
        reg_loss = self.lambda_ * (
            user_embeds.norm(2).pow(2) + 
            pos_embeds.norm(2).pow(2) + 
            neg_embeds.norm(2).pow(2)
        ) / float(len(users))
        
        total_loss = loss_o + reg_loss
        
        return total_loss, reg_loss


class UltraGCNRecommender:
    """Wrapper class for UltraGCN that provides the same interface as other recommenders."""
    
    def __init__(self, model: UltraGCN, lightgcn_data: dict, train_ratings_df):
        self.model = model
        self.lightgcn_data = lightgcn_data
        self.user_to_idx = lightgcn_data['user_to_idx']
        self.idx_to_item = lightgcn_data['idx_to_item']
        self.train_user_items = lightgcn_data['train_user_items']
        
        self.model.eval()
        with torch.no_grad():
            self.user_embeddings, self.item_embeddings = self.model.forward()
            self.user_embeddings = self.user_embeddings.cpu()
            self.item_embeddings = self.item_embeddings.cpu()
    
    def recommend(self, user_id: int, graph, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        if user_id not in self.user_to_idx:
            return []
        
        user_idx = self.user_to_idx[user_id]
        user_embed = self.user_embeddings[user_idx]
        scores = torch.matmul(user_embed, self.item_embeddings.t())
        
        if user_idx in self.train_user_items:
            for item_idx in self.train_user_items[user_idx]:
                scores[item_idx] = float('-inf')
        
        top_scores, top_indices = torch.topk(scores, n_recommendations)
        
        recommendations = []
        for score, item_idx in zip(top_scores.numpy(), top_indices.numpy()):
            movie_id = self.idx_to_item[item_idx]
            recommendations.append((movie_id, float(score)))
        
        return recommendations


class SGLRecommender:
    """Wrapper class for SGL that provides the same interface as other recommenders."""
    
    def __init__(self, model: SGL, lightgcn_data: dict, train_ratings_df):
        self.model = model
        self.lightgcn_data = lightgcn_data
        self.user_to_idx = lightgcn_data['user_to_idx']
        self.idx_to_item = lightgcn_data['idx_to_item']
        self.train_user_items = lightgcn_data['train_user_items']
        
        self.model.eval()
        with torch.no_grad():
            self.user_embeddings, self.item_embeddings = self.model.forward()
            self.user_embeddings = self.user_embeddings.cpu()
            self.item_embeddings = self.item_embeddings.cpu()
    
    def recommend(self, user_id: int, graph, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        if user_id not in self.user_to_idx:
            return []
        
        user_idx = self.user_to_idx[user_id]
        user_embed = self.user_embeddings[user_idx]
        scores = torch.matmul(user_embed, self.item_embeddings.t())
        
        if user_idx in self.train_user_items:
            for item_idx in self.train_user_items[user_idx]:
                scores[item_idx] = float('-inf')
        
        top_scores, top_indices = torch.topk(scores, n_recommendations)
        
        recommendations = []
        for score, item_idx in zip(top_scores.numpy(), top_indices.numpy()):
            movie_id = self.idx_to_item[item_idx]
            recommendations.append((movie_id, float(score)))
        
        return recommendations
