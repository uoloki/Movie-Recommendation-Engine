import numpy as np
import networkx as nx
from sklearn.decomposition import TruncatedSVD

from .config import *
from .utils import get_user_rated_movies, get_user_rating

class PopularityBaseline:
    def __init__(self, train_ratings_df):
        movie_popularity = train_ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        movie_popularity.columns = ['movieId', 'avg_rating', 'count']
        movie_popularity['score'] = movie_popularity['avg_rating'] * np.log1p(movie_popularity['count'])
        self.popular_movies = movie_popularity.sort_values('score', ascending=False)
    
    def recommend(self, user_id, graph, n_recommendations=10):
        rated_movies = set(get_user_rated_movies(user_id, graph))
        recommendations = []
        for _, row in self.popular_movies.iterrows():
            if row['movieId'] not in rated_movies:
                recommendations.append((int(row['movieId']), row['score']))
            if len(recommendations) >= n_recommendations:
                break
        return recommendations

class ImprovedUserBasedCF:
    def __init__(self, user_projection, k_neighbors=USER_CF_NEIGHBORS, min_common=USER_CF_MIN_COMMON):
        self.user_projection = user_projection
        self.k_neighbors = k_neighbors
        self.min_common = min_common
    
    def recommend(self, user_id, graph, n_recommendations=10):
        user_node = f"U{user_id}"
        if user_node not in self.user_projection:
            return []
        
        rated_movies = set(get_user_rated_movies(user_id, graph))
        
        neighbors = list(self.user_projection.neighbors(user_node))
        neighbor_weights = [(n, self.user_projection[user_node][n]['weight']) 
                           for n in neighbors]
        neighbor_weights = [(n, w) for n, w in neighbor_weights if w >= self.min_common]
        neighbor_weights.sort(key=lambda x: x[1], reverse=True)
        top_neighbors = neighbor_weights[:self.k_neighbors]
        
        if not top_neighbors:
            return []
        
        movie_scores = {}
        movie_raters = {}
        
        for neighbor_node, similarity in top_neighbors:
            neighbor_id = int(float(neighbor_node[1:]))
            neighbor_movies = get_user_rated_movies(neighbor_id, graph)
            
            for movie_id in neighbor_movies:
                if movie_id not in rated_movies:
                    rating = get_user_rating(neighbor_id, movie_id, graph)
                    if rating >= RATING_THRESHOLD:
                        if movie_id not in movie_scores:
                            movie_scores[movie_id] = {'sum': 0, 'weight_sum': 0}
                        movie_scores[movie_id]['sum'] += rating * similarity
                        movie_scores[movie_id]['weight_sum'] += similarity
                        
                        if movie_id not in movie_raters:
                            movie_raters[movie_id] = 0
                        movie_raters[movie_id] += 1
        
        recommendations = []
        for movie_id, scores in movie_scores.items():
            if scores['weight_sum'] > 0 and movie_raters[movie_id] >= 2:
                pred_rating = scores['sum'] / scores['weight_sum']
                confidence = min(movie_raters[movie_id] / 5.0, 1.0)
                final_score = pred_rating * confidence
                recommendations.append((movie_id, final_score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class ImprovedItemBasedCF:
    def __init__(self, movie_projection, rating_threshold=RATING_THRESHOLD, min_similarity=ITEM_CF_MIN_SIMILARITY):
        self.movie_projection = movie_projection
        self.rating_threshold = rating_threshold
        self.min_similarity = min_similarity
    
    def recommend(self, user_id, graph, n_recommendations=10):
        rated_movies_with_ratings = [(mid, get_user_rating(user_id, mid, graph)) 
                                      for mid in get_user_rated_movies(user_id, graph)]
        
        high_rated = [(mid, r) for mid, r in rated_movies_with_ratings if r >= self.rating_threshold]
        
        if not high_rated:
            high_rated = sorted(rated_movies_with_ratings, key=lambda x: x[1], reverse=True)[:10]
        
        rated_movie_ids = set([mid for mid, _ in rated_movies_with_ratings])
        
        movie_scores = {}
        movie_support = {}
        
        for source_movie_id, source_rating in high_rated:
            source_node = f"M{source_movie_id}"
            if source_node not in self.movie_projection:
                continue
            
            for similar_movie_node in self.movie_projection.neighbors(source_node):
                similar_movie_id = int(float(similar_movie_node[1:]))
                if similar_movie_id in rated_movie_ids:
                    continue
                
                similarity = self.movie_projection[source_node][similar_movie_node]['weight']
                if similarity >= self.min_similarity:
                    normalized_sim = min(similarity / 20.0, 1.0)
                    score = source_rating * normalized_sim
                    
                    if similar_movie_id not in movie_scores:
                        movie_scores[similar_movie_id] = 0
                        movie_support[similar_movie_id] = 0
                    movie_scores[similar_movie_id] += score
                    movie_support[similar_movie_id] += 1
        
        recommendations = []
        for movie_id, score in movie_scores.items():
            if movie_support[movie_id] >= 2:
                final_score = score * min(movie_support[movie_id] / 5.0, 1.0)
                recommendations.append((movie_id, final_score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class SemanticContentRecommender:
    def __init__(self, semantic_similarity, movie_id_to_idx, idx_to_movie_id, rating_threshold=RATING_THRESHOLD):
        self.semantic_similarity = semantic_similarity
        self.movie_id_to_idx = movie_id_to_idx
        self.idx_to_movie_id = idx_to_movie_id
        self.rating_threshold = rating_threshold
    
    def recommend(self, user_id, graph, n_recommendations=10):
        rated_movies_with_ratings = [(mid, get_user_rating(user_id, mid, graph)) 
                                      for mid in get_user_rated_movies(user_id, graph)]
        
        high_rated = [(mid, r) for mid, r in rated_movies_with_ratings if r >= self.rating_threshold]
        
        if not high_rated:
            high_rated = sorted(rated_movies_with_ratings, key=lambda x: x[1], reverse=True)[:10]
        
        rated_movie_ids = set([mid for mid, _ in rated_movies_with_ratings])
        
        movie_scores = {}
        movie_support = {}
        
        for source_movie_id, source_rating in high_rated:
            if source_movie_id not in self.movie_id_to_idx:
                continue
            
            source_idx = self.movie_id_to_idx[source_movie_id]
            similarities = self.semantic_similarity[source_idx]
            
            top_similar_indices = np.argsort(similarities)[-50:][::-1]
            
            for target_idx in top_similar_indices:
                if target_idx in self.idx_to_movie_id:
                    similarity = similarities[target_idx]
                    if similarity > SEMANTIC_SIMILARITY_THRESHOLD:
                        target_movie_id = self.idx_to_movie_id[target_idx]
                        if target_movie_id not in rated_movie_ids:
                            score = source_rating * similarity
                            if target_movie_id not in movie_scores:
                                movie_scores[target_movie_id] = 0
                                movie_support[target_movie_id] = 0
                            movie_scores[target_movie_id] += score
                            movie_support[target_movie_id] += 1
        
        recommendations = []
        for movie_id, score in movie_scores.items():
            confidence = min(movie_support[movie_id] / 3.0, 1.0)
            final_score = score * confidence
            recommendations.append((movie_id, final_score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class MatrixFactorizationRecommender:
    def __init__(self, user_item_matrix, user_to_idx, idx_to_movie, n_factors=SVD_FACTORS):
        svd = TruncatedSVD(n_components=n_factors, random_state=RANDOM_STATE)
        self.user_factors = svd.fit_transform(user_item_matrix)
        self.movie_factors = svd.components_.T
        self.user_to_idx = user_to_idx
        self.idx_to_movie = idx_to_movie
    
    def recommend(self, user_id, graph, n_recommendations=10):
        if user_id not in self.user_to_idx:
            return []
        
        user_idx = self.user_to_idx[user_id]
        user_vec = self.user_factors[user_idx]
        
        scores = user_vec @ self.movie_factors.T
        
        rated_movies = set(get_user_rated_movies(user_id, graph))
        
        recommendations = []
        for movie_idx, score in enumerate(scores):
            movie_id = self.idx_to_movie[movie_idx]
            if movie_id not in rated_movies:
                recommendations.append((movie_id, score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class HybridRecommender:
    def __init__(self, graph_recommender, content_recommender, graph_weight=HYBRID_GRAPH_WEIGHT):
        self.graph_recommender = graph_recommender
        self.content_recommender = content_recommender
        self.graph_weight = graph_weight
        self.content_weight = 1 - graph_weight
    
    def recommend(self, user_id, graph, n_recommendations=10):
        graph_recs = self.graph_recommender.recommend(user_id, graph, n_recommendations=50)
        content_recs = self.content_recommender.recommend(user_id, graph, n_recommendations=50)
        
        graph_scores = {movie_id: score for movie_id, score in graph_recs}
        content_scores = {movie_id: score for movie_id, score in content_recs}
        
        all_movies = set(graph_scores.keys()) | set(content_scores.keys())
        
        max_graph = max(graph_scores.values()) if graph_scores else 1.0
        max_content = max(content_scores.values()) if content_scores else 1.0
        
        hybrid_scores = {}
        for movie_id in all_movies:
            g_score = graph_scores.get(movie_id, 0) / max_graph
            c_score = content_scores.get(movie_id, 0) / max_content
            hybrid_scores[movie_id] = self.graph_weight * g_score + self.content_weight * c_score
        
        recommendations = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

class EnsembleRecommender:
    def __init__(self, recommenders, weights=None):
        self.recommenders = recommenders
        if weights is None:
            weights = [1.0 / len(recommenders)] * len(recommenders)
        self.weights = weights
    
    def recommend(self, user_id, graph, n_recommendations=10):
        all_scores = {}
        
        for recommender, weight in zip(self.recommenders, self.weights):
            try:
                recs = recommender.recommend(user_id, graph, n_recommendations=50)
                if not recs:
                    continue
                
                max_score = max([s for _, s in recs]) if recs else 1.0
                for movie_id, score in recs:
                    normalized_score = (score / max_score) * weight
                    if movie_id not in all_scores:
                        all_scores[movie_id] = 0
                    all_scores[movie_id] += normalized_score
            except:
                continue
        
        recommendations = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]
