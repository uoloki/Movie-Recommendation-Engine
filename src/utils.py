import json
import pandas as pd

def get_user_rated_movies(user_id, graph):
    user_node = f"U{user_id}"
    if user_node not in graph:
        return []
    return [int(m[1:]) for m in graph.neighbors(user_node)]

def get_user_unrated_movies(user_id, graph, all_movie_ids):
    rated = set(get_user_rated_movies(user_id, graph))
    return list(all_movie_ids - rated)

def get_movie_title(movie_id, movies_df):
    movie_info = movies_df[movies_df['id'] == movie_id]
    if len(movie_info) > 0:
        return movie_info.iloc[0]['title']
    return f"Movie {movie_id}"

def get_user_rating(user_id, movie_id, graph):
    user_node = f"U{user_id}"
    movie_node = f"M{movie_id}"
    if graph.has_edge(user_node, movie_node):
        return graph[user_node][movie_node].get('weight', 0)
    return None

def parse_keywords(keywords_str):
    try:
        keywords_list = json.loads(keywords_str.replace("'", '"'))
        return [kw['name'] for kw in keywords_list]
    except:
        return []

def parse_genres(genres_str):
    try:
        genres_list = json.loads(genres_str.replace("'", '"'))
        return [genre['name'] for genre in genres_list]
    except:
        return []
