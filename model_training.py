# model_training.py

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics.pairwise import cosine_similarity

print("Loading datasets...")

# ---------------------------
# Load Datasets
# ---------------------------

books = pd.read_csv(
    "dataset/Books.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip",
    low_memory=False
)

ratings = pd.read_csv(
    "dataset/Ratings.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip"
)

users = pd.read_csv(
    "dataset/Users.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip"
)

print("Books:", books.shape)
print("Ratings:", ratings.shape)
print("Users:", users.shape)

# ---------------------------
# Data Cleaning
# ---------------------------

ratings['Book-Rating'] = pd.to_numeric(
    ratings['Book-Rating'],
    errors='coerce'
)

# ---------------------------
# Merge Books and Ratings
# ---------------------------

ratings_with_books = ratings.merge(
    books,
    on="ISBN"
)

print("Merged Data:", ratings_with_books.shape)

# ---------------------------
# Popular Books
# ---------------------------

num_rating_df = ratings_with_books.groupby(
    'Book-Title'
).count()['Book-Rating'].reset_index()

num_rating_df.rename(
    columns={'Book-Rating': 'num_ratings'},
    inplace=True
)

avg_rating_df = ratings_with_books.groupby(
    'Book-Title'
)['Book-Rating'].mean().reset_index()

avg_rating_df.rename(
    columns={'Book-Rating': 'avg_rating'},
    inplace=True
)

popular_df = num_rating_df.merge(
    avg_rating_df,
    on='Book-Title'
)

popular_df = popular_df[
    popular_df['num_ratings'] >= 250
].sort_values(
    'avg_rating',
    ascending=False
)

print("\nTop Popular Books")
print(popular_df.head())

# ---------------------------
# Collaborative Filtering
# ---------------------------

print("\nFinding Active Users...")

active_users = ratings_with_books.groupby(
    'User-ID'
).size()

active_users = active_users[
    active_users > 200
].index

filtered_rating = ratings_with_books[
    ratings_with_books['User-ID'].isin(active_users)
]

print("Filtered Rating Shape:", filtered_rating.shape)

# ---------------------------
# Famous Books
# ---------------------------

famous_books = filtered_rating.groupby(
    'Book-Title'
).size()

famous_books = famous_books[
    famous_books >= 50
].index

final_ratings = filtered_rating[
    filtered_rating['Book-Title'].isin(famous_books)
]

print("Final Ratings Shape:", final_ratings.shape)

# ---------------------------
# Pivot Table
# ---------------------------

print("\nCreating Pivot Table...")

pt = final_ratings.pivot_table(
    index='Book-Title',
    columns='User-ID',
    values='Book-Rating'
)

pt.fillna(0, inplace=True)

print("Pivot Table Shape:", pt.shape)

# ---------------------------
# Similarity Matrix
# ---------------------------

print("\nCalculating Similarity Matrix...")

similarity_scores = cosine_similarity(pt)

print(
    "Similarity Matrix Shape:",
    similarity_scores.shape
)

# ---------------------------
# Save Models
# ---------------------------

joblib.dump(
    popular_df,
    "popular.pkl"
)

joblib.dump(
    pt,
    "pt.pkl"
)

joblib.dump(
    similarity_scores,
    "similarity_scores.pkl"
)

print("\nModels Saved Successfully!")
print("popular.pkl")
print("pt.pkl")
print("similarity_scores.pkl")
