
from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load Models
popular_df = joblib.load("popular.pkl")
pt = joblib.load("pt.pkl")
similarity_scores = joblib.load("similarity_scores.pkl")
books = joblib.load("books.pkl")


@app.route('/')
def index():

    popular_books = []

    top_books = popular_df.head(20)

    for book_title in top_books['Book-Title'].values:

        temp_df = books[
            books['Book-Title'] == book_title
        ]

        if len(temp_df) > 0:

            popular_books.append({
                "title": temp_df['Book-Title'].values[0],
                "author": temp_df['Book-Author'].values[0],
                "image": temp_df['Image-URL-M'].values[0]
            })

    return render_template(
        'index.html',
        books=popular_books
    )

@app.route('/recommend', methods=['POST'])
def recommend():

    book_name = request.form.get('book_name')

    try:

        index = np.where(pt.index == book_name)[0][0]

        similar_items = sorted(
            list(enumerate(similarity_scores[index])),
            key=lambda x: x[1],
            reverse=True
        )[1:6]

        recommendations = []

        for i in similar_items:

            temp_df = books[
                books['Book-Title'] == pt.index[i[0]]
            ]

            recommendations.append({
                "title": temp_df['Book-Title'].values[0],
                "author": temp_df['Book-Author'].values[0],
                "image": temp_df['Image-URL-M'].values[0]
            })

        return render_template(
            'recommend.html',
            recommendations=recommendations,
            book_name=book_name
        )

    except Exception as e:

        print("ERROR:", e)

        return render_template(
            'recommend.html',
            recommendations=[],
            book_name=book_name
        )
    

if __name__ == '__main__':
    app.run(debug=True)