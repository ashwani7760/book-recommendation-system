from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

popular_df = joblib.load("popular.pkl")
pt = joblib.load("pt.pkl")
similarity_scores = joblib.load("similarity_scores.pkl")
books = joblib.load("books.pkl")


@app.route('/')
def index():

    popular_books = []

    top_books = popular_df['Book-Title'].head(20).values

    for book_title in top_books:
        temp_df = books[books['Book-Title'] == book_title]

        if len(temp_df) > 0:
            popular_books.append({
                "title": temp_df['Book-Title'].values[0],
                "author": temp_df['Book-Author'].values[0],
                "image": temp_df['Image-URL-M'].values[0]
            })

    book_list = list(pt.index)

    return render_template(
        'index.html',
        books=popular_books,
        book_list=book_list
    )


@app.route('/recommend', methods=['POST'])
def recommend():

    book_name = request.form.get('book_name')

    try:
        # user input ko lowercase me convert kiya
        user_input = book_name.lower()

        # pt.index me partial match find kiya
        matched_books = [
            book for book in pt.index
            if user_input in book.lower()
        ]

        # agar koi book match nahi hui
        if len(matched_books) == 0:
            return render_template(
                'recommend.html',
                recommendations=[],
                book_name=book_name,
                message="Book not found. Please try full book name."
            )

        # first matched book select ki
        selected_book = matched_books[0]

        # selected book ka index find kiya
        index = np.where(pt.index == selected_book)[0][0]

        similar_items = sorted(
            list(enumerate(similarity_scores[index])),
            key=lambda x: x[1],
            reverse=True
        )[1:6]

        recommendations = []

        for i in similar_items:
            temp_df = books[books['Book-Title'] == pt.index[i[0]]]

            recommendations.append({
                "title": temp_df['Book-Title'].values[0],
                "author": temp_df['Book-Author'].values[0],
                "image": temp_df['Image-URL-M'].values[0]
            })

        return render_template(
            'recommend.html',
            recommendations=recommendations,
            book_name=selected_book,
            message=""
        )

    except Exception as e:
        print("ERROR:", e)

        return render_template(
            'recommend.html',
            recommendations=[],
            book_name=book_name,
            message="Something went wrong."
        )

if __name__ == '__main__':
    app.run(debug=True)