import pandas as pd
import joblib

books = pd.read_csv(
    "dataset/Books.csv",
    sep=";",
    encoding="latin-1",
    on_bad_lines="skip",
    low_memory=False
)

joblib.dump(books, "books.pkl")

print("books.pkl saved")