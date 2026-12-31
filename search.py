"""Benzer doğrulama kayıtlarını bulma."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import clean

MIN_SIMILARITY = 0.30


class Search:
    def __init__(self, df):
        self.df = df
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.matrix = self.vectorizer.fit_transform(df["text"])

    def find(self, claim, k=3):
        query = self.vectorizer.transform([clean(claim)])
        sims = cosine_similarity(query, self.matrix)[0]
        top = sims.argsort()[::-1][:k]
        result = self.df.iloc[top].assign(similarity=sims[top])
        return result[result["similarity"] >= MIN_SIMILARITY]