from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd

docs = [
"The football team won the championship after a thrilling match.",
"Cricket players train hard to improve their batting and bowling skills.",
"The government announced new economic reforms to boost employment.",
"Elections are crucial for maintaining democracy in a country."
]

# Bag of Words
bow = CountVectorizer(stop_words="english")
x = bow.fit_transform(docs)

print("Bag of Words:")
print(pd.DataFrame(x.toarray(), columns=bow.get_feature_names_out()))

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
x = tfidf.fit_transform(docs)

print("\nTF-IDF:")
print(pd.DataFrame(x.toarray(),
                   columns=tfidf.get_feature_names_out()).round(2))
