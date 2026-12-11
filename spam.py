from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

texts = [
    "win a free prize now", "claim your cash reward", "limited offer click here",
    "are we meeting for lunch", "please send the class notes", "your assignment is due tomorrow"
]
labels = ["spam", "spam", "spam", "ham", "ham", "ham"]
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(texts, labels)

while True:
    message = input("Message (or quit): ")
    if message.lower() == "quit": break
    print("Prediction:", model.predict([message])[0])
