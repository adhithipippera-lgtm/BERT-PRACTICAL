import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {
    "Review":[
              "I LOVE THIS MOVIE",
              "THIS MOVIE IS AMAZING",
              "EXCELLENT ACTING",
              "I HATE THIS MOVIE",
              "THIS MOVIE IS TERRIBLE",
              "BAD ACTING"
              ],
    "Sentiment":[
        1,
        1,
        1,
        0,
        0,
        0
    ]          
}

df = pd.DataFrame(data)
print(df)
X = df["Review"]
Y = df["Sentiment"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)
X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)


model = LogisticRegression()
model.fit(X_train, Y_train)
prediction = model.predict(X_test)

accuracy = accuracy_score(Y_test, prediction)
print("accuracy:", accuracy)

new_Review = [" I LOVE THIS AMAZING MOVIE"]
new_Review_tfidf = vectorizer.transform(new_Review)

prediction = model.predict(new_Review_tfidf)

if prediction[0] == 1:
    print("Postive Review")
else:
    print("Negative Review")
        