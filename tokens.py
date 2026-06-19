sentence = "I LOVE AI"
token = sentence.split()
print(token)


import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


print("NLTK Imported Successfully")


from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer



sentence1 = "I am ADHITHI, learning AI in the USA and I want to Become AI Engineer"
sentence2 = "playing played plays players better went"
token = word_tokenize(sentence1)
tokens = word_tokenize(sentence2)
print(token)


stop_words = set(stopwords.words("english"))
filtered_words = []
for word in token:
    if word.lower() not in stop_words:
        filtered_words.append(word)
        print(filtered_words)



stemmer = PorterStemmer()
for word in tokens:
    stem_words = stemmer.stem(word)
    print(stem_words)

lemmatizer = WordNetLemmatizer()
for word in tokens:
    lemmatized_word = lemmatizer.lemmatize(word)
    print(lemmatized_word)


from sklearn.feature_extraction.text import CountVectorizer
sentences = ["i love AI",
             "I LOVE PYTHON"]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(sentences)
print(vectorizer.get_feature_names_out())
print(X.toarray())

from sklearn.feature_extraction.text import TfidfVectorizer
sentence = [" I LOVE AI",
            "I LOVE PYTHON",
            "AI IS AMAZING"]
vectorizer = TfidfVectorizer()
Y = vectorizer.fit_transform(sentence)
print(vectorizer.get_feature_names_out())
print(Y.toarray())

from gensim.models import Word2Vec
Sentences = [["I","LOVE","AI"],["I","LOVE","PYTHON"],["AI","IS","AMAZING"],["PYTHON","IS","POWERFUL"]]
model = Word2Vec(Sentences,vector_size=10,window=2,min_count=1)
print(model.wv["AI"])