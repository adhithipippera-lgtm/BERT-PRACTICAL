from transformers import pipeline

classifier = pipeline("sentiment-analysis")

review = ["I LOVE MACHINE LEARNING",
                    "I HATE BUGS",
                    "THIS MOVIE IS AMAZING",
                    "THIS MOVIE IS TERRIBLE"]

result = classifier(review)

for review, result in zip(review, result):
    print(review)
    print(result)
    print("-------------------")
