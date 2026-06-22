from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

#load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

# 2. Load pretrained Transformer Model
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

#3 . Input sentence 
text = "I LOVE MACHINE LEARNING"


#4. CONVERT TEXT INTO INPUT MODEL
inputs = tokenizer(text, return_tensors="pt",padding=True,truncation=True)

# pass  input into Transformer model 
outputs = model(**inputs)

#get prediction scores
logits = outputs.logits

#converts scores into probabilities
probabilities = torch.softmax(logits, dim=1)

#get final predicted class
predicted_class = torch.argmax(probabilities, dim=1).item()

#convert class number into label
label = ["NEGATIVE", "POSITIVE"]


print("text:", text)
print("tokens:", tokenizer.tokenize(text))
print("Token IDS:", inputs["input_ids"])
print("Logits:", logits)
print("probabilities:", probabilities)
print("prediction:", label[predicted_class])



