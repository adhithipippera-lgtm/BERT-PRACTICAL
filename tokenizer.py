from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = " I LOVE MACHINE LEARNING"

tokens = tokenizer.tokenize(text)

ids = tokenizer.convert_tokens_to_ids(tokens)


print(tokens)
print(ids)
inputs = ["adhithi"]
print(type(inputs))
print(inputs)
