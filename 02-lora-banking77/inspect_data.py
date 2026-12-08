from datasets import load_dataset

data = load_dataset("PolyAI/banking77")

print(data)
print("Columns:", data["train"].column_names)
print("Train rows:", len(data["train"]))
print("Test rows:", len(data["test"]))
print("Intent count:", len(data["train"].features["label"].names))
print("First row:", data["train"][0])