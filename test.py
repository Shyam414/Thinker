from transformers import pipeline
from dotenv import load_dotenv
import os

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL = os.getenv("HF_GENERATOR_MODEL")

print("=" * 50)
print("Model:", MODEL)
print("Token Loaded:", HF_TOKEN is not None)
print("=" * 50)

pipe = pipeline(
    "text-generation",
    model=MODEL,
    token=HF_TOKEN
)

prompt = "What is Deep Learning?"

result = pipe(
    prompt,
    max_new_tokens=100,
    do_sample=False
)

print(result[0]["generated_text"])