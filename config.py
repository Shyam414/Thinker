import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

HF_STUDENT_MODEL = os.getenv("HF_STUDENT_MODEL")
HF_GENERATOR_MODEL = os.getenv("HF_GENERATOR_MODEL")
HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL")