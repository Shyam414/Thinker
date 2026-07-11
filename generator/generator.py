from transformers import pipeline

from config import (
    HF_GENERATOR_MODEL,
    HF_TOKEN
)

from generator.prompts import GENERATOR_PROMPT
from generator.parser import parse_questions
from generator.filters import remove_duplicates


class QuestionGenerator:

    def __init__(self):

        self.pipe = pipeline(
            "text-generation",
            model=HF_GENERATOR_MODEL,
            token=HF_TOKEN
        )

    def generate(self, answer):

        prompt = GENERATOR_PROMPT.format(
            answer=answer
        )

        output = self.pipe(
            prompt,
            max_new_tokens=300,
            temperature=0.8,
            do_sample=True
        )[0]["generated_text"]

        generated = output[len(prompt):]

        questions = parse_questions(generated)

        questions = remove_duplicates(questions)

        return questions