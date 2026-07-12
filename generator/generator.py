from config import (
    HF_GENERATOR_MODEL,
    HF_TOKEN
)

from models.llm import LLM

from generator.prompts import GENERATOR_PROMPT
from generator.parser import parse_questions
from generator.filters import remove_duplicates


class QuestionGenerator:

    def __init__(self):

        self.model = LLM(
            model_name=HF_GENERATOR_MODEL,
            token=HF_TOKEN
        )

    def generate(self, question, answer):

        prompt = GENERATOR_PROMPT.format(
            question=question,
            answer=answer
        )

        output = self.model.generate(
            prompt=prompt,
            max_new_tokens=300,
            temperature=0.8,
            top_p=0.9
        )

        questions = parse_questions(output)
        questions = remove_duplicates(questions)

        return questions