import re
from learner.prompts import CURIOSITY_PROMPT

class QuestionGenerator:

    def __init__(self, learner):
        self.learner = learner

    def parse_questions(self, text):

        import re

        questions = []
        seen = set()

        for line in text.splitlines():

            line = line.strip()

            line = re.sub(r"^\d+[\.\)]\s*", "", line)

            if len(line) < 10:
                continue

            if not line.endswith("?"):
                continue

            if not re.match(r"^[A-Za-z0-9 ,.'\"()\-:!?]+$", line):
                continue

            if line.lower() in seen:
                continue

            seen.add(line.lower())

            questions.append(line)

        return questions

    def generate(self, context, max_questions=10):

        prompt = CURIOSITY_PROMPT.format(
            context=context,
            max_questions=max_questions
        )

        output = self.learner.generate(
            prompt=prompt,
            max_new_tokens=128,
            temperature=0.3,
            top_p=0.9,
            do_sample=False
        )

        return self.parse_questions(output)