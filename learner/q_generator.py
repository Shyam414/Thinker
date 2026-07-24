import re

from learner.prompts import CURIOSITY_PROMPT


class QuestionGenerator:

    def __init__(self, learner):

        self.learner = learner

    # ---------------------------------------------

    def parse_questions(self, text):

        questions = []

        for line in text.split("\n"):

            line = line.strip()

            if not line:
                continue

            # Remove numbering
            line = re.sub(r"^\d+[\.\)]\s*", "", line)

            if len(line) > 5:

                questions.append(line)

        return questions

    # ---------------------------------------------

    def generate(self, context):

        prompt = CURIOSITY_PROMPT.format(

            context=context

        )

        output = self.learner.generate(

            prompt=prompt,

            max_new_tokens=300,

            temperature=0.8,

            top_p=0.9

        )

        questions = self.parse_questions(output)

        return questions