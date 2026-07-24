from learner.model import LearnerModel
from learner.q_generator import QuestionGenerator

learner = LearnerModel()

generator = QuestionGenerator(
    learner
)

questions = generator.generate(
    "dl is deep learning"
)

print(questions)