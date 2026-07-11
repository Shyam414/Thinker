from generator.generator import QuestionGenerator

generator = QuestionGenerator()

answer = """
Deep Learning is a subset of Machine Learning that
uses neural networks with multiple hidden layers.
"""

questions = generator.generate(answer)

for q in questions:
    print(q)