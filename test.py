from generator.generator import QuestionGenerator

generator = QuestionGenerator()

question = "What is Deep Learning?"

answer = """
Deep Learning is a subset of Machine Learning that
uses neural networks with multiple hidden layers.
"""

questions = generator.generate(question, answer)

print("=" * 50)

for i, q in enumerate(questions, start=1):
    print(f"{i}. {q}")