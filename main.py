import threading
import time

from queue_manager import QueueManager
from rag.rag import RAG
from learner.model import LearnerModel
from learner.finetune import FineTuner
from learner.q_generator import QuestionGenerator

MAX_DEPTH = 3
SAVE_EVERY = 10

queue = QueueManager()
rag = RAG()
learner = LearnerModel()
trainer = FineTuner(learner)
generator = QuestionGenerator(learner)

processed = 0


def worker():
    global processed

    while True:

        item = queue.pop_next_question()

        if item is None:
            time.sleep(1)
            continue

        print("\n" + "=" * 60)
        print("Question :", item["question"])
        print("Depth    :", item["depth"])
        print("=" * 60)

        try:

            example = rag.training_example(item["question"])

            if example is None:
                print("No knowledge found.")
                continue



            trainer.train(example)

            processed += 1

            # Save occasionally
            if processed % SAVE_EVERY == 0:
                learner.save_adapter()

            if item["depth"] >= MAX_DEPTH:
                print("Maximum depth reached.")
                continue

            context = rag.generator_context(item["question"])

            questions = generator.generate(context)

            print(f"Generated {len(questions)} questions")

            for q in questions:

                queue.add_question(
                    question=q,
                    priority=item["priority"] + 1,
                    parent=item["id"],
                    depth=item["depth"] + 1
                )

        except Exception as e:

            print("Worker Error:", e)

            queue.requeue(item)

            time.sleep(2)


def main():

    thread = threading.Thread(
        target=worker,
        daemon=True
    )

    thread.start()

    print("=" * 60)
    print("Self Learning Agent Started")
    print("Type 'exit' to quit.")
    print("=" * 60)

    while True:

        question = input("\nAsk > ").strip()

        if not question:
            continue

        if question.lower() == "exit":

            learner.save_adapter()

            print("Adapter Saved")

            break

        added = queue.add_question(
            question=question,
            priority=0,
            parent=None,
            depth=0
        )

        if added:
            print("Question Added")
        else:
            print("Question Already Exists")


if __name__ == "__main__":
    main()