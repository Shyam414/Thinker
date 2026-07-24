import threading
import time

from queue_manager import QueueManager
from rag.rag import RAG

from learner.model import LearnerModel
from learner.finetune import FineTuner
from learner.q_generator import QuestionGenerator


queue = QueueManager()

rag = RAG()

learner = LearnerModel()

trainer = FineTuner(learner)

generator = QuestionGenerator(learner)


# =====================================================

def worker():

    while True:

        item = queue.next_question()

        if item is None:

            time.sleep(1)

            continue

        try:

            print("\n" + "=" * 60)
            print("Processing :", item["question"])
            print("=" * 60)

            # ----------------------------
            # RAG
            # ----------------------------

            context = rag.search(item["question"])


            print("RAG Finished")

            # ----------------------------
            # Train
            # ----------------------------

            trainer.train(context)

            print("Training Finished")

            # ----------------------------
            # Generate Questions
            # ----------------------------

            questions = generator.generate(
                context
            )

            print(f"Generated {len(questions)} Questions")

            # ----------------------------
            # Add Generated Questions
            # ----------------------------

            for q in questions:

                queue.add_question(

                    question=q,

                    priority=1,

                    parent=item["id"],

                    depth=item["depth"] + 1

                )

            # ----------------------------
            # Remove Processed Question
            # ----------------------------

            queue.remove(
                item["id"]
            )

            print("Question Removed")

        except Exception as e:

            print("\nWorker Error:", e)

            queue.reset(
                item["id"]
            )

            time.sleep(2)


# =====================================================

threading.Thread(

    target=worker,

    daemon=True

).start()

print("\nThinker Started...\n")


while True:

    question = input("Ask : ").strip()

    if question.lower() == "exit":

        print("Stopping Thinker...")

        break

    if question == "":
        continue

    queue.add_question(

        question=question,

        priority=0,

        parent=None,

        depth=0

    )

    print("Question Added")