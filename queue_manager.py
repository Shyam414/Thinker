import json
import os


class QueueManager:

    def __init__(self, path="storage/learning_queue.json"):
        self.path = path

        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        if not os.path.exists(self.path):
            with open(self.path, "w") as f:
                json.dump([], f, indent=4)

    def load(self):
        try:
            with open(self.path, "r") as f:
                content = f.read().strip()

                if not content:
                    return []

                return json.loads(content)

        except (FileNotFoundError, json.JSONDecodeError):
            self.save([])
            return []

    def save(self, queue):
        with open(self.path, "w") as f:
            json.dump(queue, f, indent=4)

    def add_question(self, question, priority=1, parent=None, depth=0):

        queue = self.load()

        next_id = max((item["id"] for item in queue), default=0) + 1

        item = {
            "id": next_id,
            "question": question,
            "priority": priority,
            "parent": parent,
            "depth": depth,
            "status": "pending"
        }

        queue.append(item)

        queue.sort(key=lambda x: x["priority"])

        self.save(queue)

    def next_question(self):

        queue = self.load()

        for item in queue:
            if item["status"] == "pending":
                item["status"] = "processing"
                self.save(queue)
                return item

        return None

    def complete(self, question_id):

        queue = self.load()

        for item in queue:
            if item["id"] == question_id:
                item["status"] = "done"
                break

        self.save(queue)

    def reset(self, question_id):

        queue = self.load()

        for item in queue:

            if item["id"] == question_id:

                item["status"] = "pending"

        self.save(queue)

    def remove(self, question_id):

        queue = self.load()

        queue = [

            item

            for item in queue

            if item["id"] != question_id

        ]

        self.save(queue)