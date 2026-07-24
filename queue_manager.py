import json
import os
import threading


class QueueManager:
    def __init__(self, path="storage/learning_queue.json"):
        self.path = path
        self.lock = threading.Lock()

        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        if not os.path.exists(path):
            self._write([])

    def _read(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return []
                return json.loads(content)
        except Exception:
            return []

    def _write(self, data):
        temp = self.path + ".tmp"

        with open(temp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        os.replace(temp, self.path)

    def load(self):
        with self.lock:
            return self._read()

    def save(self, queue):
        with self.lock:
            self._write(queue)

    def exists(self, question):
        question = question.strip().lower()

        queue = self.load()

        for item in queue:
            if item["question"].strip().lower() == question:
                return True

        return False

    def add_question(
        self,
        question,
        priority=1,
        parent=None,
        depth=0
    ):
        question = question.strip()

        with self.lock:
            queue = self._read()

            for item in queue:
                if item["question"].strip().lower() == question.lower():
                    return False

            next_id = max(
                (x["id"] for x in queue),
                default=0
            ) + 1

            queue.append(
                {
                    "id": next_id,
                    "question": question,
                    "priority": priority,
                    "parent": parent,
                    "depth": depth,
                    "status": "pending",
                }
            )

            queue.sort(
                key=lambda x: (x["priority"], x["depth"])
            )

            self._write(queue)

        return True

    def pop_next_question(self):
        with self.lock:
            queue = self._read()

            if not queue:
                return None

            item = queue.pop(0)

            self._write(queue)

            return item

    def requeue(self, item):
        with self.lock:
            queue = self._read()

            queue.append(item)

            queue.sort(
                key=lambda x: (x["priority"], x["depth"])
            )

            self._write(queue)

    def remove(self, question_id):
        with self.lock:
            queue = self._read()

            queue = [
                x
                for x in queue
                if x["id"] != question_id
            ]

            self._write(queue)

    def clear(self):
        with self.lock:
            self._write([])

    def size(self):
        return len(self.load())

    def pending(self):
        return self.load()