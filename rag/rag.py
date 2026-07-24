from tavily import TavilyClient
from config import TAVILY_API_KEY

class RAG:
    def __init__(self):
        self.client = TavilyClient(api_key=TAVILY_API_KEY)

    def search(self, question):
        """
        Returns:
        {
            "question": "...",
            "answer": "...",
            "context": "...",
            "sources": [...]
        }
        """

        response = self.client.search(
            query=question,
            search_depth="advanced",
            max_results=3,
            include_answer=True,
            include_raw_content=False
        )

        answer = response.get("answer", "").strip()

        context_parts = []

        for result in response.get("results", []):
            title = result.get("title", "").strip()
            content = result.get("content", "").strip()
            url = result.get("url", "").strip()

            text = ""

            if title:
                text += f"Title: {title}\n"

            if content:
                text += f"{content}\n"

            if url:
                text += f"Source: {url}"

            context_parts.append(text.strip())

        context = "\n\n".join(context_parts)

        return {
            "question": question,
            "answer": answer,
            "context": context,
            "sources": response.get("results", [])
        }

    def training_example(self, question):
        """
        Returns a LoRA-ready training sample.
        """

        result = self.search(question)

        response = result["answer"]

        if len(response.strip()) == 0:
            return None

        return f"""### Instruction:
{question}

### Response:
{response}
"""

    def generator_context(self, question):
        """
        Context used for generating follow-up questions.
        """

        result = self.search(question)

        return f"""
Question:
{question}

Answer:
{result["answer"]}

Knowledge:
{result["context"]}
""".strip()