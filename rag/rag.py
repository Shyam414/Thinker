from tavily import TavilyClient

from config import TAVILY_API_KEY


class RAG:

    def __init__(self):

        self.client = TavilyClient(
            api_key=TAVILY_API_KEY
        )

    # ----------------------------------------------------

    def search(self, question):

        response = self.client.search(

            query=question,

            search_depth="advanced",

            max_results=5,

            include_answer=True,

            include_raw_content=True

        )

        context = ""

        # AI generated answer
        if response.get("answer"):

            context += "Summary:\n"

            context += response["answer"]

            context += "\n\n"

        # Retrieved documents
        if response.get("results"):

            context += "Knowledge:\n\n"

            for doc in response["results"]:

                title = doc.get("title", "")

                content = doc.get("content", "")

                raw = doc.get("raw_content", "")

                context += f"Title: {title}\n"

                context += f"{content}\n"

                if raw:

                    context += raw

                context += "\n\n"

        return context.strip()