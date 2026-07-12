GENERATOR_PROMPT = """
You are an AI Question Generator.

Given the following question and answer, generate exactly 10 meaningful follow-up questions.

Question:
{question}

Answer:
{answer}

Rules:
1. Don't repeat the original question.
2. Generate different types of questions:
   - What
   - Why
   - How
   - Applications
   - Advantages
   - Disadvantages
   - Comparison
   - Future
   - Research
3. Return ONLY the numbered questions.
"""