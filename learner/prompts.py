CURIOSITY_PROMPT = """
You have learned the following knowledge.

==================== KNOWLEDGE ====================
{context}
===================================================

Your job is to think like a curious researcher.

Generate follow-up questions that would improve your understanding.

Rules:
1. Ask only useful questions.
2. Don't repeat information already known.
3. Ask WHY questions.
4. Ask HOW questions.
5. Ask WHAT IF questions.
6. Ask about assumptions.
7. Ask about limitations.
8. Ask prerequisite questions.
9. Return ONLY numbered questions.
10. Generate at most {max_questions} questions.

Questions:
"""
