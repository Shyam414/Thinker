CURIOSITY_PROMPT = """
You have just learned the following context.

==================== CONTEXT ====================

{context}

=================================================

Your task is to think like a curious researcher.

Generate ONLY questions that are NOT completely
answered by the context above.

Rules:

1. Don't repeat information already present.
2. Ask WHY questions.
3. Ask HOW questions.
4. Ask WHAT IF questions.
5. Ask prerequisite questions.
6. Ask limitation questions.
7. Stop if there are no meaningful questions left.
8. Return ONLY numbered questions.

Questions:
"""