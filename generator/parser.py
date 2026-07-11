import re


def parse_questions(output: str):
    """
    Convert model output into a list of questions.
    """

    questions = []

    for line in output.split("\n"):
        line = line.strip()

        if not line:
            continue

        # Remove numbering like:
        # 1.
        # 2)
        # - 
        line = re.sub(r'^\d+[\.\)]\s*', '', line)
        line = line.lstrip("- ").strip()

        if line:
            questions.append(line)

    return questions