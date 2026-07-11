def remove_duplicates(questions):
    """
    Remove duplicate questions.
    """

    unique = []

    for q in questions:
        if q not in unique:
            unique.append(q)

    return unique