"""Sort conclusions into the four classical forms (A, E, I, O) with simple rules."""
import re

NAMES = {"A": "All X are Y", "E": "No X are Y", "I": "Some X are Y", "O": "Some X are not Y"}
NOT_ALL = r"\bnot (the case that |true that )?(all|every|everything|everyone)\b"
SOME = (r"\b(some|few|several|many|portion|subset|number of|at least one"
        r"|there (is|are|exist|exists))\b")
NOT = r"\b(not|cannot|without|lack|lacks|fail|fails)\b|n't\b"
NO = (r"\b(no|none|nothing|nobody|neither|never|impossible)\b|\bmutually exclusive\b"
      r"|\bthere (is|are) not\b|\bnot (one|a single|any)\b")


def conclusion_form(text):
    t = text.lower()
    if re.search(NOT_ALL, t):
        return "O"
    if re.search(NO, t):
        return "E"
    negated = re.search(NOT, t)
    if re.search(SOME, t):
        return "O" if negated else "I"
    return "E" if negated else "A"
