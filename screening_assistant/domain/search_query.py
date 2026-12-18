"""Reading a Scopus query: which keywords it searched for, without the year, type and other filters."""

import re

# Scopus fields that hold search words; the rest (PUBYEAR, DOCTYPE, LANGUAGE...) only narrow the results.
KEYWORD_FIELD: re.Pattern[str] = re.compile(
    r"(?P<negation>\bNOT\s+)?(?<![\w-])(?:TITLE-ABS-KEY-AUTH|TITLE-ABS-KEY|TITLE-ABS|AUTHKEY|INDEXTERMS|TITLE|ABS|KEY|ALL)"
    r"\s*\(",
    re.IGNORECASE
)
EXPRESSION_JOINER: str = "; "


def _closing_parenthesis(text: str, start: int) -> int | None:
    """Index of the parenthesis closing the one just before start; parentheses in quoted phrases are ignored."""
    depth: int = 1
    is_quoted: bool = False
    for index in range(start, len(text)):
        character: str = text[index]
        if character == '"':
            is_quoted = not is_quoted
        elif is_quoted:
            continue
        elif character == '(':
            depth += 1
        elif character == ')':
            depth -= 1
            if depth == 0:
                return index
    return None


def extract_search_keywords(query: str) -> str:
    """The keyword expressions of a Scopus query, e.g. "<keyword 1> AND <keyword 2>".

    Returns:
        The content of every keyword field, joined with "; " (excluded ones as "NOT (...)"), or the whole query
        when it has no keyword field or its parentheses do not match.
    """
    expressions: list[str] = []
    position: int = 0
    while (match := KEYWORD_FIELD.search(query, position)) is not None:
        end: int | None = _closing_parenthesis(query, match.end())
        if end is None:
            return query.strip()
        expression: str = ' '.join(query[match.end():end].split())
        if expression:
            expressions.append(f"NOT ({expression})" if match["negation"] else expression)
        position = end + 1
    return EXPRESSION_JOINER.join(expressions) or query.strip()
