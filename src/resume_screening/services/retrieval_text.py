import re

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:\+\+|#)?",
)


def tokenize_retrieval_text(
    text: str,
) -> list[str]:
    return TOKEN_PATTERN.findall(
        text.casefold()
    )
