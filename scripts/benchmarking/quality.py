"""Output quality checks from the recovery evaluator."""

import re


def unpack_text(row):
    """Treat an unfinished <think> block as reasoning, including its whole tail."""
    content = row.get("content") or ""
    blocks = []
    pos = 0
    visible = []
    for match in re.finditer(r"<think>(.*?)(?:</think>|\Z)", content, re.I | re.S):
        visible.append(content[pos : match.start()])
        blocks.append(match[1])
        pos = match.end()
    visible.append(content[pos:])
    # Some backends render text up to </think> without an opening tag.
    final = "".join(visible)
    if "</think>" in final.lower():
        head, final = re.split("</think>", final, maxsplit=1, flags=re.I)
        blocks.append(head)
    return final.strip(), [row.get("reasoning") or "", *blocks]


def repeated(text):
    tokens = re.findall(r"[^\W_]+", text.casefold())[-8192:]
    # Four consecutive repeats comprising at least 20 words, capped at 80 words per motif.
    # A single repeated word needs twenty occurrences.
    for width in range(1, min(80, len(tokens) // 4) + 1):
        run = 0
        target = max(3 * width, 20 - width)
        for a, b in zip(tokens, tokens[width:]):
            run = run + 1 if a == b else 0
            if run >= target:
                return True
    return False


def output_quality(content, reasoning=""):
    """Detect missing visible text and repetitive output, independently of exact match."""
    visible, blocks = unpack_text({"content": content, "reasoning": reasoning})
    return {
        "empty_final": not visible,
        "repetition": any(repeated(part) for part in [visible, *blocks] if part),
    }
