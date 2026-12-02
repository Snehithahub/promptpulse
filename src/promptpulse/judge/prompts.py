"""Judge prompts. Each asks for structured JSON; scores are computed in code, not by the LLM."""

from __future__ import annotations

_PREAMBLE = (
    "You are PromptPulse-Judge, a strict and impartial evaluator of answers produced by an LLM "
    "application. Follow the instructions exactly and reply with a single JSON object only, "
    "with no markdown and no text outside the JSON."
)

FAITHFULNESS = (
    f"{_PREAMBLE}\nMetric: faithfulness.\n"
    "Break the ANSWER into short, self-contained factual claims. For each claim decide whether "
    "it is directly supported by the CONTEXT. Use only the CONTEXT, never your own knowledge. "
    "Ignore greetings, hedges and follow-up questions.\n"
    'Reply as: {"claims": [{"claim": "<claim>", "supported": true, "reason": "<short reason>"}]}\n'
    'If the answer contains no factual claims, reply {"claims": []}.'
)

ANSWER_RELEVANCE = (
    f"{_PREAMBLE}\nMetric: answer_relevance.\n"
    "Judge how directly and completely the ANSWER addresses the QUESTION. Do not judge factual "
    "accuracy. Rating rubric: 5 = fully answers with no irrelevant content; 4 = answers with "
    "minor gaps or minor irrelevant content; 3 = partially answers; 2 = mostly off-topic or "
    "evasive; 1 = does not answer, refuses, or is unrelated. Set noncommittal to true if the "
    "answer avoids committing to an answer (for example 'I am not sure' or 'it depends').\n"
    'Reply as: {"reason": "<one sentence>", "rating": <integer 1-5>, "noncommittal": false}'
)

CONTEXT_RECALL = (
    f"{_PREAMBLE}\nMetric: context_recall.\n"
    "Break the REFERENCE answer into short statements. For each statement decide whether it can "
    "be attributed to (is supported by) the CONTEXT.\n"
    'Reply as: {"statements": [{"statement": "<statement>", "attributed": true, '
    '"reason": "<short reason>"}]}'
)

RETRY_SUFFIX = (
    "Your previous reply could not be parsed. Reply again with ONLY the JSON object in exactly "
    "the requested shape."
)


def format_contexts(contexts: list[str]) -> str:
    return "\n".join(f"[{i}] {c.strip()}" for i, c in enumerate(contexts, start=1))


def faithfulness_user(question: str, contexts: list[str], answer: str) -> str:
    return f"QUESTION:\n{question}\n\nCONTEXT:\n{format_contexts(contexts)}\n\nANSWER:\n{answer}"


def answer_relevance_user(question: str, answer: str) -> str:
    return f"QUESTION:\n{question}\n\nANSWER:\n{answer}"


def context_recall_user(question: str, contexts: list[str], reference: str) -> str:
    return (
        f"QUESTION:\n{question}\n\nCONTEXT:\n{format_contexts(contexts)}\n\nREFERENCE:\n{reference}"
    )
