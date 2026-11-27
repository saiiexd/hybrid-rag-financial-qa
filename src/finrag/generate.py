"""Answer a question from retrieved passages with a local LLM, with citations.

Each passage is shown to the model with a short label ([D1], [D2], ...). The
model must cite the labels it used. Labels are mapped back to corpus doc ids,
so every citation can be checked against the FiQA relevance labels.
"""

import re
import time
from dataclasses import dataclass, field

import httpx

OLLAMA = "http://127.0.0.1:11434"
GEN_MODEL = "qwen3:4b-instruct"
PASSAGE_CHARS = 1500  # long forum posts are cut to keep the prompt within 4k tokens
ABSTAIN = "I don't know based on the provided documents."

SYSTEM = f"""You answer personal-finance and investing questions using ONLY the numbered passages you are given.
Rules:
- Every sentence that states a fact or advice must end with the label of the passage it comes from, like [D2]. Use several labels if several passages support it, like [D1][D3].
- Do not use knowledge that is not in the passages.
- If the passages do not answer the question, reply exactly: {ABSTAIN}
- Be concise: at most 5 sentences."""

CITE_RE = re.compile(r"\[D(\d+)\]")


@dataclass
class Answer:
    text: str
    passages: list[tuple[str, str]]  # (doc_id, text) in label order D1, D2, ...
    cited_doc_ids: list[str] = field(default_factory=list)
    invalid_labels: list[str] = field(default_factory=list)
    abstained: bool = False
    seconds: float = 0.0


def build_prompt(question: str, passages: list[tuple[str, str]]) -> list[dict]:
    blocks = [f"[D{i}]\n{text[:PASSAGE_CHARS]}" for i, (_, text) in enumerate(passages, start=1)]
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[str]]:
    """Return (valid 1-based labels in first-use order, invalid labels as written)."""
    valid, invalid = [], []
    for m in CITE_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_passages:
            if n not in valid:
                valid.append(n)
        else:
            invalid.append(m.group(0))
    return valid, invalid


def is_abstention(text: str) -> bool:
    return text.strip().rstrip(".").lower() == ABSTAIN.rstrip(".").lower()


def chat(messages: list[dict], model: str = GEN_MODEL, client: httpx.Client | None = None, num_predict: int = 400) -> str:
    own = client is None
    client = client or httpx.Client(timeout=600)
    try:
        r = client.post(
            f"{OLLAMA}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": num_predict},
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    finally:
        if own:
            client.close()


def answer(question: str, passages: list[tuple[str, str]], client: httpx.Client | None = None) -> Answer:
    t = time.perf_counter()
    text = chat(build_prompt(question, passages), client=client)
    labels, invalid = parse_citations(text, len(passages))
    return Answer(
        text=text,
        passages=passages,
        cited_doc_ids=[passages[n - 1][0] for n in labels],
        invalid_labels=invalid,
        abstained=is_abstention(text),
        seconds=time.perf_counter() - t,
    )
