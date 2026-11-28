"""Record real answers from the running API into static/demo.json.

The web page uses the recording when there is no API behind it (for example
when static/ is hosted as a plain website), and says clearly that the answers
are recorded. Nothing in the recording is edited by hand.

Start the server first:  uv run uvicorn hybrid_rag.serve:app --port 8000
Then:                    uv run python scripts/record_demo.py
"""

import datetime
import json
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000"
OUT = Path("static/demo.json")
QUESTIONS = [
    "Is it ever a good idea to close credit cards?",
    "How can I withdraw money from my LLC?",
    "Buying puts without owning underlying",
    "What is the difference between fund and portfolio?",
    "What type of pension should I get?",
    "Should I pay off my car loan early or invest the money?",
    "Are dividends taxed differently from capital gains?",
    "How do index funds keep their fees so low?",
    "Rationale behind using 12, 26 and 9 to calculate MACD",  # the model abstains on this one
]


def main() -> None:
    with httpx.Client(base_url=API, timeout=600) as client:
        # Warm-up (not recorded): the first call loads the models in Ollama, which would
        # make the first recorded timings look like the normal speed.
        client.post("/ask", json={"question": "warm up"}).raise_for_status()
        runs = {}
        for q in QUESTIONS:
            r = client.post("/ask", json={"question": q})
            r.raise_for_status()
            runs[q] = r.json()
            print(f"{runs[q]['seconds']:5.1f}s  abstained={runs[q]['abstained']}  {q}")
        stats = client.get("/stats").json()
    out = {"recorded_at": datetime.date.today().isoformat(), "runs": runs, "stats": stats}
    OUT.write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
