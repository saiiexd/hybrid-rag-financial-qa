"""Keyboard labelling for the human checks, one item at a time. Saves after every answer; run again to resume.

  uv run python scripts/label.py manual   # label the 20 answers: s = SUPPORTED, p = PARTIAL, u = UNSUPPORTED
  uv run python scripts/label.py errors   # pick a cause for each of the 20 missed questions, plus an optional note

Other keys: b = back one item, q = quit (progress is kept).
The judge's verdict is never shown, so the manual check stays blind.
"""

import argparse
import csv
import shutil
import textwrap
from pathlib import Path

MODES = {
    "manual": {
        "file": Path("results/generation_manual_check.csv"),
        "column": 4,
        "choices": {"s": "SUPPORTED", "p": "PARTIAL", "u": "UNSUPPORTED"},
        "fields": [("QUESTION", 1), ("ANSWER", 2), ("PASSAGES THE MODEL SAW", 3)],
        "note_column": None,
    },
    "errors": {
        "file": Path("results/error_analysis.csv"),
        "column": 5,
        "choices": {"1": "vocabulary", "2": "too short", "3": "label missing", "4": "long post cut", "5": "other"},
        "fields": [("QUESTION", 1), ("LABELLED-CORRECT POSTS", 3), ("RANKS (top 20 per setup)", 4), ("WHAT WE RETRIEVED (top 3)", 2)],
        "note_column": 6,
    },
}


def show(title: str, text: str, width: int) -> None:
    print(f"\033[1m{title}\033[0m")
    for para in text.split("\n"):
        print(textwrap.fill(para, width) if para.strip() else "")
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--file", type=Path, help="label a different CSV (for testing)")
    args = p.parse_args()
    m = MODES[args.mode]
    path = args.file or m["file"]
    rows = list(csv.reader(path.open(newline="")))
    header, data = rows[0], rows[1:]
    width = min(shutil.get_terminal_size().columns, 110) - 2
    keys = " / ".join(f"{k} = {v}" for k, v in m["choices"].items())

    def save() -> None:
        with path.open("w", newline="") as f:
            csv.writer(f).writerows([header, *data])

    i = next((n for n, r in enumerate(data) if not r[m["column"]].strip()), len(data))
    while i < len(data):
        r = data[i]
        print("\033[2J\033[H", end="")  # clear the screen
        done = sum(bool(x[m["column"]].strip()) for x in data)
        print(f"{args.mode}: item {i + 1} of {len(data)}  (labelled {done})   qid {r[0]}\n")
        for title, col in m["fields"]:
            show(title, r[col], width)
        key = input(f"{keys}  |  b = back, q = quit > ").strip().lower()
        if key == "q":
            break
        if key == "b":
            i = max(0, i - 1)
            continue
        if key not in m["choices"]:
            continue
        r[m["column"]] = m["choices"][key]
        if m["note_column"] is not None:
            r[m["note_column"]] = input("note (optional, Enter to skip) > ").strip()
        save()
        i += 1
    done = sum(bool(x[m["column"]].strip()) for x in data)
    print(f"\nSaved {path}: {done} of {len(data)} labelled." + ("  All done." if done == len(data) else "  Run again to continue."))


if __name__ == "__main__":
    main()
