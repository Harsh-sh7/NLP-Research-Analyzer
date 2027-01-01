"""Compare the agent's retrieval modes on hand-written questions.

Each question in questions.json has one evidence phrase from the documents in
research_documents/. A passage is correct if it contains that phrase. The questions
deliberately avoid the documents' wording, because real users do too.

Run from the repository root:
    python -m backend.evals.run_retrieval            # print the table
    python -m backend.evals.run_retrieval --write    # also save results.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from backend.agent.tools.retrieval import MODES, _get_model, chunk_text, score_passages

HERE = Path(__file__).parent
DOCUMENTS = HERE.parent / "research_documents"


def _read(path: Path) -> str:
    if path.suffix == ".pdf":
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        return re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # rejoin words split across lines
    return path.read_text(encoding="utf-8")


def _normalise(text: str) -> str:
    return re.sub(r"[\s\-]+", "", text).lower()


def load_passages() -> list[str]:
    paths = sorted(DOCUMENTS.glob("*.txt")) + sorted(DOCUMENTS.glob("pdf_papers/*.pdf"))
    return [chunk for path in paths for chunk in chunk_text(_read(path))]


def load_questions() -> list[dict]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def relevance_matrix(passages: list[str], questions: list[dict]) -> np.ndarray:
    normalised = [_normalise(p) for p in passages]
    relevant = np.array([[_normalise(q["evidence"]) in p for p in normalised] for q in questions])
    missing = [q["question"] for q, row in zip(questions, relevant) if not row.any()]
    if missing:
        raise ValueError(f"Evidence not found in any passage: {missing}")
    return relevant


def metrics(scores: np.ndarray, relevant: np.ndarray) -> dict:
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(relevant, order, axis=1)
    first = hits.argmax(axis=1)  # position of the best-ranked correct passage
    return {
        "hit@1": round(float((first < 1).mean()), 3),
        "hit@3": round(float((first < 3).mean()), 3),
        "hit@5": round(float((first < 5).mean()), 3),
        "mrr@10": round(float(np.where(first < 10, 1 / (first + 1), 0).mean()), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--write", action="store_true", help="save results.json")
    args = parser.parse_args()

    passages, questions = load_passages(), load_questions()
    relevant = relevance_matrix(passages, questions)
    queries = [q["question"] for q in questions]
    _get_model()  # fail loudly here: score_passages would quietly fall back to TF-IDF

    results = {}
    for mode in MODES:
        start = time.perf_counter()
        scores = score_passages(passages, queries, mode)
        results[mode] = {**metrics(scores, relevant), "seconds": round(time.perf_counter() - start, 2)}

    print(f"{len(questions)} questions, {len(passages)} passages\n")
    print("| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Seconds |\n|---|---|---|---|---|---|")
    for mode, row in results.items():
        print(f"| {mode} | " + " | ".join(str(v) for v in row.values()) + " |")

    if args.write:
        report = {"questions": len(questions), "passages": len(passages), "results": results}
        (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
