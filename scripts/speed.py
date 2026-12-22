"""How long ICE takes to get the memories for a question, step by step. No model answers here.

    DATABASE_URL=…/a_copy_of_a_filled_database python scripts/speed.py questions.json --out before.json [--limit 20]

`questions.json` is a list of {"question": …}. Use a copy of a database: searching marks memories as used.
The saved file holds every reranker score and what was chosen, so two versions can be compared: `--against before.json`.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.api import memory_preparation  # noqa: E402
from src.api.config import settings  # noqa: E402
from src.api.db import SessionLocal  # noqa: E402
from src.api.memory_decision import derive_total_budget  # noqa: E402
from src.classifier.classifier import PyTorchClassifier  # noqa: E402
from src.retrieval import reranker  # noqa: E402
from src.retrieval.orchestrator import HybridRetrievalOrchestrator as Search  # noqa: E402

STEPS = {"_facts_leg": "facts", "_bm25_episodic": "words", "_vector_episodic": "meaning", "_cold_lookup": "cold",
         "_relevant_cluster_ids": "clusters", "_rerank": "rerank", "_apply_coverage": "coverage",
         "_enforce_token_budget": "budget", "_procedural_lookup": "procedures"}
spent, scored = defaultdict(float), []


def timed(owner, name, label):
    inner = getattr(owner, name)

    def run(*args, **kwargs):
        start = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            spent[label] += time.perf_counter() - start
    setattr(owner, name, run)


def card(field):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return float(out.stdout.split("\n")[0])


def wait_until_cool(target, minutes):
    """A hot card runs at a fraction of its speed, so each question starts from the same temperature. False if it never got there."""
    end = time.monotonic() + minutes * 60
    while card("temperature.gpu") > target:
        if time.monotonic() > end:
            return False
        time.sleep(2)
    return True


def main():
    args = argparse.ArgumentParser()
    args.add_argument("questions")
    args.add_argument("--out", required=True)
    args.add_argument("--limit", type=int, default=20)
    args.add_argument("--against")
    args.add_argument("--cool", type=float, help="start each question only when the card is at or below this many degrees")
    args.add_argument("--wait", type=float, default=15, help="minutes to wait for that, for each question")
    args = args.parse_args()
    asked = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    asked = asked[:: max(1, len(asked) // args.limit)][:args.limit]

    for name, label in STEPS.items():
        timed(Search, name, label)
    timed(memory_preparation, "assemble_budgeted_prompt", "prompt")
    inner = reranker.score_pairs

    def keep_scores(pairs):
        values = inner(pairs)
        scored.append({hashlib.sha256(passage.encode()).hexdigest()[:12]: v for (_, passage), v in zip(pairs, values, strict=True)})
        return values
    reranker.score_pairs = keep_scores

    classifier = PyTorchClassifier()
    budget = derive_total_budget(32768, settings)
    rows = []
    for item in [asked[0], *asked]:          # the first is asked twice: loading the models is not counted
        db = SessionLocal()
        spent.clear(), scored.clear()
        cool = wait_until_cool(args.cool, args.wait) if args.cool else None
        began = card("temperature.gpu")
        start = time.perf_counter()
        result = classifier.classify(item["question"])
        result.prompt = item["question"]
        spent["classify"] = time.perf_counter() - start
        got = memory_preparation.prepare_memory_context(
            db=db, classifier=classifier, classification=result, conversation_id="00000000-0000-0000-0000-000000000000",
            user_message=item["question"], scope={}, turn_count=0, total_tokens=0, total_budget=budget, serving_window=32768,
            base_retrieve=True, memory_slots=[], bookmarked_texts=[])
        total = time.perf_counter() - start
        ended, clock = card("temperature.gpu"), card("clocks.sm")
        print(f"start {began:.0f} C · end {ended:.0f} C, {clock:.0f} MHz · {total:.2f} s" + (" · NEVER GOT COOL ENOUGH" if cool is False else ""),
              file=sys.stderr, flush=True)
        db.rollback()
        db.close()
        rows.append({"id": item.get("id"), "total": total, "start_c": began, "end_c": ended, "mhz": clock, "cool": cool, "steps": dict(spent), "scores": list(scored),
                     "chosen": [hashlib.sha256(f.text.encode()).hexdigest()[:12] for f in got.fragments], "tokens": sum(f.token_count for f in got.fragments)})
    loading, rows = rows[0], rows[1:]
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    Path(args.out).write_text(json.dumps({"rows": rows, "first": loading["total"], "peak_gb": peak}), encoding="utf-8")

    mid = lambda key: statistics.median(r["steps"].get(key, 0) for r in rows) * 1000      # noqa: E731
    totals = sorted(r["total"] for r in rows)
    print(f"{len(rows)} questions · middle {statistics.median(totals):.2f} s · slowest {totals[-1]:.2f} s · "
          f"first, with loading {loading['total']:.1f} s · peak {peak:.2f} GB")
    for key in sorted(rows[0]["steps"], key=lambda k: -mid(k)):
        print(f"  {key:<11}{mid(key):8.0f} ms")
    if args.against:
        before = json.loads(Path(args.against).read_text(encoding="utf-8"))["rows"]
        gaps, same, other = [], 0, 0
        for old, new in zip(before, rows, strict=True):
            same += old["chosen"] == new["chosen"]
            for a, b in zip(old["scores"], new["scores"], strict=True):
                gaps += [abs(a[k] - b[k]) for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None]
                other += len(a.keys() ^ b.keys())
        print(f"same memories in the same order: {same} of {len(rows)} · largest score difference {max(gaps, default=0):.4f}, "
              f"middle {statistics.median(gaps) if gaps else 0:.4f} · {other} read by only one of the two")


if __name__ == "__main__":
    main()
