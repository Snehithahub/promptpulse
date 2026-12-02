"""Offline analysis for choosing the semantic-cache similarity threshold.

Embeds every phrasing in the workload with the cache's embedding model and reports, for each
threshold, how many paraphrase pairs (same intent) would match and how many pairs from
different intents would wrongly match.

    python -m promptpulse.threshold_report
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from promptpulse.bench import load_intents


def analyse(model_name: str, thresholds: list[float], workload: str | None = None) -> dict:
    from fastembed import TextEmbedding

    intents = load_intents(workload)
    texts = [q for item in intents for q in item["queries"]]
    labels = [item["intent"] for item in intents for _ in item["queries"]]
    vectors = np.array(list(TextEmbedding(model_name).embed(texts)), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = vectors @ vectors.T
    same, cross = [], []
    for i, j in itertools.combinations(range(len(texts)), 2):
        (same if labels[i] == labels[j] else cross).append(float(sims[i, j]))
    same_a, cross_a = np.array(same), np.array(cross)
    worst = max(
        ((float(sims[i, j]), texts[i], texts[j])
         for i, j in itertools.combinations(range(len(texts)), 2) if labels[i] != labels[j]),
    )  # fmt: skip
    return {
        "model": model_name,
        "phrasings": len(texts),
        "paraphrase_pairs": len(same),
        "cross_intent_pairs": len(cross),
        "paraphrase_similarity_median": round(float(np.median(same_a)), 3),
        "cross_intent_similarity_max": round(worst[0], 3),
        "closest_cross_intent_pair": worst[1:],
        "thresholds": [
            {
                "threshold": t,
                "paraphrase_pairs_matched_pct": round(float((same_a >= t).mean() * 100), 1),
                "cross_intent_pairs_matched": int((cross_a >= t).sum()),
            }
            for t in thresholds
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--workload")
    p.add_argument("--thresholds", default="0.80,0.85,0.88,0.90,0.92,0.95")
    args = p.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]
    print(json.dumps(analyse(args.model, thresholds, args.workload), indent=2))


if __name__ == "__main__":
    main()
