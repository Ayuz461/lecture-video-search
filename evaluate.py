"""Step 4. Compare the full system with simpler ones on questions it has never seen.

Run: python evaluate.py          validation questions (use this while changing things)
     python evaluate.py test     test questions (run once, at the end)
"""
import json
import sys

import numpy as np

from data import BM25, QUESTION_TYPES, clip_text, load, metrics, rank_of_answer
from model import Ranker
from train import encode_clips, signals, train_encoder

EVERYTHING = {"meaning": 1, "picture": 1, "keywords": 1}
VARIANTS = {
    # name: (signals used, encoder options, training steps). None = the plain E5 speech vectors
    "Keywords only (BM25)": ({"keywords": 1}, None, 0),
    "Meaning only (E5)": ({"meaning": 1}, None, 0),
    "Simple hybrid (E5 + BM25)": ({"meaning": 1, "keywords": 1}, None, 0),
    "Full system": (EVERYTHING, {}, 200),
    "  without training the encoder": (EVERYTHING, {}, 0),
    "  without slide attention": (EVERYTHING, {"use_slides": False}, 200),
    "  without the graph": (EVERYTHING, {"links": ()}, 200),
    "  without slide pictures (CLIP)": ({"meaning": 1, "keywords": 1}, {}, 200),
    "  without keywords (BM25)": ({"meaning": 1, "picture": 1}, {}, 200),
}


def bootstrap(ranks, base, metric, rounds=10000):
    """95% interval for the difference in a metric between two systems, averaged over question types.

    The questions are redrawn with replacement many times to see how much the difference moves.
    A 'same words' question and its 'reworded' twin are always drawn together.
    """
    rng = np.random.default_rng(0)
    score = {"R@5": lambda r: r < 5, "MRR": lambda r: 1 / (1 + r)}[metric]
    difference = {t: score(ranks[t]).astype(float) - score(base[t]).astype(float) for t in ranks}
    twins, screen = len(ranks["reworded"]), len(ranks["on screen"])
    a = rng.integers(twins, size=(rounds, twins))
    b = rng.integers(screen, size=(rounds, screen))
    draws = (difference["same words"][a].mean(1) + difference["reworded"][a].mean(1)
             + difference["on screen"][b].mean(1)) / 3
    return np.percentile(draws, [2.5, 97.5])


def main(part):
    clips, slides, questions, split, vectors = load()
    texts = [q["question"] for q in questions]
    keyword_search = BM25([clip_text(c, slides) for c in clips])
    fit_on = [i for i, q in enumerate(questions) if q["split"] == "val"]
    results = {}
    for name, (use, options, steps) in VARIANTS.items():
        clip_vectors = vectors["speech"]
        if options is not None:
            encoder = train_encoder(clips, slides, split, vectors, steps=steps, **options)
            clip_vectors = encode_clips(encoder, clips, slides, vectors)
        features = signals(texts, vectors["question"], vectors["question_picture"],
                           clip_vectors, vectors, keyword_search)
        features = features * np.array([use.get(n, 0) for n in Ranker.names])
        ranker = Ranker().fit(features[fit_on], [questions[i] for i in fit_on])
        scores = ranker(features)
        results[name] = {t: np.array([rank_of_answer(scores[i], q["clips"]) for i, q in enumerate(questions)
                                      if q["split"] == part and q["type"] == t]) for t in QUESTION_TYPES}

    counts = {t: len(r) for t, r in results["Full system"].items()}
    print(f"{part} questions: {counts}, searching {len(clips)} clips\n")
    print(f"{'':34}{'average of the three types':^34}" + "".join(f"{t + ' R@5':>18}" for t in QUESTION_TYPES))
    print(f"{'':34}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}  ")
    table = {}
    for name, ranks in results.items():
        by_type = {t: metrics(r) for t, r in ranks.items()}
        average = {m: float(np.mean([by_type[t][m] for t in QUESTION_TYPES])) for m in ("R@1", "R@5", "R@10", "MRR")}
        table[name.strip()] = {"average": average, **{t: {m: float(v) for m, v in x.items()} for t, x in by_type.items()}}
        print(f"{name:34}" + "".join(f"{average[m]:8.3f}" for m in average) + "  "
              + "".join(f"{by_type[t]['R@5']:18.3f}" for t in QUESTION_TYPES))

    print("\nFull system minus each other system, with a 95% bootstrap interval")
    for name, ranks in results.items():
        if name != "Full system":
            row = f"{name.strip():34}"
            for metric in ("R@5", "MRR"):
                gap = table["Full system"]["average"][metric] - table[name.strip()]["average"][metric]
                low, high = bootstrap(results["Full system"], ranks, metric)
                table[name.strip()][f"gap {metric}"] = [gap, float(low), float(high)]
                row += f"  {metric} {gap:+.3f} [{low:+.3f}, {high:+.3f}]"
            print(row)
    json.dump(table, open(f"data/results_{part}.json", "w"), indent=1)


if __name__ == "__main__":
    main("test" if "test" in sys.argv[1:] else "val")
