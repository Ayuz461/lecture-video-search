"""Loading, keyword search (BM25) and the metrics. Everything else builds on this file."""
import json
import re
from collections import Counter, defaultdict

import numpy as np

QUESTION_TYPES = ("same words", "reworded", "on screen")


def load():
    clips, slides, questions, split = (
        json.load(open(f"data/{name}.json")) for name in ("clips", "slides", "questions", "split"))
    vectors = {name: array.astype(np.float32) if array.dtype == np.float16 else array
               for name, array in np.load("data/embeddings.npz").items()}
    return clips, slides, questions, split, vectors


def clip_text(clip, slides):
    """What was said, followed by what is written on the slide."""
    return " ".join(clip["sentences"] + (slides[clip["slide"]] if clip["slide"] else []))


def zscore(scores):
    """For each question: how many standard deviations above the average clip is each clip?

    Meaning, picture and keyword scores have different ranges. This puts them on one scale.
    """
    return (scores - scores.mean(-1, keepdims=True)) / (scores.std(-1, keepdims=True) + 1e-9)


class BM25:
    """Keyword search. Rare words count more, repeats count less and less, long texts are penalised."""

    def __init__(self, texts, k=1.2, b=0.75):
        self.index, self.n, self.k = defaultdict(list), len(texts), k
        counts = [Counter(self.words(t)) for t in texts]
        length = np.array([sum(c.values()) for c in counts])
        self.length_penalty = k * (1 - b + b * length / length.mean())
        for i, count in enumerate(counts):
            for word, times in count.items():
                self.index[word].append((i, times))

    @staticmethod
    def words(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def __call__(self, question):
        scores = np.zeros(self.n)
        for word in set(self.words(question)):
            if word in self.index:
                docs, times = map(np.array, zip(*self.index[word]))
                rarity = np.log(1 + (self.n - len(docs) + 0.5) / (len(docs) + 0.5))
                scores[docs] += rarity * times * (self.k + 1) / (times + self.length_penalty[docs])
        return scores


def rank_of_answer(scores, right_clips):
    """0 means a right clip came first. Counts the wrong clips that score higher than the best right one."""
    best = scores[right_clips].max()
    wrong = np.delete(scores, right_clips)
    return int((wrong > best).sum())


def metrics(ranks):
    ranks = np.asarray(ranks)
    return {"R@1": (ranks < 1).mean(), "R@5": (ranks < 5).mean(),
            "R@10": (ranks < 10).mean(), "MRR": (1 / (1 + ranks)).mean()}
