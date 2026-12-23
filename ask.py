"""Step 5. Ask a question. Prints the best moments and, if Ollama is running, a cited answer.

Run: python ask.py "Why does the picture in a pinhole camera come out upside down?"
     python ask.py --no-llm "the slide with an old world map"

For the written answer, install Ollama (ollama.com) and run: ollama pull llama3.2
"""
import argparse
import json
import re
import urllib.request

import numpy as np
import torch

from data import BM25, clip_text, load
from embed import ClipEncoder as PictureModel
from embed import TextEncoder
from model import ClipEncoder, Ranker
from train import encode_clips, signals


class LectureSearch:
    def __init__(self):
        self.clips, self.slides, _, _, self.vectors = load()
        saved = torch.load("data/model.pt")
        encoder = ClipEncoder(torch.zeros(384), torch.zeros(384))
        encoder.load_state_dict(saved["encoder"])
        self.clip_vectors = encode_clips(encoder, self.clips, self.slides, self.vectors)
        self.ranker = Ranker(saved["ranker"])
        self.keyword_search = BM25([clip_text(c, self.slides) for c in self.clips])
        self.text_model, self.picture_model = TextEncoder(), PictureModel()

    def __call__(self, question, k=5):
        """The k best clips, with the three signals that put them there."""
        features = signals([question], self.text_model([question], "query"),
                           self.picture_model.texts([question]), self.clip_vectors, self.vectors,
                           self.keyword_search)[0]
        best = np.argsort(-self.ranker(features))[:k]
        return [(self.clips[i], features[i]) for i in best]

    def passage(self, clip):
        """The clip with the clip before and after it, so the language model reads a whole explanation."""
        near = [self.clips[i] for i in (clip["id"] - 1, clip["id"], clip["id"] + 1)
                if 0 <= i < len(self.clips) and self.clips[i]["lecture"] == clip["lecture"]]
        text = " ".join(s for c in near for s in c["sentences"])
        slide = "; ".join(self.slides[clip["slide"]][:8]) if clip["slide"] else "none"
        return f"{text}\n(Slide on screen: {slide})"


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def build_prompt(question, passages):
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return ("Answer the question using only the lecture passages below. Use two or three sentences. "
            "After each fact, cite the passage number in square brackets, like [2]. "
            "If the passages do not contain the answer, say that you could not find it.\n\n"
            f"{numbered}\n\nQuestion: {question}")


def ask_llama(prompt, model="llama3.2", url="http://localhost:11434/api/chat"):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "options": {"temperature": 0}}
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=300))["message"]["content"]


def cited(answer, found):
    """Turn [2] into a lecture and a time. The time comes from the data, never from the language model."""
    numbers = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer))
    return [(n, found[n - 1][0]) for n in numbers if 1 <= n <= len(found)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--no-llm", action="store_true")
    options = parser.parse_args()
    search = LectureSearch()
    found = search(options.question)
    print()
    for number, (clip, (meaning, picture, keywords)) in enumerate(found, start=1):
        print(f"[{number}] {clip['lecture']}  {clock(clip['start'])}-{clock(clip['end'])}  slide: {clip['slide'] or 'none'}")
        print(f"    meaning {meaning:+.1f}  picture {picture:+.1f}  keywords {keywords:+.1f}")
        print(f"    {' '.join(clip['sentences'])[:160]}...")
    if options.no_llm:
        return
    try:
        answer = ask_llama(build_prompt(options.question, [search.passage(clip) for clip, _ in found]))
    except OSError:
        print("\nOllama is not running, so there is no written answer. See the top of this file.")
        return
    print(f"\n{answer}\n")
    for number, clip in cited(answer, found):
        print(f"[{number}] {clip['lecture']} at {clock(clip['start'])}")


if __name__ == "__main__":
    main()
