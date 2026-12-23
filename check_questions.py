"""Read random questions next to the clip that should answer them, and mark each one good or bad.

The questions were written by an AI model, so a person should check a sample of them.

Run: python check_questions.py      marks are saved in data/checked.json
"""
import json
import random
from pathlib import Path

from data import load


def main():
    clips, slides, questions, _, _ = load()
    path = Path("data/checked.json")
    checked = json.load(open(path)) if path.exists() else {}
    left = [q for q in questions if q["question"] not in checked]
    random.shuffle(left)
    for q in left:
        clip = clips[q["clips"][0]]
        print(f"\n{'-' * 80}\nQUESTION ({q['type']}): {q['question']}\n")
        print(f"CLIP: {clip['lecture']}, {clip['start']:.0f}-{clip['end']:.0f} seconds, slide {clip['slide'] or 'none'}")
        print(" ".join(clip["sentences"]))
        if clip["slide"]:
            print("ON THE SLIDE:", " | ".join(slides[clip["slide"]]))
        answer = input("\nDoes the clip answer it? [y/n, q to stop] ").strip().lower()
        if answer == "q":
            break
        if answer in ("y", "n"):
            checked[q["question"]] = answer
            json.dump(checked, open(path, "w"), indent=0)
    good = sum(v == "y" for v in checked.values())
    print(f"\nChecked {len(checked)}, good {good}")


if __name__ == "__main__":
    main()
