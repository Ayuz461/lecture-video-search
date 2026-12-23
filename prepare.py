"""Step 1. Cut 20 lecture videos into short clips.

Input : the MaViLS dataset (github.com/andererka/MaViLS), which gives, for every
        spoken sentence, its end time in the video and the slide on screen.
Output: data/clips.json   one entry per clip: lecture, start, end, slide, sentences
        data/slides.json  the text lines written on each slide
        data/slides/      one small picture per slide

Run   : python prepare.py path/to/MaViLS
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pymupdf

MAX_SECONDS = 45      # a clip never runs longer than this
MIN_SECONDS = 12      # shorter pieces are joined to the clip before them
MAX_WORDS = 30        # run-on sentences are split into pieces of this size

# lecture name: (label file, slide deck)
LECTURES = {
    "ml_for_health": ("ground_truth_ML_for_health_MIT", "ML_for_health_care_MIT"),
    "cities_decarbonization": ("ground_truth_cities_and_decarbonization", "cities&decarbonization"),
    "cities_climate": ("ground_truth_climate_and_cities", "cities&climate"),
    "climate_policy": ("ground_truth_climate_science_policy_MIT2", "climate_science_policy_MIT"),
    "cognitive_robotics": ("ground_truth_cognitive_robotics_MIT", "cognitive_robotics_MIT"),
    "computer_vision": ("ground_truth_computer_vision_2_2", "computer_vision_2_2_geiger"),
    "breakthrough_products": ("ground_truth_creating_breakthrough_products_MIT", "creating_breakthrough_products"),
    "cryptocurrency": ("ground_truth_cryptocurrency_MIT", "cryptocurrency"),
    "deep_learning": ("ground_truth_deeplearning", "deeplearning_goodfellow"),
    "image_processing": ("ground_truth_image_processing", "image_processing"),
    "numerics": ("ground_truth_numerics", "numerics"),
    "phonetics": ("ground_truth_phonetics", "phonetics"),
    "physics": ("ground_truth_physics", "physics_intro_02"),
    "psychology": ("ground_truth_psychology", "psychology"),
    "reinforcement_learning": ("ground_truth_reinforcement_learning", "reinforcement_learning"),
    "sensory_systems": ("ground_truth_sensory_systems", "sensory_systems"),
    "short_range": ("ground_truth_short_range", "short_range_mit"),
    "solar_resource": ("ground_truth_solar_resource", "solar_resource"),
    "game_design": ("ground_truth_team_dynamics_game_design_MIT", "team_dynamics_game_design_mit"),
    "theory_of_computation": ("ground_truth_theory_of_computation", "theory_of_computation"),
}


def read_sentences(label_file):
    """Return (start, end, slide, text) for each sentence. slide = 0 means none on screen."""
    table = pd.read_excel(label_file)
    time_column = "Time" if "Time" in table.columns else "Key"
    rows, start = [], 0.0
    for end, slide, text in zip(table[time_column], table.Slidenumber, table.Value):
        words = str(text).split() if isinstance(text, str) else []
        pieces = [words[i:i + MAX_WORDS] for i in range(0, len(words), MAX_WORDS)]
        if len(pieces) > 1 and len(pieces[-1]) < 6:          # avoid a tiny last piece
            tail = pieces.pop()
            pieces[-1] += tail
        spoken = 0
        for piece in pieces:                                  # share the time out by word count
            a = start + (end - start) * spoken / len(words)
            spoken += len(piece)
            b = start + (end - start) * spoken / len(words)
            rows.append((a, b, max(int(slide), 0), " ".join(piece)))
        start = float(end)
    return rows


def cut_into_clips(rows):
    """Start a new clip when the slide changes or the clip gets too long."""
    clips = []
    for start, end, slide, text in rows:
        last = clips[-1] if clips else None
        if last is None or slide != last["slide"] or end - last["start"] > MAX_SECONDS:
            clips.append({"start": start, "end": end, "slide": slide, "sentences": [text]})
        else:
            last["sentences"].append(text)
            last["end"] = end
    joined = []
    for clip in clips:
        if joined and clip["end"] - clip["start"] < MIN_SECONDS:
            joined[-1]["sentences"] += clip["sentences"]
            joined[-1]["end"] = clip["end"]
        else:
            joined.append(clip)
    return joined


def slide_lines(page):
    """The distinct lines of text on a slide, skipping page numbers and stray symbols."""
    lines = []
    for line in page.get_text().splitlines():
        line = " ".join(line.split())
        if sum(ch.isalpha() for ch in line) >= 3 and line not in lines:
            lines.append(line)
    return lines


def drop_footers(deck):
    """Remove lines that repeat on more than a fifth of the slides (footers, course names)."""
    seen = Counter(line for lines in deck.values() for line in lines)
    limit = max(3, len(deck) / 5)
    return {name: [x for x in lines if seen[x] <= limit][:20] for name, lines in deck.items()}


def main(source):
    source, out = Path(source) / "data", Path("data")
    (out / "slides").mkdir(parents=True, exist_ok=True)
    clips, slides = [], {}
    for lecture, (labels, deck) in LECTURES.items():
        rows = read_sentences(source / "ground_truth_files" / f"{labels}.xlsx")
        for clip in cut_into_clips(rows):
            slide = f"{lecture}/{clip['slide']}" if clip["slide"] else None
            clips.append({"id": len(clips), "lecture": lecture, "start": round(clip["start"], 1),
                          "end": round(clip["end"], 1), "slide": slide, "sentences": clip["sentences"]})
        used = {c["slide"] for c in clips if c["lecture"] == lecture and c["slide"]}
        deck_lines = {}
        for number, page in enumerate(pymupdf.open(source / "lectures" / f"{deck}.pdf"), start=1):
            name = f"{lecture}/{number}"
            if name in used:
                deck_lines[name] = slide_lines(page)
                zoom = 640 / page.rect.width
                picture = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
                (out / "slides" / lecture).mkdir(exist_ok=True)
                picture.save(out / "slides" / f"{name}.jpg", jpg_quality=80)
        slides.update(drop_footers(deck_lines))
    json.dump(clips, open(out / "clips.json", "w"), indent=0)
    json.dump(slides, open(out / "slides.json", "w"), indent=0)
    hours = sum(c["end"] - c["start"] for c in clips) / 3600
    print(f"{len(LECTURES)} lectures, {hours:.1f} hours, {len(clips)} clips, {len(slides)} slides")
    print(f"clips with no slide on screen: {sum(c['slide'] is None for c in clips)}")


if __name__ == "__main__":
    main(sys.argv[1])
