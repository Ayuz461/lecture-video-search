"""Draw the charts in the README from the saved test results and the trained model.

Run from the project folder, after train.py and evaluate.py test:
    pip install matplotlib
    python docs/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Shape
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).parent.parent))
from data import load                                          # noqa: E402
from model import ClipEncoder, clip_inputs                     # noqa: E402

OUT = Path(__file__).parent / "images"
BLUE, GRAY, INK, SOFT, LINE = "#257de0", "#b4bac1", "#191919", "#666666", "#e4e6e8"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12,
                     "text.color": INK, "axes.edgecolor": LINE, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

SYSTEMS = [("Keywords only (BM25)", "Keywords only (BM25)", GRAY),
           ("Meaning only (E5)", "Meaning only (E5)", GRAY),
           ("Simple hybrid (E5 + BM25)", "Simple hybrid (E5 + BM25)", BLUE),
           ("Full system", "Full system", BLUE)]


def heading(figure, title, subtitle, left=0.02, top=0.97):
    height = figure.get_figheight()
    figure.text(left, top, title, fontsize=16, fontweight="semibold", va="top")
    figure.text(left, top - 0.36 / height, subtitle, fontsize=11.5, color=SOFT, va="top", linespacing=1.45)


def bars(axis, values, colors, thickness=0.5, radius=4):
    """Horizontal bars, square at the baseline and slightly rounded at the end."""
    axis.set_xlim(0, 100)
    axis.set_ylim(len(values) - 0.5, -0.5)
    axis.figure.canvas.draw()
    box = axis.get_window_extent()
    rx, ry = radius * 100 / box.width * 2, radius * len(values) / box.height * 2
    for row, (value, color) in enumerate(zip(values, colors)):
        low, high = row - thickness / 2, row + thickness / 2
        points = [(0, low), (value - rx, low), (value, low), (value, low + ry), (value, high - ry),
                  (value, high), (value - rx, high), (0, high), (0, low)]
        codes = [Shape.MOVETO, Shape.LINETO, Shape.CURVE3, Shape.CURVE3, Shape.LINETO,
                 Shape.CURVE3, Shape.CURVE3, Shape.LINETO, Shape.CLOSEPOLY]
        axis.add_patch(PathPatch(Shape(points, codes), facecolor=color, linewidth=0))
        axis.text(value + 1.5, row, f"{value:.1f}%", va="center", fontsize=12, fontweight="medium")
    axis.set_xticks([])
    axis.spines["bottom"].set_visible(False)
    axis.tick_params(length=0)
    plt.setp(axis.get_yticklabels(), va="center")


def main_result(results):
    figure = plt.figure(figsize=(10, 3.75))
    heading(figure, "Combining keywords with meaning finds the right moment more often",
            "Recall@5: how often a right clip is in the top 5 of 2,075. 467 unseen test questions, "
            "averaged over three question types.\nBlue systems combine both signals.")
    axis = figure.add_axes([0.29, 0.03, 0.66, 0.68])
    bars(axis, [100 * results[key]["average"]["R@5"] for key, _, _ in SYSTEMS], [c for _, _, c in SYSTEMS])
    axis.set_yticks(range(4), [name for _, name, _ in SYSTEMS])
    figure.savefig(OUT / "results.png")


def by_question_type(results):
    kinds = [("same words", "The lecturer's own words", '"Why does the picture behind a\npinhole come out upside down?"'),
             ("reworded", "Reworded", '"Why is the picture flipped\non the wall of the box?"'),
             ("on screen", "What was on screen", '"the photo of a bowl of red jelly"')]
    figure = plt.figure(figsize=(10, 4.6))
    heading(figure, "Keyword search breaks down when the words change",
            "Recall@5 for each kind of test question, with one example of each. Blue systems combine keywords and meaning.")
    for i, (kind, title, example) in enumerate(kinds):
        axis = figure.add_axes([0.255 + i * 0.25, 0.03, 0.19, 0.55])
        bars(axis, [100 * results[key][kind]["R@5"] for key, _, _ in SYSTEMS], [c for _, _, c in SYSTEMS])
        axis.set_yticks(range(4), [name for _, name, _ in SYSTEMS] if i == 0 else [""] * 4)
        figure.text(0.255 + i * 0.25, 0.765, title, fontsize=12, fontweight="semibold", va="top")
        figure.text(0.255 + i * 0.25, 0.705, example, fontsize=9.5, color=SOFT, va="top", linespacing=1.4)
    figure.savefig(OUT / "question_types.png")


def ablation(results):
    groups = [("Against simpler systems", [
                  ("Keywords only (BM25)", "Keywords only (BM25)"),
                  ("Meaning only (E5)", "Meaning only (E5)"),
                  ("Simple hybrid (E5 + BM25)", "Simple hybrid (E5 + BM25)")]),
              ("Against itself, minus one part", [
                  ("without keywords (BM25)", "No keywords"),
                  ("without training the encoder", "No encoder training"),
                  ("without slide pictures (CLIP)", "No slide pictures (CLIP)"),
                  ("without the graph", "No graph"),
                  ("without slide attention", "No slide attention")])]
    figure = plt.figure(figsize=(10, 6.1))
    heading(figure, "Keywords plus meaning carry the gain. The graph, pictures and attention do not.",
            "How many points of Recall@5 the full system gains over each alternative, with 95% bootstrap intervals.\n"
            "Blue: the interval is clear of zero. Gray: it could be luck.")
    axis = figure.add_axes([0.29, 0.1, 0.66, 0.7])
    y, ticks = 0, []
    for title, rows in groups:
        axis.text(-0.409, y, title, transform=axis.get_yaxis_transform(), fontsize=11.5, fontweight="semibold", va="center")
        y += 1
        for key, name in rows:
            gap, low, high = (100 * v for v in results[key]["gap R@5"])
            color = BLUE if low > 0 or high < 0 else GRAY
            axis.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
            axis.plot(gap, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            axis.text(high + 0.5, y, f"{gap:+.1f}".replace("-", "\N{MINUS SIGN}"), va="center", fontsize=12, fontweight="medium",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ticks.append((y, name))
            y += 1
        y += 0.5
    axis.axvline(0, color=SOFT, linewidth=1, zorder=1)
    axis.set_ylim(y - 0.6, -0.6)
    axis.set_xlim(-5, 17)
    axis.set_xticks([-5, 0, 5, 10, 15], ["\N{MINUS SIGN}5", "0", "+5", "+10", "+15"])
    axis.set_xlabel("points of Recall@5", color=SOFT, fontsize=11)
    axis.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    axis.grid(axis="x", color=LINE, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.spines["left"].set_visible(False)
    plt.setp(axis.get_yticklabels(), va="center")
    figure.savefig(OUT / "ablation.png")


def attention(slide="reinforcement_learning/13"):
    clips, slides, _, _, vectors = load()
    encoder = ClipEncoder(torch.zeros(384), torch.zeros(384))
    encoder.load_state_dict(torch.load("data/model.pt")["encoder"])
    ids = [c["id"] for c in clips if c["slide"] == slide]
    lines, real = (x[ids] for x in clip_inputs(vectors))
    with torch.no_grad():
        speech = normalize(torch.tensor(vectors["speech"][ids]) - encoder.speech_centre, dim=1)
        weights = encoder.attention(speech, normalize(lines - encoder.line_centre, dim=2), real).numpy().T
    text = [t.replace("\ufb01", "fi").replace("\ufb02", "fl") for t in slides[slide]]
    weights = 100 * weights[:len(text)]

    figure = plt.figure(figsize=(10, 6.3))
    heading(figure, "Which line of the slide is the lecturer talking about?",
            "Attention weights for seven clips in a row, all spoken over one slide on discounting rewards. Most clips look at the\n"
            "opening line, and the last one looks at the final bullet. The strongest line of each clip is labelled.")
    axis = figure.add_axes([0.485, 0.13, 0.41, 0.65])
    image = axis.imshow(weights, cmap=BLUES, vmin=0, vmax=40, aspect="auto")
    axis.set_xticks(np.arange(-0.5, len(ids)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(text)), minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    for column in range(len(ids)):
        row = int(weights[:, column].argmax())
        axis.text(column, row, f"{weights[row, column]:.0f}%", ha="center", va="center", fontsize=11, fontweight="medium",
                  color="white" if weights[row, column] > 22 else INK)
    axis.set_xticks(range(len(ids)), [f"{int(clips[i]['start']) // 60}:{int(clips[i]['start']) % 60:02d}" for i in ids])
    axis.set_yticks(range(len(text)), text, fontsize=10.2)
    axis.set_xlabel("start of the clip in the lecture", color=SOFT, fontsize=11)
    axis.tick_params(which="both", length=0)
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)
    bar = figure.colorbar(image, cax=figure.add_axes([0.92, 0.13, 0.014, 0.65]), ticks=[0, 20, 40])
    bar.ax.set_yticklabels(["0%", "20%", "40%"], color=SOFT, fontsize=10)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    figure.savefig(OUT / "attention.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    test_results = json.load(open("data/results_test.json"))
    main_result(test_results)
    by_question_type(test_results)
    ablation(test_results)
    attention()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))
