# Multimodal Lecture Video Search

Ask a question in plain words and get the exact moment in 21 hours of lecture video that answers it, with the slide that was on screen.

![Two real searches: a reworded question about shared keys and a search for a photo of red jelly. In both, the right clip comes first.](docs/images/demo.png)

- **Searches 2,075 clips from 20 university lectures**, using what was said, what was written on the slide and what the slide looks like.
- **Puts a right clip in the top 5 for 73% of unseen test questions**, against 64% for keyword search and 63% for embeddings alone.
- **Tests a graph of linked clips and attention over slides**, and finds that neither improves the results on this test set.

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Does every part help?](#does-every-part-help) · [Test questions](#test-questions) · [Run it](#run-it) · [Limits and next steps](#limits-and-next-steps)

## Results

![Bar chart of Recall@5. Keywords only 63.9%, meaning only 63.0%, simple hybrid 73.6%, full system 73.3%.](docs/images/results.png)

All numbers come from 467 test questions about 7 lectures that were never used in training, averaged over three question types.

| System | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| Keywords only (BM25) | 41.6% | 63.9% | 69.3% | 0.519 |
| Meaning only (E5 embeddings) | 38.8% | 63.0% | 73.1% | 0.503 |
| Simple hybrid (E5 + BM25, learned weights) | 53.9% | 73.6% | 79.2% | 0.627 |
| Full system (adds attention, graph and CLIP pictures) | 52.6% | 73.3% | 81.0% | 0.620 |

**Recall@5** is how often a right clip is among the first five results. **MRR** gives 1 point when a right clip comes first, 1/2 when it comes second, 1/3 when it comes third, and so on.

### Results by type of question

![Recall@5 for three kinds of question. Keyword search falls from 87.2% to 24.5% when questions are reworded.](docs/images/question_types.png)

- **The lecturer's own words:** every system does well.
- **Reworded:** keyword search falls to 24.5%, because the question and the clip share few words. Embeddings compare meaning, so they hold up better. This is still the hardest type.
- **What was on screen:** words on the slide help most, so embeddings of the speech alone do worst.

## How it works

![Pipeline. Lectures are cut into clips, turned into vectors and encoded once. For each question, meaning, picture and keyword signals go into a ranker, which returns the top five clips.](docs/images/pipeline.png)

### 1. Cut the lectures into clips (`prepare.py`)

A new clip starts when the slide changes or after 45 seconds. Each clip keeps its transcript, its start and end times, and its slide. This gives 2,075 clips and 634 slides. 557 clips have no slide, because none was visible in the video.

### 2. Turn text and pictures into vectors (`embed.py`)

Two pretrained models do this, and neither is changed during training:

- **E5-small** turns speech, slide lines and questions into 384 numbers each. Texts with similar meaning get similar numbers.
- **CLIP ViT-B/32** puts pictures and short texts in one shared space, so a question can be compared with a slide picture.

### 3. Encode each clip (`model.py`)

**Attention over the slide.** A slide often stays up for several clips, and each clip talks about a different part of it. The speech vector $x_i$ is compared with every line $\ell_{ij}$ on its slide, and the lines that match best are added to it:

```math
a_{ij} = \mathrm{softmax}_j\left(\beta \; x_i \cdot \ell_{ij}\right)
\qquad
x_i \leftarrow \mathrm{norm}\left(x_i + g \cdot \mathrm{norm}\left(\sum_j a_{ij}\, \ell_{ij}\right)\right)
```

Both vectors first have a learned average subtracted. Without this step, clips with slides drift towards the middle of the space and look close to every question.

**Graph layer.** Each clip then takes in the average of its linked clips, with one learned weight for each kind of link:

```math
x_i \leftarrow \mathrm{norm}\left(x_i + \sum_{r} w_r \cdot \mathrm{average}_{k \in N_r(i)}\, x_k\right)
```

| Link | Connects a clip to | Links per clip | Learned weight |
|---|---|---|---|
| `next` | the clip before and after it | 2.0 | 0.35 |
| `slide` | other clips spoken over the same slide | 2.4 | 0.31 |
| `terms` | clips in any lecture that share an important term | 14.2 | 0.35 |

The encoder has only 774 trained numbers. A larger attention layer with about 49,000 did worse on validation: with 1,106 training clips, there is too little data for it.

### 4. Train without labels (`train.py`)

Nobody labelled these lectures, so the encoder learns from a game: hide one sentence of a clip, then find the clip it came from among all the training clips. With $q$ as the hidden sentence and $x_+$ as its clip, the contrastive loss is:

```math
L = -\log \frac{\exp(\tau \; q \cdot x_+)}{\sum_k \exp(\tau \; q \cdot x_k)}
```

There are 3,899 hidden sentences, all from the 10 training lectures. Training took 46 seconds on two CPU cores.

### 5. Combine the signals (`model.py`)

Each question gives every clip three scores. Each score is measured in standard deviations above the average clip, so that they are on the same scale, and a small ranker adds them up:

```math
\text{score} = 1.90 \cdot \text{meaning} + 0.28 \cdot \text{picture} + 0.44 \cdot \text{keywords}
```

The three weights are learned with softmax regression on 159 validation questions. Keywords use BM25, which counts shared words and gives rare words more credit.

### 6. Write an answer, if you want one (`ask.py`)

The best five clips, with the clips around them, can be sent to Llama 3 running locally in Ollama. The model cites passages by number, and the code turns those numbers into lecture times. Times therefore always come from the data.

## Does every part help?

![Interval plot. The full system clearly beats keywords only and meaning only. Removing the graph, slide pictures or slide attention makes no clear difference.](docs/images/ablation.png)

**What helps:** combining keywords with meaning. The full system gains 9.4 points over keywords alone (95% interval 5.2 to 13.7) and 10.4 over embeddings alone (6.1 to 14.7).

**What does not:** the graph, the slide pictures and the slide attention. A simple hybrid of E5 and BM25 does just as well as the full system (difference -0.3 points, interval -3.4 to +2.8). For real use, the simple hybrid would be the better choice.

**Why the graph did not help:**

1. Every test question is answered by a single clip or slide, so neighbouring clips bring no new information.
2. Many of the links are noise. Terms were picked by TF-IDF, so filler words like "gonna" and "introduction" connect lectures that have nothing in common.

The intervals come from a bootstrap: the test questions are redrawn 10,000 times, and the middle 95% of the results is kept.

### What the attention looks at

![Heatmap of attention from seven clips to the lines of one slide. Most clips look at the opening line, and the last one looks at the final bullet.](docs/images/attention.png)

The attention behaves sensibly. At 20:55, for example, the lecturer talks about how animals prefer immediate rewards, and the weight on that bullet goes up. It still does not improve the search, most likely because keyword search already covers the words on the slide.

## Test questions

| Type | Example | Validation | Test |
|---|---|---|---|
| Same words as the lecturer | "Why does the picture behind a pinhole come out upside down?" | 67 | 196 |
| Reworded | "Why is the picture flipped on the wall of the box?" | 67 | 196 |
| What was on screen | "the photo of a bowl of red jelly" | 25 | 75 |

- **Split by lecture:** 10 lectures for training, 3 for validation and 7 for testing, so no test lecture is seen in training.
- **Picked at random:** clips and slides were sampled first, and a question was then written for each one.
- **Reworded on purpose:** 59% of the content words in the first type also appear in the clip that answers it. In the reworded type, only 17% do.

**The questions were written by an AI model.** Run `python check_questions.py` to read them next to their clips and mark any bad ones.

## Run it

You need Python 3.10 or newer. The clips, vectors and trained model are already in `data/`.

```bash
pip install -r requirements.txt

python train.py                  # trains the encoder and the ranker
python evaluate.py               # results on the validation questions
python evaluate.py test          # results on the test questions

python ask.py --no-llm "Why does the picture in a pinhole camera come out upside down?"
```

The first search downloads about 640 MB of pretrained models.

**For written answers,** install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and leave out `--no-llm`.

**To rebuild everything from the original dataset:**

```bash
git clone https://github.com/andererka/MaViLS
python prepare.py MaViLS         # clips, slide text and slide pictures
python embed.py                  # vectors, took 13 minutes on two CPU cores
```

**To redraw the charts:** `pip install matplotlib`, then `python docs/make_figures.py`.

### Files

| File | What it does |
|---|---|
| `prepare.py` | Cuts the lectures into clips |
| `embed.py` | Turns text and pictures into vectors, and creates the hidden-sentence examples |
| `data.py` | Loads the data, and holds BM25 and the metrics |
| `model.py` | The graph, the clip encoder and the ranker |
| `train.py` | Trains the encoder and the ranker |
| `evaluate.py` | Compares all systems and computes the intervals |
| `ask.py` | Answers a question from the command line |
| `check_questions.py` | Shows test questions next to their clips for checking by hand |

## Limits and next steps

**Limits**

- **AI-written questions.** The model that wrote them could see the clip or slide. Real questions may be harder or vaguer.
- **Strict scoring.** For spoken questions only one clip counts as right, even if the next clip also answers it.
- **Slides come from the lecture PDFs.** With raw video, the text would have to be read from the frames.
- **Written answers are untested.** Only the search has been evaluated.
- **It still misses things.** "The antique world map" returns emission maps from a climate lecture, and "Are wind and solar cheaper than they used to be?" finds the solar lecture but not the clip about costs.

**Next steps**

1. Write questions whose answer is spread over several clips. That is where a graph should matter.
2. Replace the TF-IDF terms with real concepts, so that the links between lectures mean something.
3. Fine-tune the text model on questions, since reworded ones are the weakest type at 47%.

## Data and credits

- **Lectures:** [MaViLS](https://github.com/andererka/MaViLS) by Anderer, Reich and Wölfel (Interspeech 2024), which matches each spoken sentence of 20 lectures to its slide. The lectures belong to their authors. Most are from MIT OpenCourseWare (CC BY-NC-SA). The transcripts and slide text in `data/` are included for non-commercial study.
- **Models:** E5-small by Microsoft, and CLIP weights by OpenCLIP.

This project was built with AI assistance.
