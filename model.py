"""The two trained parts: a small clip encoder (attention + graph) and a ranker with three weights."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn.functional import normalize

from data import clip_text

MAX_LINES = 20


# ---------------------------------------------------------------- the graph

def build_links(clips, slides, keep=None):
    """Connect clips in three ways. links[name][i, j] is how much clip i listens to clip j.

    next  : the clip just before and just after, in the same lecture
    slide : other clips spoken over the same slide
    terms : clips in any lecture that share an important term (a small knowledge graph:
            clip -> term -> clip)

    Every row adds up to 1, so links @ vectors is the average of a clip's neighbours.
    keep limits the graph to some clips, so training never sees the test lectures.
    """
    keep = np.arange(len(clips)) if keep is None else np.asarray(keep)
    lecture = np.array([clips[i]["lecture"] for i in keep])
    slide = np.array([clips[i]["slide"] or f"none {i}" for i in keep])

    same_slide = (slide[:, None] == slide[None]).astype(np.float32)
    beside = np.zeros_like(same_slide)
    for i in range(len(keep) - 1):
        if lecture[i] == lecture[i + 1]:
            beside[i, i + 1] = beside[i + 1, i] = 1

    # the six terms with the highest TF-IDF in each clip, ignoring very rare and very common terms
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=40,
                            token_pattern=r"[a-zA-Z][a-zA-Z\-]{3,}", sublinear_tf=True)
    table = tfidf.fit_transform([clip_text(c, slides) for c in clips])[keep].toarray()
    cutoff = -np.sort(-table, axis=1)[:, 5:6]
    table[table < np.maximum(cutoff, 1e-9)] = 0
    shared_terms = (table @ table.T).astype(np.float32)

    links = {"next": beside, "slide": same_slide, "terms": shared_terms}
    for name, matrix in links.items():
        np.fill_diagonal(matrix, 0)
        links[name] = torch.tensor(matrix / np.maximum(matrix.sum(1, keepdims=True), 1e-9))
    return links


# ------------------------------------------------------------- the encoder

def clip_inputs(vectors):
    """The slide lines of every clip, padded to the same length, and a mask that says which are real."""
    slides = len(vectors["picture"])
    lines = np.zeros((slides, MAX_LINES, 384), np.float32)
    real = np.zeros((slides, MAX_LINES), bool)
    filled = np.zeros(slides, int)
    for vector, slide in zip(vectors["line"], vectors["line_slide"]):
        lines[slide, filled[slide]] = vector
        real[slide, filled[slide]] = True
        filled[slide] += 1
    slide = vectors["clip_slide"]                              # -1 when no slide is on screen
    return torch.tensor(lines[slide]), torch.tensor(real[slide] & (slide >= 0)[:, None])


class ClipEncoder(nn.Module):
    """Turns a clip (its speech, its slide and its neighbours) into one vector of 384 numbers."""

    def __init__(self, speech_centre, line_centre, use_slides=True, links=("next", "slide", "terms")):
        super().__init__()
        self.use_slides, self.links = use_slides, links
        self.speech_centre = nn.Parameter(speech_centre)       # starts as the average speech vector
        self.line_centre = nn.Parameter(line_centre)           # starts as the average slide line
        self.sharpness = nn.Parameter(torch.tensor(15.0).log())
        self.slide_weight = nn.Parameter(torch.tensor(0.25))
        self.link_weight = nn.ParameterDict({name: nn.Parameter(torch.tensor(0.1)) for name in links})
        self.temperature = nn.Parameter(torch.tensor(3.5))     # only used by the training loss

    def attention(self, speech, lines, real):
        """Which slide lines is the lecturer talking about? Each row adds up to 1."""
        similarity = (speech[:, None] * lines).sum(2)          # one number per slide line
        return torch.softmax((similarity * self.sharpness.exp()).masked_fill(~real, -1e4), dim=1)

    def forward(self, speech, lines, real, links):
        x = normalize(speech - self.speech_centre, dim=1)
        if self.use_slides:                                    # cross-attention: speech looks at the slide
            lines = normalize(lines - self.line_centre, dim=2)
            weights = self.attention(x, lines, real)
            slide = normalize((weights[:, :, None] * lines).sum(1), dim=1)
            has_slide = real.any(1, keepdim=True)
            x = normalize(x + self.slide_weight * slide * has_slide, dim=1)
        if self.links:                                         # graph layer: add the average neighbour
            x = normalize(x + sum(self.link_weight[name] * (links[name] @ x) for name in self.links), dim=1)
        return x


# -------------------------------------------------------------- the ranker

class Ranker:
    """score = a * meaning + b * picture + c * keywords, with a, b and c learned from questions."""

    names = ("meaning", "picture", "keywords")

    def __init__(self, weights=None):
        self.weights = np.zeros(3) if weights is None else np.asarray(weights)

    def fit(self, features, questions, steps=300, l2=0.01):
        """Softmax regression: raise the chance of the right clip against every other clip."""
        x = torch.tensor(np.asarray(features), dtype=torch.float32)          # question, clip, 3 signals
        right = torch.zeros(x.shape[:2], dtype=torch.bool)
        for i, q in enumerate(questions):
            right[i, q["clips"]] = True
        kinds = [q["type"] for q in questions]                               # each type counts equally
        share = torch.tensor([1 / (kinds.count(k) * len(set(kinds))) for k in kinds])
        weights = torch.zeros(3, requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=0.05)
        for _ in range(steps):
            log_p = torch.log_softmax(x @ weights, dim=1)
            loss = -(share * torch.logsumexp(log_p.masked_fill(~right, -1e9), dim=1)).sum()
            loss = loss + l2 * (weights ** 2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.weights = weights.detach().numpy()
        return self

    def __call__(self, features):
        return np.asarray(features) @ self.weights
