"""Step 3. Train the encoder and the ranker. Takes about a minute on a CPU.

The encoder learns without any labels: one sentence of a clip is hidden, and the model has to find
the clip that it came from, among all the training clips. The ranker then learns its three weights
from the validation questions. Test lectures are used in neither.

Run: python train.py      writes data/model.pt
"""
import numpy as np
import torch
from torch.nn.functional import cross_entropy, normalize

from data import BM25, clip_text, load, zscore
from model import ClipEncoder, Ranker, build_links, clip_inputs


def train_encoder(clips, slides, split, vectors, steps=200, seed=0, verbose=False, **options):
    """Contrastive training on the hidden-sentence game. options are passed to ClipEncoder."""
    rng = np.random.default_rng(seed)
    train = np.array([c["id"] for c in clips if c["lecture"] in split["train"]])
    position = {clip: i for i, clip in enumerate(train)}

    speech = torch.tensor(vectors["speech"][train])
    lines, real = (x[train] for x in clip_inputs(vectors))
    links = build_links(clips, slides, train)
    train_slides = np.unique(vectors["clip_slide"][train])
    line_centre = vectors["line"][np.isin(vectors["line_slide"], train_slides)].mean(0)
    encoder = ClipEncoder(speech.mean(0), torch.tensor(line_centre), **options)

    examples = {}                                    # clip -> its hidden-sentence examples
    for i, clip in enumerate(vectors["hidden_clip"]):
        examples.setdefault(position[clip], []).append(i)
    rows = torch.tensor(sorted(examples))
    hidden, rest = torch.tensor(vectors["hidden_sentence"]), torch.tensor(vectors["hidden_rest"])

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2e-3, weight_decay=0)
    for step in range(steps):
        pick = torch.tensor([rng.choice(examples[int(r)]) for r in rows])
        holed = speech.clone()
        holed[rows] = rest[pick]                     # these clips have lost one sentence
        clip_vectors = encoder(holed, lines, real, links)
        scores = normalize(hidden[pick], dim=1) @ clip_vectors.T * encoder.temperature.exp()
        loss = cross_entropy(scores, rows)           # the right answer is the clip it was cut from
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if verbose and step % 50 == 0:
            print(f"step {step:3d}  loss {loss.item():.3f}")
    return encoder


def encode_clips(encoder, clips, slides, vectors):
    with torch.no_grad():
        return encoder(torch.tensor(vectors["speech"]), *clip_inputs(vectors),
                       build_links(clips, slides)).numpy()


def signals(texts, text_vectors, picture_vectors, clip_vectors, vectors, keyword_search):
    """The three signals for every question and clip, each on the same scale."""
    meaning = zscore(text_vectors @ clip_vectors.T)
    keywords = zscore(np.array([keyword_search(text) for text in texts]))
    slide = vectors["clip_slide"]
    has_slide = slide >= 0
    picture = np.zeros_like(meaning)                 # clips with no slide keep 0, the average
    picture[:, has_slide] = zscore((picture_vectors @ vectors["picture"].T)[:, slide[has_slide]])
    return np.stack([meaning, picture, keywords], axis=2)


def main():
    clips, slides, questions, split, vectors = load()
    encoder = train_encoder(clips, slides, split, vectors, verbose=True)
    clip_vectors = encode_clips(encoder, clips, slides, vectors)
    keyword_search = BM25([clip_text(c, slides) for c in clips])
    features = signals([q["question"] for q in questions], vectors["question"],
                       vectors["question_picture"], clip_vectors, vectors, keyword_search)
    validation = [i for i, q in enumerate(questions) if q["split"] == "val"]
    ranker = Ranker().fit(features[validation], [questions[i] for i in validation])

    print("trained numbers in the encoder:", sum(p.numel() for p in encoder.parameters()))
    print(f"attention sharpness {encoder.sharpness.exp().item():.1f}, slide weight {encoder.slide_weight.item():.2f}")
    print("link weights:", {k: round(v.item(), 2) for k, v in encoder.link_weight.items()})
    print("ranker weights:", {k: round(float(v), 2) for k, v in zip(Ranker.names, ranker.weights)})
    torch.save({"encoder": encoder.state_dict(), "ranker": ranker.weights.tolist()}, "data/model.pt")


if __name__ == "__main__":
    main()
