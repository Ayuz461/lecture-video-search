"""Step 2. Turn text and pictures into vectors with two pretrained models.

E5-small (384 numbers per text)  : speech, slide lines and questions
CLIP ViT-B/32 (512 numbers)      : slide pictures, and questions again so that a
                                   question can be compared with a picture

Both models are frozen: their weights never change. Training happens in step 3.

Run: python embed.py      writes data/embeddings.npz (about 13 minutes on two CPU cores)
"""
import json
import random
import urllib.request
from pathlib import Path

import numpy as np

E5_URL = "https://raw.githubusercontent.com/vespa-engine/sample-apps/master/examples/model-exporting/model/"
MODELS = Path("models")


class TextEncoder:
    """E5-small. The model expects 'query: ' or 'passage: ' in front of every text."""

    def __init__(self):
        import onnxruntime
        from tokenizers import Tokenizer
        MODELS.mkdir(exist_ok=True)
        for name in ("e5-small-v2-int8.onnx", "tokenizer.json"):
            if not (MODELS / name).exists():
                urllib.request.urlretrieve(E5_URL + name, MODELS / name)
        self.model = onnxruntime.InferenceSession(str(MODELS / "e5-small-v2-int8.onnx"))
        self.tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.tokenizer.enable_truncation(256)
        self.tokenizer.enable_padding()

    def __call__(self, texts, kind):
        texts = [f"{kind}: {t}" for t in texts]
        order = np.argsort([len(t) for t in texts])           # similar lengths together = faster
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i in range(0, len(texts), 64):
            batch = order[i:i + 64]
            tokens = self.tokenizer.encode_batch([texts[j] for j in batch])
            ids = np.array([t.ids for t in tokens])
            mask = np.array([t.attention_mask for t in tokens])
            hidden = self.model.run(["last_hidden_state"], {
                "input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            out[batch] = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class ClipEncoder:
    """OpenCLIP ViT-B/32, which puts pictures and short texts in the same space."""

    def __init__(self):
        import open_clip
        local = MODELS / "vit_b_32-quickgelu-laion400m_e32.pt"
        weights = str(local) if local.exists() else "laion400m_e32"
        self.model, _, self.prepare = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained=weights)
        self.tokenize = open_clip.get_tokenizer("ViT-B-32-quickgelu")
        self.model.eval()

    def pictures(self, paths):
        import torch
        from PIL import Image, ImageOps
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), 32):
                batch = []
                for path in paths[i:i + 32]:                  # pad to a square so nothing is cropped
                    image = Image.open(path).convert("RGB")
                    side = max(image.size)
                    batch.append(self.prepare(ImageOps.pad(image, (side, side), color="white")))
                out.append(self.model.encode_image(torch.stack(batch)).numpy())
        out = np.concatenate(out)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def texts(self, texts):
        import torch
        with torch.no_grad():
            out = self.model.encode_text(self.tokenize(texts)).numpy()
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def hide_sentences(clips, lectures, per_clip=4, seed=0):
    """Training examples: (clip, one hidden sentence, the clip's text without that sentence)."""
    rng, examples = random.Random(seed), []
    for clip in clips:
        sentences = clip["sentences"]
        long_enough = [i for i, s in enumerate(sentences) if len(s.split()) >= 7]
        if clip["lecture"] in lectures and len(sentences) > 1:
            for i in rng.sample(long_enough, min(per_clip, len(long_enough))):
                rest = " ".join(s for j, s in enumerate(sentences) if j != i)
                examples.append((clip["id"], sentences[i], rest))
    return zip(*examples)


def main():
    clips, slides, questions, split = (
        json.load(open(f"data/{name}.json")) for name in ("clips", "slides", "questions", "split"))
    names = list(slides)
    asked = [q["question"] for q in questions]
    hidden_clip, hidden_sentence, hidden_rest = hide_sentences(clips, split["train"])

    e5, clip = TextEncoder(), ClipEncoder()
    arrays = {
        "speech": e5([" ".join(c["sentences"]) for c in clips], "passage"),
        "line": e5([x for name in names for x in slides[name]], "passage"),
        "line_slide": np.repeat(np.arange(len(names)), [len(slides[n]) for n in names]),
        "picture": clip.pictures([f"data/slides/{n}.jpg" for n in names]),
        "clip_slide": np.array([names.index(c["slide"]) if c["slide"] else -1 for c in clips]),
        "question": e5(asked, "query"),
        "question_picture": clip.texts(asked),
        "hidden_clip": np.array(hidden_clip),
        "hidden_sentence": e5(hidden_sentence, "query"),
        "hidden_rest": e5(hidden_rest, "passage"),
    }
    np.savez_compressed("data/embeddings.npz", **{
        k: v.astype(np.float16) if v.dtype == np.float32 else v for k, v in arrays.items()})
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
