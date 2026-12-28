"""Train, compare and run four CLIP-based action classifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LABELS = ["jumping_jack", "jump_rope", "lunge", "squat"]
ACTIONS = [
    ["doing jumping jacks", "jumping with legs spread and arms overhead"],
    ["jumping rope", "skipping with a jump rope"],
    ["doing forward lunges", "lunging with one leg forward and the back knee lowered"],
    ["doing bodyweight squats", "squatting with both knees bent and feet apart"],
]
FRAMES = 24
METHODS = ["zero_shot", "temporal_svm", "transformer", "cosine_transformer"]
SEED = 42


def sample(path):
    """Uniform midpoint sampling over decoded frames of one short video."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Cannot decode {path}")
    ids = ((np.arange(FRAMES) + 0.5) * len(frames) / FRAMES).astype(int)
    return [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)) for i in ids]


class Encoder:
    def __init__(self, folder, device):
        source = folder or MODEL
        kwargs = {} if folder else {"revision": REVISION}
        self.processor = CLIPProcessor.from_pretrained(source, use_fast=False, **kwargs)
        self.net = CLIPModel.from_pretrained(source, **kwargs).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def text(self):
        prompts = [f"a video of a person {a}" for pair in ACTIONS for a in pair]
        tokens = self.processor(text=prompts, padding=True, return_tensors="pt")
        z = self.net.get_text_features(**tokens.to(self.device))
        z = F.normalize(z).reshape(4, 2, 512).mean(1)
        return F.normalize(z).cpu()

    @torch.inference_mode()
    def video(self, path):
        images = self.processor(images=sample(path), return_tensors="pt")
        z = self.net.get_image_features(**images.to(self.device))
        return F.normalize(z).cpu()


def dataset(root, split, encoder, cache):
    xs, ys, names = [], [], []
    for i, label in enumerate(LABELS):
        files = sorted((root / label / split).glob("*.mp4"))
        if len(files) != (7 if split == "train" else 3):
            raise ValueError(f"Check the official split in {root / label / split}")
        for f in files:
            key = hashlib.sha256(f.read_bytes()).hexdigest()
            dest = cache / f"{REVISION}-{FRAMES}-{key}.npy"
            if not dest.exists():
                print("Encoding", f.name, flush=True)
                np.save(dest, encoder.video(f).numpy())
            xs.append(np.load(dest))
            names.append(f.name)
            ys.append(i)
    return torch.tensor(np.stack(xs)), torch.tensor(ys), names


def segments(x):
    # Keep early, middle and late poses distinct.
    return F.normalize(x.reshape(-1, 3, 8, 512).mean(2).flatten(1))


class Temporal(nn.Module):
    """One attention layer. The cosine variant retains a frozen CLIP skip path."""
    def __init__(self, cosine):
        super().__init__()
        self.cosine = cosine
        self.proj = nn.Linear(512, 64)
        self.pos = nn.Parameter(torch.randn(1, FRAMES, 64) * 0.02)
        self.block = nn.TransformerEncoderLayer(
            64, 2, dim_feedforward=128, dropout=0.2, batch_first=True
        )
        self.head = nn.Linear(64, 512 if cosine else 4)
        if cosine:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x, text):
        h = self.block(self.proj(x) + self.pos).mean(1)
        out = self.head(h)
        if self.cosine:
            z = F.normalize(x.mean(1) + 0.1 * out)
            return z @ text.T / 0.07
        return out


def fit(method, x, y, text):
    torch.manual_seed(SEED)
    state = {"method": method, "text": text.clone(), "labels": LABELS}
    if method == "temporal_svm":
        svm = LinearSVC(C=1.0, dual=True, random_state=SEED)
        svm.fit(segments(x).numpy(), y.numpy())
        state["weight"] = torch.tensor(svm.coef_, dtype=torch.float32)
        state["bias"] = torch.tensor(svm.intercept_, dtype=torch.float32)
    elif method in ("transformer", "cosine_transformer"):
        net = Temporal(method == "cosine_transformer")
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        for _ in range(40):
            opt.zero_grad()
            loss = F.cross_entropy(net(x, text), y)
            loss.backward()
            opt.step()
        state["weights"] = net.state_dict()
    return state


@torch.no_grad()
def predict(state, x):
    method, text = state["method"], state["text"]
    if method == "zero_shot":
        scores = x.mean(1) @ text.T
    elif method == "temporal_svm":
        scores = F.linear(segments(x), state["weight"], state["bias"])
    else:
        net = Temporal(method == "cosine_transformer")
        net.load_state_dict(state["weights"])
        scores = net.eval()(x, text)
    return scores.argmax(1)


def compare(x, y, text, names, output):
    # Each clip gets one out-of-fold prediction per method.
    folds = StratifiedKFold(7, shuffle=True, random_state=SEED)
    predictions = {m: torch.full_like(y, -1) for m in METHODS}
    fold = torch.zeros_like(y)
    for f, (tr, val) in enumerate(folds.split(x, y), 1):
        fold[val] = f
        for m in METHODS:
            state = fit(m, x[tr], y[tr], text)
            predictions[m][val] = predict(state, x[val])
    with (output / "validation.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["file", "fold", "actual", *METHODS])
        for i, name in enumerate(names):
            writer.writerow([name, int(fold[i]), LABELS[y[i]],
                             *[LABELS[p[i]] for p in predictions.values()]])
    counts = {m: int((p == y).sum()) for m, p in predictions.items()}
    # Ties prefer the first, simpler method in METHODS.
    winner = max(counts, key=counts.get)
    print("Validation", counts, "Selected", winner, flush=True)
    return winner, counts


def run(args):
    torch.set_num_threads(4)
    encoder = Encoder(args.clip_dir, args.device)
    out = args.output
    if args.video:
        state = torch.load(out / "classifier.pt", map_location="cpu", weights_only=True)
        prediction = predict(state, encoder.video(args.video)[None])
        print(state["labels"][prediction.item()])
        return

    out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    x, y, names = dataset(args.dataset, "train", encoder, args.cache)
    text = encoder.text().clone()
    torch.set_num_threads(1)
    winner, counts = compare(x, y, text, names, out)
    state = fit(winner, x, y, text)
    torch.save(state, out / "classifier.pt")

    # Test data is first read after selection and final training.
    torch.set_num_threads(4)
    xt, yt, files = dataset(args.dataset, "test", encoder, args.cache)
    torch.set_num_threads(1)
    p = predict(state, xt)
    with (out / "test.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["file", "actual", "predicted"])
        writer.writerows((name, LABELS[a], LABELS[b]) for name, a, b in zip(files, yt, p))
    report = {
        "validation_correct_of_28": counts, "selected": winner,
        "test_correct_of_12": int((p == yt).sum()),
        "macro_f1": float(f1_score(yt, p, average="macro")),
        "labels": LABELS, "confusion_actual_rows": confusion_matrix(yt, p).tolist()
    }
    print(json.dumps(report, indent=2))
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("source/dataset"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--clip-dir", help="Optional local copy of the pinned CLIP revision")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--video", type=Path, help="Classify one clip with saved weights")
    run(parser.parse_args())
