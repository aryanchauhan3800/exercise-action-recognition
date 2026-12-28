"""Follow-up. Frozen video encoder with a linear classifier. Training folders only."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC
from torchvision.models.video import S3D_Weights, s3d

LABELS = ["jumping_jack", "jump_rope", "lunge", "squat"]


@torch.inference_mode()
def encode(path, backbone, preprocess, count):
    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, bgr = reader.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()
    if not frames:
        raise ValueError(f"Cannot decode {path}")
    ids = ((np.arange(count) + 0.5) * len(frames) / count).astype(int)
    video = torch.from_numpy(np.stack([frames[i] for i in ids])).permute(0, 3, 1, 2)
    z = backbone(preprocess(video).unsqueeze(0)).mean(dim=(2, 3, 4))
    return torch.nn.functional.normalize(z)[0].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("source/dataset"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--frames", type=int, choices=[24, 48], default=24)
    args = parser.parse_args()
    torch.set_num_threads(4)
    weights = S3D_Weights.KINETICS400_V1
    model = s3d(weights=weights).features.eval()
    transform = weights.transforms()
    stem = "motion" if args.frames == 48 else "motion24"
    checkpoint = args.output / f"{stem}.npz"
    if args.video:
        x = encode(args.video, model, transform, args.frames)
        with np.load(checkpoint) as head:
            scores = head["weight"] @ x + head["bias"]
        print(LABELS[scores.argmax()])
        return
    args.output.mkdir(parents=True, exist_ok=True)
    names, xs, ys = [], [], []
    for i, label in enumerate(LABELS):
        files = sorted((args.dataset / label / "train").glob("*.mp4"))
        if len(files) != 7:
            raise ValueError(f"Expected seven training clips for {label}")
        for path in files:
            print(path.name, flush=True)
            xs.append(encode(path, model, transform, args.frames))
            ys.append(i)
            names.append(path.name)
    X, y = np.stack(xs), np.asarray(ys)
    folds = list(StratifiedKFold(7, shuffle=True, random_state=42).split(X, y))
    svm = LinearSVC(C=1.0, dual=True, random_state=42)
    pred = cross_val_predict(svm, X, y, cv=folds)
    with (args.output / f"{stem}_validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "fold", "actual", "s3d_svm"])
        for k, (_, val) in enumerate(folds, 1):
            for j in val:
                writer.writerow([names[j], k, LABELS[y[j]], LABELS[pred[j]]])
    print("Correct", int((y == pred).sum()), "/", len(y))
    print(confusion_matrix(y, pred))
    svm.fit(X, y)
    np.savez(checkpoint, weight=svm.coef_, bias=svm.intercept_)


if __name__ == "__main__":
    main()
