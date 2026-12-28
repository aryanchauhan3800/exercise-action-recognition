# Exercise recognition with 28 training videos

Given a short video, predict one of four actions — jumping jack, jump rope, lunge or squat. This project follows the [AI2See challenge](https://github.com/ai2see/action-recognition-challenge) and compares six configurations on the same training folds.

**Start with 24 frames, frozen S3D features and a linear SVM.** This pipeline classified 27 of 28 clips correctly in seven-fold cross-validation. On the same folds, accuracy rose from **57.14%** for the CLIP transformer to **96.43%** for S3D with a linear SVM. Doubling the frame count changed no predictions.

[Download the experiment report (PDF)](Exercise-Recognition-Report.pdf) · [How the experiments led from CLIP to S3D](EXPERIMENTS.md) · [Per-video predictions](results/motion24_validation.csv) · [Original test errors](results/test.csv)

## Results at a glance

| Method | Frames | Training-fold predictions | Accuracy |
|---|---:|---:|---:|
| CLIP with fixed text prompts | 24 | 14/28 | 50.0% |
| CLIP with three temporal segments and a linear SVM | 24 | 13/28 | 46.4% |
| CLIP with a temporal transformer | 24 | 16/28 | 57.1% |
| CLIP with a transformer and cosine similarity to text | 24 | 14/28 | 50.0% |
| **S3D with a linear SVM** | **24** | **27/28** | **96.4%** |
| S3D with a linear SVM | 48 | 27/28 | 96.4% |

**What the test set tells us.** The original CLIP transformer scored 6/12 (50%, macro F1 0.45) on the official test set. Those errors informed the S3D follow-up, which used only the 28 training clips. S3D has no independent test score yet. New recordings would give a better estimate of how it performs on unfamiliar people and settings.

## Predict a single video

Use Python 3.12. From the repository root on macOS or Linux, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python motion.py --video /path/to/short_clip.mp4
```

The trained SVM heads are included. The first run downloads about 32 MB of S3D weights. The command prints one label from `jumping_jack`, `jump_rope`, `lunge` or `squat`. It assumes one action per short clip and always chooses one of the four labels. Only video pixels enter the model.

## Reproduce the experiments

The videos remain in the original repository. The following commands fetch the exact revision used here and keep new results separate from the recorded run.

```bash
git clone https://github.com/ai2see/action-recognition-challenge.git source
git -C source checkout 3f48e947bc1b2e2b2b175b474dce217c419917fc
python motion.py --frames 24 --dataset source/dataset --output rerun
python motion.py --frames 48 --dataset source/dataset --output rerun
python motion.py --video source/dataset/jump_rope/train/v_JumpRope_g02_c01.mp4 --output rerun
```

The last command is a smoke test on a training clip. It prints `jump_rope`. Each SVM run saves fold predictions and fits a final classifier on the full training split.

To reproduce the original four CLIP experiments and their test evaluation, run

```bash
python actions.py --dataset source/dataset --output rerun
python actions.py --video /path/to/short_clip.mp4 --output rerun
```

The CLIP run downloads about 605 MB of weights. Use `--clip-dir PATH` for a local copy of the pinned model revision. Clear `cache/` if you change frame preprocessing. The reference runs used CPU. Small numerical differences across platforms are possible.

## Verify the evidence

Run `python check_results.py` with the Python standard library to audit the committed predictions, fold assignments and test metrics without model downloads. The [experiment notes](EXPERIMENTS.md) explain the split, model settings, decision points and remaining error.
