# How the experiments led from CLIP to S3D

The central question was where to learn motion. With seven training videos per exercise, could a classifier learn enough from individual images, or would it help to start with a network that had already learned from video?

**The main result** was an increase from **57.14% to 96.43%** on the same seven validation folds. S3D with a linear SVM correctly classified 27 clips, compared with 16 for the CLIP transformer. That is 11 additional correct predictions, or **39.29 percentage points**. The original test score of 6/12 belongs to the CLIP transformer.

## Set up a fair comparison

The [challenge dataset](https://github.com/ai2see/action-recognition-challenge/tree/3f48e947bc1b2e2b2b175b474dce217c419917fc/dataset) has seven training clips and three test clips per class. Each clip gets one prediction. Splitting by frame would put almost identical pictures on both sides of a split.

All six configurations use the same seven stratified folds with seed 42. Each fold reserves one clip per class and leaves 24 clips for fitting. We compare predictions on the four reserved clips and repeat until every training clip has been held out once. The zero-shot baseline needs no fitting. The folds do not guarantee that people or locations are unique across splits.

## 1. Can a pretrained image encoder recognize the actions?

**Why start with CLIP?** With only seven examples per exercise, training a visual encoder from scratch would carry a high risk of overfitting. Frozen CLIP offered two useful capabilities. It could compare frames directly with exercise descriptions before any supervised training, and it could supply the same reusable features to several small classifiers. That made it possible to check whether labels or learned frame order added value.

We sampled 24 evenly spaced frames per video and encoded each with frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). Each frame becomes a normalized 512-dimensional vector. Sharing these vectors across the first four experiments keeps the input constant.

- **Fixed prompts, 14/28.** Average two text descriptions for each exercise and normalize the result. Score each class by average frame similarity. This established how far image and language knowledge alone could go.
- **Temporal SVM, 13/28.** Average frames in three groups of eight and concatenate their vectors. A linear SVM with C = 1 learns from the normalized 1,536 values. This preserved coarse order, but the score fell by one clip. One possible reason is that repetitions can start at different phases.
- **Temporal transformer, 16/28.** Project each frame to 64 dimensions, add learned positions and use one two-head attention block. A linear head classifies the mean output. This let the model learn how to combine frames and gave the highest original score.
- **Cosine transformer, 14/28.** Keep the attention design and learn a correction to the average CLIP embedding. Initialize that correction to zero. Train with cross-entropy over cosine similarities to the four text prototypes, using temperature 0.07. The text-based head did not improve on the learned head in this run.

Both attention models used 40 full-batch AdamW updates, learning rate 0.002, dropout 0.2 and seed 42. The two-clip lead over zero-shot was small. [Compare all four predictions for each clip](results/validation.csv).

## 2. What went wrong on the official test set?

We selected the temporal transformer by validation count, refit on all 28 training videos and evaluated it on the 12 test videos. It got **6/12 correct**. Rows show actual actions and columns show predicted actions.

| Actual / predicted | Jumping jack | Jump rope | Lunge | Squat |
|---|---:|---:|---:|---:|
| Jumping jack | 2 | 1 | 0 | 0 |
| Jump rope | 0 | 0 | 1 | 2 |
| Lunge | 0 | 0 | 1 | 2 |
| Squat | 0 | 0 | 0 | 3 |

The classifier found all three squats, but only three of its seven squat predictions were correct. Two lunges and two jump-rope clips made up the four false positives. It also called one jumping jack a jump-rope exercise. It missed every actual jump-rope clip, calling two squats and one a lunge. The errors raise a question about motion cues, but they cannot establish whether framing, movement or background caused an individual error. This suggested a concrete follow-up question. Would features learned from moving video help separate actions that can look similar in individual frames?

[Inspect the 12 predictions](results/test.csv) · [Review the original metrics](results/metrics.json)

## 3. Transfer motion features from a video model

[Separable 3D CNNs](https://arxiv.org/abs/1712.04851) separate spatial filtering within frames from temporal filtering across frames. The [Torchvision S3D weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.s3d.html) were pretrained on Kinetics-400. This makes it possible to use learned motion features while fitting only a small classifier on the challenge data.

```text
24 ordered RGB frames
    → frozen S3D feature layers
    → average over time, height and width
    → normalize the 1,024-dimensional video vector
    → linear SVM (C = 1)
    → one exercise label
```

We returned to the original training folds for this comparison. The SVM uses the same regularization setting as the CLIP SVM. The encoder, pretraining and pooling all changed, so the gain cannot be attributed to any single one of them.

| Correct predictions by class | Jumping jack | Jump rope | Lunge | Squat |
|---|---:|---:|---:|---:|
| CLIP transformer | 4/7 | 5/7 | 4/7 | 3/7 |
| S3D with 24 frames | 7/7 | 7/7 | 6/7 | 7/7 |
| S3D with 48 frames | 7/7 | 7/7 | 6/7 | 7/7 |

S3D corrected 11 validation errors and kept every previously correct prediction. Both sampling rates classified the same lunge, `v_Lunges_g06_c01.mp4`, as a squat. Doubling the input length gave no improvement here, so [the prediction script](motion.py) defaults to 24 frames.

[24-frame predictions](results/motion24_validation.csv) · [48-frame predictions](results/motion_validation.csv)

## 4. What each approach leaves unresolved

| Configuration | Main limitation |
|---|---|
| Zero-shot CLIP | Averaging frame scores discards their order. The prompt wording also influences the score. |
| CLIP with a temporal SVM | Three fixed segments lose motion within each segment. A video can begin at any point in a repetition. |
| CLIP with a temporal transformer | The attention layer learns from only 24 clips per fold. A two-clip lead over zero-shot may be sensitive to the split or random seed. |
| CLIP with a cosine transformer | The text prototypes constrain the decision boundary. A short description may omit cues such as asymmetric knee motion. |
| S3D with 24 frames | A fixed sample can miss a brief cue. The remaining lunge-to-squat error warrants review across camera angles. |
| S3D with 48 frames | The encoder processes twice as many frames and made exactly the same predictions. Runtime was not benchmarked. |

## 5. How to validate and improve the result

The follow-up is exploratory. We chose S3D after seeing the original test errors, and measured it only on the training folds. A single clip changes validation accuracy by 3.57 percentage points and test accuracy by 8.33 points. The folds separate clips, but may include the same people or backgrounds across splits.

1. **Check generalization first.** Freeze the 24-frame pipeline and evaluate on independently collected recordings with unfamiliar people, backgrounds and camera angles. Report class recall and the confusion matrix, especially for jump rope and lunges.
2. **Test whether motion order helps.** Compare chronological and shuffled frames from the same training clips. Keep the encoder, folds, frame count and classifier settings fixed. This would help separate the value of frame order from other differences between CLIP and S3D.
3. **Investigate the remaining confusion.** Review the misclassified lunge and test whether left-right knee-angle differences help separate lunges from squats. Evaluate any modification on training folds before a fresh final evaluation.

These are proposed checks. The reported results cover the six configurations above.
