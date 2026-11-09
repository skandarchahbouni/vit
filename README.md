# Vision Transformer (ViT) from scratch on CIFAR-10

A small Vision Transformer built step by step in PyTorch: a CIFAR-10 data pipeline, a patch embedding, an encoder-only
transformer, a training loop and a classifier for inference. Everything is written for learning, so each step lives in
its own git branch and has a short notebook that replays its operations on dummy tensors.

![Model architecture](diagrams/model-architecture.png)

## What we built

| Piece | File | What it does |
|---|---|---|
| Data | [data_prep.py](data_prep.py) | `get_dataloaders` downloads CIFAR-10 and returns train / test loaders. Images become `(3, 32, 32)` tensors normalized with the per-channel mean and std of the training set. |
| Model | [model.py](model.py) | `ViT`: patch embedding, a learnable `cls` token, position embeddings, N encoder blocks (LayerNorm -> multi-head attention -> LayerNorm -> feed-forward, each with a residual connection), final LayerNorm, a linear head applied to the `cls` token. |
| Training | [train.py](train.py) | AdamW, cross-entropy loss, a train and a test pass per epoch (loss and accuracy), checkpoints saved to `checkpoints/`. |
| Inference | [inference.py](inference.py) | `predict` returns the class and its probability (softmax). Works on test images or on your own image file. |

### Patch embedding

An image is cut into non-overlapping 4x4 patches, and each patch becomes one vector, like a token in a language model.
`PatchEmbedding` does it with a single `Conv2d` whose kernel and stride both equal the patch size, so every patch is
looked at exactly once.

![Patch embedding](diagrams/patch-embedding.png)

```
(batch, 3, 32, 32) -> conv -> (batch, 64, 8, 8) -> flatten -> (batch, 64, 64) -> transpose -> (batch, 64 patches, 64 emb_dim)
```

A `cls` token is prepended to the 64 patches (sequence length 65), position embeddings are added, and after the encoder
only the `cls` output goes through the classification head.

### Differences with the GPT-2 project

* The attention has **no causal mask**: every patch can look at every other patch.
* The input is a sequence of **patches** (a convolution), not token ids (an embedding table).
* The output is **one prediction per image** (from the `cls` token), not one per position.

Default configuration (`ViTConfig` in [model.py](model.py)): 32x32 RGB images, patch size 4 (64 patches), embedding size
64, 4 heads, 2 layers, feed-forward size 4 x 64, dropout 0.1, 10 classes -> about **108 thousand parameters**.

## Project structure

```
vit/
├── data_prep.py        # DataConfig + get_dataloaders (CIFAR-10)
├── model.py            # ViTConfig, PatchEmbedding, LayerNorm, MultiHeadAttention, FeedForward,
│                       # TransformerEncoderBlock, ViT
├── train.py            # training loop (run_epoch, main) and training config
├── inference.py        # predict + command line classifier
├── data/               # CIFAR-10 is downloaded here on first run
├── notebooks/          # short explanatory notebooks (see below)
│   ├── data_prep.ipynb
│   └── model.ipynb
├── diagrams/
│   ├── model-architecture.png
│   └── patch-embedding.png
├── checkpoints/        # created by train.py (git-ignored)
└── requirements.txt
```

The code is intentionally flat: each `.py` file imports only from the files above it in the table.
`data_prep.py`, `model.py` <- `train.py`, `inference.py`.

## Branches

The project was built one step per branch. Each branch starts from the previous one, so the later the branch, the more
of the project it contains. The current branch, `05-Inference`, has everything.

```
git branch

  01-Preparing-Data
  02-VIT-Skeleton
  03-VIT-Implementation
  04-Training
* 05-Inference
```

| Branch | Adds | Notebook |
|---|---|---|
| `01-Preparing-Data` | CIFAR-10 loading and normalization (`data_prep.py`) | [data_prep.ipynb](notebooks/data_prep.ipynb) |
| `02-VIT-Skeleton` | `ViT` with the full structure and shapes: patch embedding, `cls` token, position embeddings, head. The blocks are still placeholders. | [model.ipynb](notebooks/model.ipynb) |
| `03-VIT-Implementation` | The real `LayerNorm`, `MultiHeadAttention`, `FeedForward` and residual connections | [model.ipynb](notebooks/model.ipynb) |
| `04-Training` | The training loop, loss, accuracy and checkpoints (`train.py`) | none |
| `05-Inference` | Classifying test images or your own image (`inference.py`) | none |

To look at a single step, check out its branch, for example `git checkout 03-VIT-Implementation`.

## The notebooks

Each notebook replays the operations of one step on small dummy tensors, printing every tensor and its shape. They do
not import the project code, so they can be read on their own.

* **data_prep**: the CIFAR-10 tensors, normalization, batching.
* **model**: patch embedding, `cls` token, position embeddings, `LayerNorm`, multi-head attention, feed-forward, the
  residual block, the classification head.

## Usage

Install the dependencies (PyTorch and torchvision are the ones that matter):

```
pip install -r requirements.txt
```

Check the data pipeline and the model shapes:

```
python data_prep.py
python model.py
```

Train (settings are in `TRAIN_CFG` at the top of [train.py](train.py); CIFAR-10 is downloaded on the first run):

```
python train.py
```

Classify images from a checkpoint:

```
python inference.py --checkpoint checkpoints/epoch_005.pt --n 8
python inference.py --checkpoint checkpoints/epoch_005.pt --image my_photo.jpg
```

* `--n`: number of CIFAR-10 test images to classify (default 8). The true label is shown with `ok` / `WRONG`.
* `--image`: classify your own image. It is resized to 32x32, so only the 10 CIFAR-10 classes make sense: airplane,
  automobile, bird, cat, deer, dog, frog, horse, ship, truck.

Without `--checkpoint` the model has random weights and the predictions are random.

## Limitations and ideas

* The model is tiny (2 layers, 64 dimensions) and trained for only 5 epochs by default, so expect modest accuracy.
  ViTs are data hungry and have no built-in notion of locality like CNNs do.
* No data augmentation (random crop, horizontal flip) and no learning rate schedule; both usually help a lot on CIFAR-10.
* Natural next steps: a bigger config (`emb_dim`, `n_layers` in [train.py](train.py)), augmentation, warmup + cosine
  decay, and visualizing the attention maps of the `cls` token.
