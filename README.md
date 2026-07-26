# Ciel — One-shot Image Recognition

Ciel is a Siamese neural network for **one-shot face verification**. Given a single reference identity, it decides whether a new webcam frame matches that person.

The implementation follows Koch, Zemel & Salakhutdinov’s [*Siamese Neural Networks for One-shot Image Recognition*](https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf) and is packaged as the Jupyter notebook `Ciel.ipynb`.

## How it works

Two twin CNN branches share weights and embed 100×100 RGB images into a 4096-dimensional vector. An L1 distance layer compares the embeddings, and a sigmoid head outputs a similarity score in `[0, 1]`.

| Score | Meaning |
| --- | --- |
| closer to **1** | same identity (positive pair) |
| closer to **0** | different identity (negative pair) |

Training uses labeled pairs:

- **Anchor + positive** → label `1` (same person)
- **Anchor + negative** → label `0` (different person)

Negatives come from the [Labeled Faces in the Wild (LFW)](http://vis-www.cs.umass.edu/lfw/) dataset. Anchors and positives are captured from a local webcam and optionally augmented (brightness, contrast, flip, JPEG quality, saturation).

## Project layout

```
.
├── Ciel.ipynb              # End-to-end notebook (data → train → verify)
├── siamesemodel.h5         # Saved Keras weights (Git LFS)
├── data/
│   ├── positive/           # Same-identity samples
│   ├── negative/           # LFW faces (different identities)
│   └── anchor/             # Created by the notebook during capture
├── application_data/
│   ├── input_img/          # Live frame under test (`input_image.jpg`)
│   ├── verification_img/   # Reference gallery for the enrolled identity
│   └── backup/             # Extra captured frames
└── training_checkpoints/   # TensorFlow training checkpoints
```

Large binaries (`.h5`, `.jpg`, checkpoint data) are tracked with **Git LFS**.

## Requirements

- Python 3 with Jupyter / IPython
- A webcam (for collection and live verification)
- GPU recommended for training

Install the notebook dependencies:

```bash
pip install tensorflow-gpu==2.4.1 opencv-python matplotlib
```

> `tensorflow-gpu==2.4.1` is what the notebook pins. On newer stacks you can swap in a compatible TensorFlow 2.x build (`pip install tensorflow opencv-python matplotlib`) and adjust CUDA/cuDNN accordingly.

## Quick start

1. **Clone and pull LFS assets**

   ```bash
   git clone https://github.com/SenjoNanaya/One-shot-Image-Recognition.git
   cd One-shot-Image-Recognition
   git lfs pull
   ```

2. **Open the notebook**

   ```bash
   jupyter notebook Ciel.ipynb
   ```

3. **Prepare data**
   - Place an extracted LFW tree in `lfw/`, then run the cell that moves images into `data/negative/`.
   - Run the webcam capture cell: press **`a`** for anchors, **`p`** for positives, **`q`** to quit.
   - Optionally run the augmentation cells to expand the anchor/positive sets.

4. **Train**
   - Build the `tf.data` pipelines, create the Siamese model (`make_siamese_model`), then call `train(...)` (default **50** epochs, Adam `1e-4`, binary cross-entropy).
   - Checkpoints are written under `training_checkpoints/`; the notebook also saves a `.h5` model.

5. **Verify in real time**
   - Put known-good frames of the enrolled person in `application_data/verification_img/`.
   - Load the saved model with the custom `L1Dist` layer.
   - Run the OpenCV loop: press **`v`** to capture `input_image.jpg` and run verification, **`q`** to quit.

   Verification treats a prediction as positive when it exceeds `detection_threshold`, then checks that the fraction of gallery matches exceeds `verification_threshold` (both default to `0.5` in the notebook).

## Model architecture

Embedding CNN (shared twin):

1. Conv2D 64×(10×10) → MaxPool  
2. Conv2D 128×(7×7) → MaxPool  
3. Conv2D 128×(4×4) → MaxPool  
4. Conv2D 256×(4×4) → Flatten → Dense 4096 (sigmoid)

Siamese head:

- `L1Dist(|emb_input − emb_validation|)` → Dense 1 (sigmoid)

Images are resized to **100×100** and scaled to `[0, 1]` before inference.

## Evaluation

After training, the notebook scores a held-out batch with Keras **Precision** and **Recall**, and plots sample anchor / validation pairs for visual inspection.

## Notes

- Webcam crops use a fixed 250×250 ROI (`frame[120:120+250, 200:200+250, :]`); tweak this if your camera framing differs.
- Dataset path globs in the notebook use Windows-style `\` separators — change them to `/` or `os.path.join` on Linux/macOS if file listing fails.
- Directory-creation cells assume `data/positive`, `data/negative`, and `data/anchor` do not already exist; skip or guard them if the folders are present.

## Reference

> Gregory Koch, Richard Zemel, Ruslan Salakhutdinov.  
> *Siamese Neural Networks for One-shot Image Recognition.*  
> ICML Deep Learning Workshop, 2015.
