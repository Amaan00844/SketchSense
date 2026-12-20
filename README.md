# SketchSense

[Watch the SketchSense demo (MP4)](https://raw.githubusercontent.com/Amaan00844/SketchSense/main/media/sketchsense-demo.mp4) · [Try SketchSense live](https://sketchsense-one.vercel.app/)

Open docs/index.html directly. Draw with a mouse or touch. The stroke eraser removes whole lines. Size immediately adjusts all visible strokes and new strokes in screen pixels. Recognition uses the same normalized lines regardless of brush width. Predictions run locally without uploads.

## Reproduce

With Python 3, curl and Node.js 20+ run

```
python3 data.py
node train.js
node train.js --directions
node check.js
```

Or upload SketchSense.ipynb to Google Colab. Run python3 notebook.py to refresh the notebook after editing the source. The optional CNN section saves a separate Keras experiment.

## Data and results

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We select the first 1,000 recognized simplified sketches per class, center and rasterize to 64 × 64, then average 4 × 4 blocks. Seeded split per class uses 800 training, 100 validation and 100 test sketches. A 128-unit ReLU layer feeds 20 softmax outputs. SGD with momentum trained for 24 epochs. Validation accuracy peaked at 81.75% at epoch 18. The original model scored 1,619/2,000 top one and 1,932/2,000 top five on the test split. Incomplete strokes and unfamiliar classes may get confident wrong guesses. There is no unknown class.

## GitHub Pages

Publish the docs directory from the repository branch using GitHub Pages. Keep data and the virtual environment out of Git.


## Updated browser model

A second network uses local segment orientations, proportions, path length and stroke count. Its best validation checkpoint was epoch 17 (93.95%). The browser combines log probabilities from both models on the drawing and its horizontal reflection, weighting direction features 75%. On the same held-out test set, the combined model scored 1,890/2,000 top one and 1,981/2,000 top five. Apple recall rose from 90 to 98 out of 100. On 956 sketches where keeping the first 75% of strokes rounded up omitted at least one stroke, first guesses improved from 671 to 836 correct. These samples were originally recognized by Google and may be easier than live sketches.
