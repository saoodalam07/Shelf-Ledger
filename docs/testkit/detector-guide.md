# Detector guide: train the model that finds people and items

ShelfLedger does not ship a detector. Where your items and people are in the picture is found by a
model trained on pictures from **your** shop. The kit prepares the data and gives you a Colab
notebook for training. The notebook was generated and its helper code is tested here, but it has
**not been run on Colab by us**: if a cell fails, the error message tells you what to fix.

## 1. Pictures to label

* Frames from your phone video(s) of the real scene (`grab-frame` at several times, or export
  frames with any tool), plus extra photos of the shelf and the trolley.
* At least 150 pictures, 50 or more boxes per class. People: different clothes, standing,
  walking, bending. Items: in a hand, in the trolley, on the shelf.
* Two classes only: `person` and `item`.

## 2. Label (Roboflow or CVAT)

* Draw a box around every person and every item that is clearly visible.
* Export in **YOLOv8** format (images + `labels/*.txt` + `data.yaml`). Zip it.
* Roboflow sorts classes alphabetically, so the class order will be `item` = 0, `person` = 1. The
  tools below read the real order from `data.yaml`, you do not have to guess.

## 3. Check the dataset on your computer

```
shelfledger-testkit check-dataset my-dataset
```

If your export has no train/val split yet:

```
shelfledger-testkit split-dataset my-dataset my-dataset-split --val-fraction 0.2
```

The check reports bad label lines, classes with few boxes, and the same picture in both train and
validation (that would flatter the result).

## 4. Train on Colab

```
shelfledger-testkit make-notebook --out train-detector.ipynb
```

(a copy is also in `docs/testkit/train-detector.ipynb`.)

1. Open <https://colab.research.google.com>, upload the notebook, Runtime → Change runtime type →
   **T4 GPU**.
2. Put your dataset zip in Google Drive and run the cells from the top. They install the packages,
   unpack and re-check the dataset, optionally add `person` boxes automatically (you must review
   them), train YOLOv8n, print per-class results, export `.onnx`, test the `.onnx` with
   onnxruntime, and print the options for `shelfledger-vision run`.
3. Download `detector.onnx`. **Do not commit it to git** (`*.onnx` is ignored).

On your computer:

```
shelfledger-testkit sha256 detector.onnx
```

Use that value as `--detector-sha256`, and the `--classes` text the notebook printed (for the
Roboflow order it is `0=item,1=person`).

## Honest limits

* Validation results on the notebook are measured on the validation split of **your** pictures.
  They do not carry over to another camera angle or another shop.
* If the detector misses items in a hand, label more pictures of exactly that, and train again.
