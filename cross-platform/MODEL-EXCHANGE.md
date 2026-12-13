# Reco Model Exchange

Reco Trainer 0.7 creates and imports `.recomodel` exchange packages. An imported package is validated, copied into the local model library, and activated only when its sport, RF-DETR size, classes, paths, and checksum are valid. The package contains only:

- one RF-DETR checkpoint;
- `manifest.json` with an English package description, sport, classes, aggregate counts, validation results, hashes, framework version, and license notice.

It never contains source videos, extracted frames, source paths, or video file names. Run the local validator before sharing:

```bash
python3 tools/validate_model_package.py /path/to/model.recomodel
```

## Suggested GitHub workflow

1. Create a GitHub Release for the sport and model version.
2. Attach the `.recomodel` file as a release asset. Checkpoints are often too large for normal Git commits.
3. Copy the printed manifest into the release notes.
4. State which sport, classes, RF-DETR version, and license apply.
5. Never attach `.reco-training/`, videos, frames, datasets, or logs containing private paths.
6. Recipients validate the package and compare it against their own private validation videos before adoption.

Models are not combined by averaging weights. Candidate A and candidate B should be tested on the same private reference set; the better model can then be selected or later distilled into a new model.

The **Import model** button opens a native file picker. The selected package never leaves the computer. Installed candidates are stored below `.reco-training/models/library/`; `.reco-training/models/active.json` records which compatible model is used for the next automatic labeling or fine-tuning run.

## ONNX detector packages (0.18)

Besides RF-DETR checkpoints, a `.recomodel` can carry one exported **YOLO ONNX detector** with NMS built in (output `1 x N x 6`: `x1, y1, x2, y2, confidence, class id`, for example an Ultralytics `end2end` export). Such a package has `"format": "onnx-yolo"` in its manifest, plus `classNames` (Reco class names in class-id order, `-` for a class that is left out) and `inputSize` (square input in pixels). It is used for **automatic labeling and the benchmark only**; it cannot be trained or fine-tuned, and it cannot be combined into a combined model. It works with either RF-DETR size selected.

The easiest way: choose **Import model** and pick the `.onnx` file directly (Mac app), or use **Import ONNX model** (web UI). Reco Trainer reads the class names from the file, suggests which of its own classes each one is (`person` is a player) and lets you change that or leave a class out. If the file holds no names, you set them in class-id order. It then builds the package for the project's sport, keeps it in `.reco-training/inbox/` and installs it.

Or create one on the command line:

```bash
python3 tools/make_onnx_package.py best.onnx --name soccer --sport football \
  --class-names player,ball,referee --input-size 1920 \
  --license "AGPL-3.0 (Ultralytics YOLO26s fine-tune)" -o soccer.recomodel
```

Check the license of the original weights before sharing such a package: Ultralytics YOLO weights are AGPL-3.0.

Only import packages from a trusted publisher. The checksum detects accidental changes but does not prove who created the checkpoint. RF-DETR/PyTorch checkpoints should be treated like executable software when they are loaded for inference or training.

## GitHub CLI example

Uploading is deliberately a separate, explicit user action:

```bash
gh release create basketball-nano-2026-08 model.recomodel --title "Basketball Nano" --notes-file release-notes.md
```

Reco Trainer never runs this command automatically.

## YOLO models trained in Reco Trainer

Since 0.30, YOLO26 models trained in the app are stored as `onnx-yolo` library packages (ONNX with NMS built in, plus `best.pt` so the next YOLO run can continue). Their manifest names `"license": "AGPL-3.0 (Ultralytics YOLO26)"`, `framework` (Ultralytics and its version) and `yoloVariant`. Like imported YOLO models they are used for auto-labeling, the benchmark and the ball-tracking simulation, not for Core ML export or combined models.
