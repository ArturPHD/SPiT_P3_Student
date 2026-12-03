# SPiT P3 Student Distillation

Experimental teacher-student distillation of a trained SPiT-derived P3 feature map. One frozen teacher forward is shared by independently optimized small CNN students. This repository does not implement the original SPiT method and does not include datasets, checkpoints, or third-party source.

The current prototype targets the `RegionP3ReplacementWrapper` teacher checkpoint from an existing `yolo_superpixels` environment. It trains only feature imitation, not object detection. A dense feature map is not a drop-in replacement for region-token/label based attention or gated fusion. YOLO integration, detector fine-tuning, matched accuracy/latency evaluation, resume support and cross-machine reproducibility are not implemented yet.

## Requirements

Python 3.10, CUDA-enabled PyTorch, OpenCV, NumPy, Ultralytics, a compatible checkout of `yolo_superpixels` and its SPiT dependencies, an A800-compatible CUDA environment and a teacher checkpoint. Set `PYTHONPATH` to include both project `src` and SPiT checkout. Dependencies are not yet locked; record their exact versions for scientific use.

## Run

```bash
python src/spit_student.py --teacher /path/to/best.pt --manifest /path/to/train_images.txt --output runs/pilot --epochs 10 --batch 4 --widths 16 32 48
```

Manifest is UTF-8 with one absolute image path per line. Images are letterboxed, and all students and teacher see the same tensor. Outputs include hashes, epoch metrics, and one model plus optimizer state per student. No augmentation and no validation split are implemented; saved training loss is not a measure of detection performance. Use a separate held-out validation protocol before drawing conclusions. The tool writes checkpoints but does not currently resume them.
