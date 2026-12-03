# SPiT P3 Student Distillation

Experimental teacher-student distillation of a trained SPiT-derived P3 feature map. One frozen teacher forward is shared by independently optimized small CNN students. This repository does not implement the original SPiT method and does not include datasets, checkpoints, or third-party source.

The current prototype targets the `RegionP3ReplacementWrapper` teacher checkpoint from an existing `yolo_superpixels` environment. It trains only feature imitation, not object detection. A dense feature map is not a drop-in replacement for region-token/label based attention or gated fusion. YOLO integration, detector fine-tuning, matched accuracy/latency evaluation, resume support and cross-machine reproducibility are not implemented yet.

## Requirements

Python 3.10, CUDA-enabled PyTorch, OpenCV, NumPy, Ultralytics, a compatible checkout of `yolo_superpixels` and its SPiT dependencies, an A800-compatible CUDA environment and a teacher checkpoint. Set `PYTHONPATH` to include both project `src` and SPiT checkout. Dependencies are not yet locked; record their exact versions for scientific use.

## Run

```bash
python src/spit_student.py --teacher /path/to/best.pt --manifest /path/to/train_images.txt --output runs/pilot --epochs 10 --batch 4 --widths 16 32 48
```

For this original `spit_student.py` prototype, the manifest is UTF-8 with one absolute image path per line. Images are letterboxed, and all students and teacher see the same tensor. Outputs include hashes, epoch metrics, and one model plus optimizer state per student. This original tool has no augmentation, validation or resume; saved training loss is not a measure of detection performance.

## Six-student experiment

`src/train_six.py` trains widths 16/32/48 with and without local 8x8 attention with learned mixing of attention-head scores. This head-mixing design is not a faithful reproduction of DeepViT ReAttention. The frozen teacher is evaluated once per batch; students have independent optimizers, validation loss, best checkpoint, and early stopping. Each completed epoch writes a resumable shared training state. Use `--resume` with the same manifests, checkpoint and settings. An interruption during an epoch restarts from the preceding completed epoch. Training uses normalized feature error, not detector mAP.

`run_cluster_six.slurm` prepares full COCO train2017 and val2017 manifests, checks image counts and teacher hash, and runs a batch-4 GPU smoke before up to 600 epochs with patience 100. Validation images used for checkpoint selection are not an independent final evaluation set. Training on all COCO train2017 is additional image exposure relative to a nested-10% baseline. The 7-day Slurm limit may end before convergence; a new submission with the same output directory resumes the last completed epoch. Runtime, memory, and 600-epoch completion are not guaranteed.
