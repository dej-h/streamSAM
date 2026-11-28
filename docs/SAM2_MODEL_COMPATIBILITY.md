# SAM 2 model integration tests

| Check | SAM 2 Tiny | SAM 2.1 Tiny |
| --- | --- | --- |
| Checkpoint load and lazy file tracking | 24 ordered masks | 24 ordered masks |
| FP32 masks vs. Meta | 24/24 exact | 24/24 exact |
| BF16 eager vs. lazy masks in streamSAM | 24/24 exact | 24/24 exact |
| BF16 masks vs. Meta | Mean IoU 0.9878, minimum 0.8126 at frame 22 | Mean IoU 0.9913, minimum 0.8559 at frame 14 |
| MP4 decode, inference, and output | 24 output frames | 24 output frames |

## Test setup

The October 3, 2026 comparison used streamSAM commit
`1290460227a75d3ce6bb9e58ec4f912d2b8ef800` and Meta's `facebookresearch/sam2`
commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` on an RTX 5060 Laptop GPU
(8 GiB), with PyTorch `2.13.0+cu130` and NVIDIA driver 592.15.

Both predictors read the same JPEGs from the first 24 frames of
`examples/01_dog.mp4` (1280 × 720). The prompt was a point at `(480, 270)` on
frame 0 for object 1. The comparison used CPU offload for frames and state,
with compilation and optional postprocessing disabled.

The separate MP4 runs used `demo-streaming` with default postprocessing, GPU
frame staging, and bounded output writing. Both wrote 24 frames at 1280 × 720.
The decode queue peaked at four frames, and end-to-end throughput was
9.5–10.0 FPS on this clip.

The tests used the official [Meta checkpoints](https://github.com/facebookresearch/sam2#download-checkpoints).

| Model | Config | Checkpoint SHA-256 |
| --- | --- | --- |
| SAM 2 Tiny | `configs/sam2/sam2_hiera_t.yaml` | `65b50056e05bcb13694174f51bb6da89c894b57b75ccdf0ba6352c597c5d1125` |
| SAM 2.1 Tiny | `configs/sam2.1/sam2.1_hiera_t.yaml` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |

## Reproduce the predictor comparison

The optional [`verify_sam2_family.py`](../benchmarks/verify_sam2_family.py)
script runs either installed predictor with the same inputs, saves binary masks,
and compares them. Set `PYTHONPATH` to a separate Meta checkout for the
reference run. Invoke the script by its file path and check the printed
`sam2_package` path to confirm which predictor ran.

```bash
mkdir -p /tmp/streamsam-compat-frames
ffmpeg -hide_banner -loglevel error -y -i examples/01_dog.mp4 \
  -frames:v 24 -start_number 0 /tmp/streamsam-compat-frames/%05d.jpg

PYTHONPATH=/tmp/streamsam-upstream-sam2 .venv/bin/python3 \
  benchmarks/verify_sam2_family.py \
  --config configs/sam2.1/sam2.1_hiera_t.yaml \
  --checkpoint /tmp/streamsam-sam2.1-hiera-tiny.pt \
  --frames /tmp/streamsam-compat-frames --point 480 270 \
  --output /tmp/sam21-reference.npz --dtype float32

.venv/bin/python3 benchmarks/verify_sam2_family.py \
  --config configs/sam2.1/sam2.1_hiera_t.yaml \
  --checkpoint /tmp/streamsam-sam2.1-hiera-tiny.pt \
  --frames /tmp/streamsam-compat-frames --point 480 270 \
  --frame-loading lazy --output /tmp/sam21-streamsam.npz \
  --dtype float32 --compare-to /tmp/sam21-reference.npz --require-exact
```

The original measured probe extracted JPEGs from a 24-frame MP4 intermediary
made with FFmpeg 4.4.2. Re-extracting directly from the bundled source as shown
above makes a new but paired input fixture; rerun both sides together. The
bundled source SHA-256 was
`21425eb9b7fce7d3fb23fa17b1c07bcbe99ba9e64e3b5347d8052ba6d9c38924`.
