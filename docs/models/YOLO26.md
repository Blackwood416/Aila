# YOLO26 Preparation and Validation

Aila runs exported Ultralytics YOLO26 `n`, `s`, `m`, `l`, and `x` detection weights natively in FP16 on Intel Arc GPUs.

## Prepare Assets

Install conversion dependencies into an isolated environment under `models/yolo26/.venv`, download `.pt` checkpoints into `models/yolo26/source` with `tools/export/prepare_yolo26.py`, and convert each checkpoint to Aila's format (`model.safetensors`, `config.json`, and `manifest.json` per scale under `models/yolo26/aila/<scale>`) with `tools/export/export_yolo26.py`:

```powershell
python -m venv models/yolo26/.venv
models/yolo26/.venv/Scripts/pip install ultralytics torch safetensors pillow numpy
models/yolo26/.venv/Scripts/python tools/export/prepare_yolo26.py --scales n,s,m,l,x
foreach ($scale in @("n", "s", "m", "l", "x")) {
  models/yolo26/.venv/Scripts/python tools/export/export_yolo26.py `
    "models/yolo26/source/yolo26$scale.pt" "models/yolo26/aila/$scale"
}
```

Optional COCO val2017 download for full accuracy validation:

```powershell
models/yolo26/.venv/Scripts/python tools/export/prepare_yolo26.py --with-coco
```

## Run Detection

```powershell
.\build-dg2\Aila.exe -m models/yolo26/aila/n --detect image.jpg --save-detect result.png
```

`--detect` prints a machine-readable JSON line with original oriented image dimensions, scale, class count, and confidence-sorted detections. `--save-detect` writes an original-resolution PNG. EXIF orientation is applied before centered letterbox preprocessing (bilinear resize, RGB/NCHW normalization, padding value `114`).

The C++ API exposes `detect_file`, `detect_encoded`, and `detect_pixels`; see [C_API.md](../serving/C_API.md) for ABI-safe equivalents. For video streams, call the raw pixel API once per frame.

## InferRef Correctness Workflow

Use a fresh output directory for each adapter run. Currently `tests/inferref/Yolo26InferRefAdapter.cpp` accepts FP16 NCHW convolution inputs and validates Aurex `Conv+SiLU` (`yolo26_conv_silu`). Full-model accuracy gating uses `tools/eval/validate_yolo26_coco.py`. Note that `models/yolo26/trace_yolo26n.py` below is a local, user-provided trace script placed under the gitignored `models/yolo26/` directory rather than a committed repository file.

```powershell
inferref doctor --device xpu --verify-plugins
inferref agent capabilities --json
inferref trace models/yolo26/trace_yolo26n.py `
  --output models/yolo26/inferref/traces/yolo26n-full --device xpu
inferref region create models/yolo26/inferref/traces/yolo26n-full `
  --name conv_silu_layer0 --module model.0 --semantic ConvSiLU --engine-op yolo26_conv_silu
inferref testcase extract models/yolo26/inferref/traces/yolo26n-full `
  --region conv_silu_layer0 --output models/yolo26/inferref/cases/conv_silu_layer0
inferref agent run models/yolo26/inferref/cases/conv_silu_layer0 `
  --adapter tests/inferref/yolo26.adapter.json `
  --runs-dir models/yolo26/inferref/runs --rtol 1e-2 --atol 1e-3
```

Suggested tolerances: `rtol=1e-4, atol=1e-6` for FP32 softmax, `rtol=2e-2, atol=1e-3` for C2PSA, and `rtol=1e-2, atol=1e-3` for other blocks. Final detections require semantic class/score/IoU comparison.

Quick spot check across scales (matches Aila boxes against Ultralytics; does not reject missed reference boxes):

```powershell
models/yolo26/.venv/Scripts/python tools/eval/compare_yolo26_image.py `
  --aila .\$BuildDir\Aila.exe --image models/yolo26/bus.jpg
```

Full COCO val2017 gate (max `0.005` absolute box mAP50-95 loss, i.e. 0.5 AP on a 0..100 scale, via `--max-ap-loss 0.005` vs Ultralytics FP32, fixed `640x640`, batch 1):

```powershell
models/yolo26/.venv/Scripts/pip install pycocotools
models/yolo26/.venv/Scripts/python tools/eval/validate_yolo26_coco.py `
  --build $BuildDir --scales n,s,m,l,x
```

## Validation Snapshot (2026-08-20)

Validated on Intel Arc A770 (oneAPI 2026.1, oneDNN 3.11.2, InferRef 0.7.1, PyTorch 2.11.0+xpu). All 5,000 COCO val2017 images, `conf=0.001`, `max_det=300`, `640x640`, batch 1:

| Scale | Aila FP16 mAP50-95 | Ultralytics FP32 | Absolute Loss | Gate |
|---|---:|---:|---:|---:|
| n | 0.402502 | 0.402649 | 0.000147 | pass |
| s | 0.477226 | 0.477181 | -0.000045 | pass |
| m | 0.524844 | 0.524909 | 0.000066 | pass |
| l | 0.540732 | 0.540862 | 0.000130 | pass |
| x | 0.568524 | 0.568507 | -0.000018 | pass |

`bus.jpg` latency medians on A770 (1 warmup, 5 iterations; full pipeline includes WIC decode, letterbox, device execution, transfer, and postprocessing):

| Scale | Full Pipeline (ms) | Device Wall (ms) | Peak Device Bytes |
|---|---:|---:|---:|
| n | 42.24 | 6.08 | 121,424,168 |
| s | 42.94 | 6.75 | 248,342,808 |
| m | 46.21 | 8.72 | 492,798,328 |
| l | 48.39 | 11.82 | 636,642,168 |
| x | 55.84 | 17.69 | 1,024,017,528 |
