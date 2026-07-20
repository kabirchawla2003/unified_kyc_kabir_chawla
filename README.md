# Unified Indian KYC Model

## Model description

The final checkpoint is `final_fasterrcnn_convnext_tiny_epoch8.pt`. It is one
multi-task PyTorch model.

Signature is also an assignment label, but the datasets contain only four
signature annotations, all in training, and none in validation or test. There
was therefore not enough sign data to train, validate, or measure that field
reliably, so `sign` was not included. 

## Exact input

`inference.py` accepts one or more image files, directories, or a mixture of
both. Directories are searched recursively. Supported extensions are `.jpg`,
`.jpeg`, `.png`, `.bmp`, and `.webp`.

```shell
python inference.py <IMAGE_OR_DIRECTORY> [MORE_INPUTS...] `
  --checkpoint final_fasterrcnn_convnext_tiny_epoch8.pt `
  --output artifacts\inference `
  --score-threshold 0.5
```

Example:

```powershell
python inference.py samples\pan.jpg samples\aadhaar.jpg --output artifacts\inference
```

The input image may be a scan or photograph and may have any original spatial
resolution. It is decoded as RGB, converted to a contiguous `float32` PyTorch
tensor with shape `[3, height, width]`, and scaled to `[0,1]`. Batch inference
uses a Python list of image tensors because images may have different sizes.

Install the CPU runtime and run the one-command pipeline as follows:

```powershell
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
py -m pip install -r requirements.txt
Set-ExecutionPolicy -Scope Process Bypass
.\run_final_cpu.ps1 "path\to\images"
```

Pass `--no-ocr` to `inference.py` when only classification and bounding-box
detection are required.

## Complete inference and OCR pipeline

For every input image, the pipeline performs these operations in order:

1. Recursively collect supported images and sort their absolute paths for
   deterministic processing.
2. Mask CUDA before importing PyTorch and load the checkpoint onto CPU.
3. Decode the image as RGB and convert it to a `[3,H,W]` float tensor in
   `[0,1]`.
4. The Torchvision detector transform aspect-ratio resizes the image with a
   `384 px` minimum side and `512 px` maximum side, then applies ImageNet mean
   `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
5. ConvNeXt-Tiny computes the image features once. The FPN fuses the last three
   feature scales into `128`-channel shared pyramid features.
6. The classification head pools the deepest shared feature and applies
   softmax, producing `aadhaar` and `pan` probabilities, the predicted class,
   and its confidence.
7. Faster R-CNN uses the shared FPN features to propose and refine boxes. Its
   class-specific output provides each field label, `[x1,y1,x2,y2]` box in
   original-image pixel coordinates, and confidence. Predictions below the
   selected score threshold `0.5` are removed.
8. For every retained field, the crop is expanded by 3% horizontally and 20%
   vertically to avoid cutting off text. **EasyOCR 1.7.2** reads the crop with
   `gpu=False`.
9. OCR whitespace is normalized. A PAN PII value is stripped to uppercase
   alphanumerics and checked against `[A-Z]{5}[0-9]{4}[A-Z]`. An Aadhaar PII
   value is stripped to digits and checked for exactly 12 digits. OCR is
   intentionally post-processing: its time is reported separately and is not
   included in the assignment's model-latency budget.
10. The pipeline draws the document prediction and labeled boxes on a copy of
    the source image, saves one `__prediction.jpg` visualization per input,
    writes every result to `predictions.json`, and writes aggregate latency to
    `summary.json`.

## Exact output JSON

`predictions.json` is a JSON array with one object per input image. Paths are
absolute. Coordinates are floating-point pixels in `[x1,y1,x2,y2]` order.
`format_valid` is `true` or `false` for a PII number and `null` for fields that
do not have a format rule.

```json
[
  {
    "input": "D:\\images\\pan.jpg",
    "visualization": "D:\\output\\pan__prediction.jpg",
    "runtime_device": "cpu",
    "cuda_visible": false,
    "document": {
      "class": "pan",
      "confidence": 0.975,
      "probabilities": {
        "aadhaar": 0.025,
        "pan": 0.975
      }
    },
    "fields": [
      {
        "label": "name",
        "confidence": 0.96,
        "bbox_xyxy": [48.1, 184.0, 429.7, 228.3],
        "ocr": {
          "text": "RENGBAM AKHIL SINGH",
          "format_valid": null
        }
      },
      {
        "label": "PII number",
        "confidence": 0.99,
        "bbox_xyxy": [49.0, 426.2, 270.4, 483.1],
        "ocr": {
          "text": "FLVPS2713F",
          "format_valid": true,
          "normalized": "FLVPS2713F"
        }
      }
    ],
    "timing": {
      "model_seconds": 0.383,
      "ocr_seconds": 1.313,
      "total_seconds": 1.696
    }
  }
]
```

The output directory also contains one visualization per input. The submitted
sample outputs include three PAN and three Aadhaar images, as required.

## Exact training configuration

The final checkpoint was trained with the following configuration:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Initialization | ImageNet-pretrained ConvNeXt-Tiny |
| Selected total epoch | 8 |
| Maximum tested total epoch | 10 |
| Batch size | 1 |
| Optimizer | AdamW |
| Initial learning rate, epochs 1–3 | 0.0001 |
| Resume learning rate, epochs 4–10 | 0.00003 |
| Weight decay | 0.0001 |
| Gradient clipping | maximum norm 5.0 |
| Detector transform | minimum side 384, maximum side 512 |
| Detector confidence threshold | 0.5 |
| Evaluation IoU threshold | 0.5 |
| Document sampling | inverse-frequency balanced sampler |
| Train/validation/test images | 425 / 74 / 54 |
| Document labels | `0=aadhaar`, `1=pan` |
| Detection labels used | `2=name`, `3=dob`, `4=father name`, `5=PII number` |
| Signature handling | filtered from targets because evaluation labels are absent |

Training augmentation is deterministic per epoch and image. It consists of:

- rotation within `-5` to `+5` degrees with probability `0.30`, with boxes
  rotated, clipped, and filtered in sync;
- brightness and contrast factors sampled from `0.80` to `1.20` with
  probability `0.40`;
- Gaussian blur radius `0.2` to `1.2` with probability `0.15`;
- JPEG recompression quality `55` to `90` with probability `0.20`.

## Final held-out model statistics

Metrics use all **54 test images**, a detection confidence threshold of `0.5`,
and class-aware greedy matching at IoU `>=0.5`. PAN is the positive document
class.

### Document classification

| Metric | Value |
|---|---:|
| Accuracy | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 | 1.0000 |
| TP | 36 |
| TN | 18 |
| FP | 0 |
| FN | 0 |

### Field detection

| Field | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---|
| All fields (micro) | 0.9009 | 0.9550 | 0.9272 | 191 | 21 | 9 | Undefined |
| name | 0.8421 | 0.9231 | 0.8807 | 48 | 9 | 4 | Undefined |
| dob | 0.8644 | 0.9444 | 0.9027 | 51 | 8 | 3 | Undefined |
| father name | 0.9412 | 0.9697 | 0.9552 | 32 | 2 | 1 | Undefined |
| PII number | 0.9677 | 0.9836 | 0.9756 | 60 | 2 | 1 | Undefined |

Detection TN is undefined because object detection has an unbounded number of
possible background regions.

### CPU deployment and OCR statistics

| Statistic | Value |
|---|---:|
| CPU evaluation images | 54 |
| Mean model latency | 318.61 ms/image |
| Model throughput | 3.14 images/second |
| CPU utilization, mean / peak | 54.25% / 83.30% |
| Process RAM, mean / peak | 998.84 MiB / 1355.44 MiB |
| GPU utilization during final inference | None |
| CUDA available after masking | False |
| Six-image mean OCR latency | 1312.69 ms/image |
| Six-image mean detector latency with OCR enabled | 382.74 ms/image |

## Limitations

- **The dataset is small:** it contains 553 images in total, 425 training, 74
  validation, and 54 test images. 

- **Source annotations are noisy and incomplete:** some expected fields are
  missing, duplicated, overlapping, or inconsistently bounded.

- **Hardware limitations:** due to hardware limitations, I could not explore
  contour-based preprocessing or make more extensive changes to the dataset.
