# UA-DETRAC Vehicle Detection — Model Comparison

All models were evaluated on the same UA-DETRAC test split (11,268 images: 2,426 sunny, 2,565 cloudy, 2,580 rainy, 3,697 night).
Six models are compared: the stock Ultralytics YOLO26 family (n / s / m / L) and two YOLO26-L variants with DINOv3 backbones.

## TL;DR

- **YOLO26-L + DINOv3-ConvNeXt is the best model on every accuracy metric**: mAP50-95 **0.561** vs. 0.442 for stock YOLO26-L (+11.9 pts, +27% relative).
- It is also **faster than YOLO26-m and YOLO26-L** in our measurements (30.5 ms vs. 35.4 / 44.4 ms per image).
- Scaling the stock YOLO26 from n to L buys only **+3.3 pts** of mAP50-95 for roughly 9× the inference time. Class-agnostic AP barely moves across sizes, so the main bottleneck is **vehicle classification**, not localization.
- The ConvNeXt backbone halves the classification penalty (gap 8.1 pts vs. 15–18 pts) and closes most of the weather gap. Night mAP50-95 rises from 0.329 to 0.545.

## Accuracy vs. speed

![Accuracy vs. speed](figures/speed_vs_accuracy.png)

The stock YOLO26 curve is nearly flat: n → s gains 2 pts, s → m *loses* 0.5 pts, m → L gains 1.8 pts.
Swapping in a DINOv3 ViT backbone (orange) matches YOLO26-L at the same cost.
The DINOv3-ConvNeXt backbone (green) sits well above the curve and to the left of the L models.

## Overall results

![mAP by model](figures/map_by_model.png)

| Model | mAP50 | mAP70 | mAP50-95 | Precision | Recall | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26-n | 0.588 | 0.515 | 0.409 | 0.711 | 0.527 | **4.8** |
| YOLO26-s | 0.597 | 0.534 | 0.429 | 0.707 | 0.583 | 13.2 |
| YOLO26-m | 0.588 | 0.529 | 0.424 | 0.720 | 0.564 | 35.4 |
| YOLO26-L | 0.608 | 0.553 | 0.442 | 0.736 | 0.596 | 44.4 |
| YOLO26-L + DINOv3 | 0.637 | 0.560 | 0.444 | 0.713 | 0.595 | 45.2 |
| YOLO26-L + DINOv3-ConvNeXt | **0.758** | **0.697** | **0.561** | **0.775** | **0.730** | 30.5 |

![Precision and recall](figures/precision_recall.png)

Most of the ConvNeXt gain comes from **recall** (+13.4 pts over YOLO26-L). Precision also improves (+3.9), so the gain doesn't come from simply loosening the confidence threshold.

## Detection vs. classification

![Classification gap](figures/classification_gap.png)

| Model | AP50 (agnostic) | AP70 (agnostic) | AP50-95 (agnostic) | Class-aware mAP50-95 | Gap (pts) |
|---|---:|---:|---:|---:|---:|
| YOLO26-n | 0.853 | 0.745 | 0.588 | 0.409 | 17.9 |
| YOLO26-s | 0.814 | 0.744 | 0.592 | 0.429 | 16.3 |
| YOLO26-m | 0.829 | 0.752 | 0.601 | 0.424 | 17.6 |
| YOLO26-L | 0.828 | 0.752 | 0.598 | 0.442 | 15.6 |
| YOLO26-L + DINOv3 | 0.847 | 0.750 | 0.595 | 0.444 | 15.1 |
| YOLO26-L + DINOv3-ConvNeXt | **0.863** | **0.797** | **0.642** | **0.561** | **8.1** |

"Class-agnostic" scores treat every box as just "vehicle". Across the stock YOLO26 family, agnostic AP50-95 stays between 0.588 and 0.601, so every size finds and localizes vehicles about equally well.
The class-aware score is 15–18 pts lower, and that drop comes from mislabeling the vehicle class (mostly car ↔ van in UA-DETRAC).
DINOv3-ConvNeXt improves both sides: +4.4 pts agnostic, and the classification gap shrinks from 15.6 to 8.1 pts.

## Robustness across weather

![mAP50-95 by weather](figures/weather_map50_95.png)

| Model | Sunny | Cloudy | Rainy | Night | Sunny − worst |
|---|---:|---:|---:|---:|---:|
| YOLO26-n | 0.588 | 0.470 | 0.367 | 0.339 | 24.9 |
| YOLO26-s | 0.633 | 0.459 | 0.386 | 0.372 | 26.1 |
| YOLO26-m | 0.628 | 0.494 | 0.366 | 0.382 | 26.2 |
| YOLO26-L | 0.629 | 0.524 | 0.411 | 0.329 | 30.0 |
| YOLO26-L + DINOv3 | 0.607 | 0.499 | 0.381 | 0.474 | 22.6 |
| YOLO26-L + DINOv3-ConvNeXt | **0.667** | **0.564** | **0.547** | **0.545** | **12.2** |

- For the stock models, **night and rain are the weakest conditions** (0.33–0.41 mAP50-95), and making the model bigger doesn't fix them. YOLO26-L is the worst of all at night.
- The DINOv3 ViT backbone helps night substantially (+14.5 pts over YOLO26-L) but loses ground in sunny, cloudy and rainy conditions, so the overall score is unchanged.
- The DINOv3-ConvNeXt backbone is the best in **every** condition. Rain (+13.6) and night (+21.6) improve the most, and the gap between sunny and the worst condition shrinks from 30.0 to 12.2 pts.

## Caveats

- **One training run per model.** There are no repeated seeds, so differences of 1–2 pts (e.g., s vs. m, L vs. L + DINOv3) are within likely run-to-run noise. The ConvNeXt gain (~12 pts) is far outside that range.
- **Inference time** comes from each run's evaluation log. Confirm that all models were timed on the same GPU, precision (FP16/FP32), batch size and image size before treating the speed comparison as final.
- Precision and recall are reported at a single operating point (the Ultralytics default). mAP is threshold-free and is the primary metric.

## Reproduce

```bash
python make_figures.py   # reads data/*.csv → figures/*.png + tables.md
```
