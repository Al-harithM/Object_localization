RFC-001: Single-Object Bird Species Localization on CUB-200-2011FieldValueStatusProposed (Pre-Implementation Baseline)Author / OwnerAl-harithMDateDecember 31, 2026DatasetCaltech-UCSD Birds-200-2011 (CUB-200-2011)ScopeSingle-subject species classification (200 classes) + full-body bounding box localizationDeliverablesReproducible training pipeline, ONNX artifact, evaluation & error report, live demo, Model Card.
1. Context & Problem Statement
This project extends prior work on low-resolution, single-label classification (CIFAR-10) into a real-world, variable-resolution multi-task computer vision system. Rather than predicting a category label on fixed 32-by-32 thumbnails, the system must ingest arbitrary real-world bird photographs and jointly predict what species appears and where its full body is located inside the original pixel frame.

CUB-200-2011 is selected because it provides verified full-body bounding boxes across every official training and test image, presents a demanding fine-grained recognition benchmark (200 visually similar bird species), and forces disciplined regularization due to its small per-class training sample count.

2. Goals, Non-Goals & System Contract
Goals

Deliver an end-to-end single-object localization pipeline trained via dual-head transfer learning and evaluated on the locked official test split.

Demonstrate measurable, isolated gains across controlled ablations (frozen baseline, end-to-end fine-tuning, letterbox geometry with overlap-aware loss, and a lightweight efficiency comparison).

Ship a reproducible, configuration-driven repository with automated QA checks, verified ONNX export parity, real latency benchmarks, and an interactive web demo.

Explicit Non-Goals (Out of Scope for v1)

Multi-bird detection, crowded flock counting, or overlapping instance separation (deferred to Phase 2 modern object detection).

Anatomical keypoint regression (the 15 CUB part coordinates) or binary attribute classification (312 attributes). Both remain excluded from v1 loss terms, though they may be inspected optionally during failure analysis.

Real-time video stream tracking or mobile native deployment optimization beyond portable ONNX benchmarking.

Claiming state-of-the-art benchmark parity with large vision-language models or proprietary web-scale pretraining datasets.

System Input / Output Contract

Input: A single RGB-convertible photograph (JPEG or PNG) of arbitrary resolution and aspect ratio, up to a configurable upload size limit. Corrupted, unsupported, or degenerate images return a structured validation error rather than crashing inference.

Output: Four structured fields — top predicted species name (plus optional top-5 ranked candidates), temperature-calibrated confidence probability, four integer bounding box coordinates mapped back into the original upright image's pixel bounds (clamped to valid frame edges), and total single-image inference latency in milliseconds.

3. Dataset Profile & Split Governance
CUB-200-2011 contains 11,788 images across 200 species, officially partitioned into 5,994 training images (~30 images per species) and 5,794 test images. Every image includes a single full-body bounding box annotation stored in top-left corner plus width and height format.

Split Construction: The official 5,794-image test split remains strictly vaulted until all model, loss, augmentation, and calibration choices are frozen. A stratified validation split (~15% to 20% of the official training pool, roughly 5 to 6 images per species, leaving ~24 to 25 images per species for training) is carved exclusively from the official training images via a versioned manifest.

Alternative Cross-Validation Option: Because ~5 validation images per class produces noisy per-species estimates, validation checkpointing relies primarily on dataset-wide aggregate metrics (overall mIoU and Joint Accuracy across ~900–1,200 validation samples) rather than per-class spikes; optional 3-fold checks may be run on the final winning recipe before locking weights.

Phase 1 Audit Checks: Normalize EXIF orientation prior to bounding box reading, coerce grayscale or RGBA images cleanly to 3-channel RGB, verify all box coordinates lie inside image bounds with positive area, log aspect-ratio and relative box-area quantiles (flagging tiny or heavily camouflaged birds), and generate a spatial center heatmap to quantify center bias.

Deduplication Check: Run perceptual hashing across all 11,788 images to detect near-duplicate pairs within the training/validation carve-out so duplicates do not leak across local splits, and record any train-to-test near-duplicates transparently in the data audit log without altering the official benchmark split.

4. ImageNet-Pretraining Overlap & Integrity Caveats
Most standard vision backbones (such as ResNet-50, ConvNeXt-Tiny, and MobileNetV3-Large) are pretrained on ImageNet-1k (or broader ImageNet-22k supersets). Because both ImageNet and CUB-200-2011 sourced bird photographs from public web repositories during the same era, a known subset of CUB-200-2011 images overlaps with ImageNet.

Why This Matters: Pretrained backbones may have already seen exact or near-exact copies of some CUB-200-2011 test images during upstream representation learning (and occasionally under related bird synsets). While this does not invalidate supervised transfer learning, it means raw accuracy figures should not be framed as strictly zero-exposure generalization.

Key Distinction: ImageNet pretraining provides class-agnostic visual features and ImageNet bird labels that differ from CUB's 200 fine-grained taxonomy, and ImageNet-1k classification training uses no CUB bounding boxes—so localization generalization is generally less directly exposed than species recognition, though shared backgrounds and object priors still assist it.

Mandatory Disclosure & Mitigation Policy:

Prefer ImageNet-1k supervised weights over broader ImageNet-22k or web-scraped foundation weights for the main ablation table to keep overlap exposure narrower and comparison standard.

Document this overlap caveat explicitly in the README, Model Card, and interview summaries—noting that an exact overlap count is verified only if a dedicated cross-dataset hash check is run, rather than citing unverified figures.

Include a small out-of-dataset sanity set (roughly 15 to 25 newly collected, properly licensed wild bird photos uploaded manually into the demo evaluation folder) to qualitatively verify real-world localization on photographs guaranteed to post-date ImageNet creation.

5. Architecture & Training Design Summary
Geometry Pipeline: Standardize inputs via letterbox padding (target canvas ~384 by 384 pixels, preserving aspect ratio with neutral border fill) and store exact scale and pad offsets so predicted boxes invert cleanly back to original pixels within 1 pixel of rounding error.

Dual-Head Network: Pair an ImageNet-pretrained convolutional backbone (primary accuracy candidate: ConvNeXt-Tiny or ResNet-50; lightweight efficiency candidate: MobileNetV3-Large) with two parallel branches:

Classification Head: Global pooled features, dropout, and linear projection to 200 class logits.

Localization Head: Higher-resolution spatial feature retention (lightweight channel compression over the final spatial map rather than naive heavy global average pooling alone), compact hidden projection, and sigmoid-bounded outputs ensuring predicted coordinates stay strictly inside the normalized canvas.

Multi-Task Objective: Cross-Entropy with mild label smoothing paired against Smooth L1 (baseline) and GIoU or CIoU (primary upgrade), weighted explicitly to keep classification and localization gradients balanced.

Two-Stage Schedule: Stage 1 freezes the backbone for head warm-up (3 to 5 epochs); Stage 2 unfreezes with discriminative learning rates (backbone roughly 10x lower than heads), AdamW, cosine decay, linear warm-up, gradient clipping, and mixed precision. Checkpoint selection tracks Validation Joint Accuracy at IoU >= 0.50 (tie-broken by mIoU), never raw loss.

6. Overfitting Guardrails (~30 Training Samples per Class)With only ~24 to 25 training samples per species after carving out validation, overfitting in the classification branch is the single largest modeling risk. Every layer of the pipeline enforces concrete defenses:Guardrail LayerSpecific ControlTarget Failure Mode PreventedData AugmentationSynchronized horizontal flip, scale/shift jitter (breaking center bias), box-safe random crops with strict minimum visibility, plus moderate brightness, contrast, hue jitter, and light blur. Avoid aggressive rotation that inflates axis-aligned boxes.Memorizing exact backgrounds, branch textures, or central bird placementLabel & Output RegularizationLabel smoothing (~0.05 to 0.10) on the 200-way Cross-Entropy loss and head dropout (~0.2 to 0.4 before final linear layers)Overconfident logits and brittle separation between visually near-identical speciesWeight & Update ControlsAdamW weight decay (~0.01 to 0.05), two-stage frozen warm-up, discriminative backbone learning rate, and optional stochastic depth (if supported by the backbone)Destroying general pretrained feather/beak filters during early noisy epochsEarly Stopping & SelectionPatience-based stopping monitored on Validation Joint Accuracy (IoU >= 0.50) plus visual tracking of train-vs-val gap separately for both accuracy and mIoUContinuing epochs after classification memorizes training noise while box precision degradesPost-Hoc CalibrationValidation-set temperature scaling applied to output logits prior to reporting confidence scoresMisleading 99%-confidence errors on fine-grained look-alike speciesError-Driven Scope CheckInspect the four-quadrant failure taxonomy (fine-grained confusion vs. localization drift) to diagnose whether overfitting affects class labels, boxes, or bothBlindly tuning the wrong head or adding unneeded architecture complexity.

7. Service Level Objectives (SLOs) & Acceptance GatesTargets below represent realistic, pre-implementation engineering bands assuming ImageNet-1k pretrained weights on a single consumer/cloud GPU for training and a typical multi-core x86 CPU for ONNX deployment. Exact achieved figures will be populated from the locked test run.Model Quality Targets (Official Test Split, Single One-Shot Run)MetricMinimum Release Bar (v1.0)Target / Stretch BandNotesTop-1 Species Accuracy>= 74%~80% – 85%Primary accuracy model at ~384pxTop-5 Species Accuracy>= 91%~94% – 97%Captures fine-grained look-alike species utilityMean IoU (mIoU)>= 0.65~0.70 – 0.78Averaged across all 5,794 test images10th-Percentile IoU>= 0.35~0.45 – 0.55Guards against severe tail localization missesJoint Accuracy (IoU >= 0.50)>= 68%~74% – 80%Primary product metric (right species + acceptable box)Joint Accuracy (IoU >= 0.75)>= 32%~40% – 52%Strict precision bar for tight full-body framingCalibration Error (ECE)<= 0.08<= 0.04Measured post-temperature scaling on validationEngineering, Serving & Reliability TargetsMetricPrimary Model ProfileLightweight Variant ProfileVerification MethodSingle-Image CPU Latency (p95)<= 150 ms<= 50 msONNX Runtime, batch size 1, after warmup on target demo CPUSingle-Image GPU Latency (p95)<= 25 ms<= 15 msOptional CUDA benchmark for comparison tableExported Model Size (ONNX)<= 125 MB (FP32)<= 30 MB (FP32) or <= 40 MB (INT8)Artifact inspection in release folderONNX Numerical ParityMax logit & box delta within tight float tolerance across 100 test samplesSame parity gateAutomated export verification suiteSpatial Round-Trip Precision<= 1 px max coordinate drift<= 1 px max coordinate driftAutomated unit test across varied aspect ratiosAutomated QA Suite Pass RateAll unit, integration & export gates greenAll gates greenExecuted prior to tagging v1.0 release8. Key Risks, Mitigations & Phase 2 PathSmall-Bird / Camouflage Failures: Birds occupying under ~10% of frame area (distant shots against foliage or water) typically drive the worst 10th-percentile IoU. Mitigation: Slice metrics by relative box area and test ~384px resolution against ~224px during ablations; document small-object limits transparently in the Model Card.Box Ambiguity on Wings & Long Tails: In-flight birds or long-tailed species (such as pheasants or terns) create loose aspect ratios that letterbox padding helps preserve, though axis-aligned boxes still include large background corners. Mitigation: Compare Smooth L1 vs. CIoU specifically on extreme aspect-ratio slices.Tiny Validation Split Variance: Because each class has ~5 validation images, individual breed accuracies swing noticeably across epochs. Mitigation: Rely on aggregate validation metrics for checkpointing and keep the 5,794-image official test set untouched until final evaluation.Phase 2 Roadmap: Once v1.0 exits cleanly, leverage the mastered geometry, CIoU math, and ONNX serving pipeline to graduate to multi-bird object detection (e.g., end-to-end anchor-free or transformer-based detectors) or add an optional auxiliary keypoint branch using CUB's existing 15 anatomical part landmarks to test whether body-part supervision tightens full-body bounding boxes.9. Milestone Sign-Off GatesM1 — Data & Geometry Frozen: Manifest built, EXIF/dedup/bias audit complete, letterbox round-trip and flip symmetry checks passing.M2 — Tracer Bullet Verified: Single-batch memorization gate passed (IoU > 0.95 on 16 images) and Benchmark v0 (frozen backbone) logged.M3 — Ablations & Error Analysis Complete: Controlled four-run table finished, four-quadrant failure report generated, temperature scaling calibrated.M4 — One-Shot Test & Release Sign-Off: Locked official test split evaluated once, ONNX parity and latency budgets verified, live demo deployed, and Model Card published.