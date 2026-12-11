<h1 align="center"><img src="assets/readme/header.webp" width="100%" alt="STRC-Fuse — Correspondence-Conditioned Spatio-Temporal Regional Contrastive Learning for Infrared and Visible Video Fusion. Published at AAAI 2027. Across two frames, a reference bird matches its counterpart while a similar bird is rejected."></h1>

<p align="center">
  Xilai Li<sup>*</sup> · Haoyu Li<sup>*</sup> · Yang Liu · Haishu Tan · Hongbin Wang · Xiaosong Li<sup>†</sup><br>
  <sub>* Equal contribution &nbsp; · &nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="#video-comparison">Video</a> &nbsp;·&nbsp;
  <a href="#learning-regional-correspondence">Method</a> &nbsp;·&nbsp;
  <a href="#qualitative-results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="checkpoints/Best.pth">Weights</a> &nbsp;·&nbsp;
  <a href="#training">Training</a>
</p>

STRC-Fuse learns from regions that match in both directions across frames. Only the fusion backbone runs at inference.

![STRC-Fuse efficiency: 0.313 M parameters, 37.896 G FLOPs per frame and 92.75 FPS.](assets/readme/efficiency.webp)

<sub>Paper, Table 4 · 480p video · fusion backbone at inference.</sub>

## Video comparison

**Player outlines at the crossing** · `photo-0310-53`

Select a method to compare the gray-shirted player’s arm as he crosses in front. The left panel shows the scene. The center and right panels show the same boxed region for the selected method and STRC-Fuse.

<details name="strc-crossing">
<summary><strong>TemCoCo vs. STRC-Fuse</strong></summary>

<img src="assets/readme/comparison-temcoco.webp" width="100%" alt="Synchronized comparison starting at 2.93 seconds. Left: full scene. Center: TemCoCo crop. Right: STRC-Fuse crop.">

</details>

<details name="strc-crossing">
<summary><strong>MAVFusion vs. STRC-Fuse</strong></summary>

<img src="assets/readme/comparison-mavfusion.webp" width="100%" alt="Synchronized comparison starting at 2.93 seconds. Left: full scene. Center: MAVFusion crop. Right: STRC-Fuse crop.">

</details>

<details name="strc-crossing" open>
<summary><strong>VideoFusion vs. STRC-Fuse</strong></summary>

<img src="assets/readme/comparison.webp" width="100%" alt="Synchronized comparison starting at 2.93 seconds. Left: full scene. Center: VideoFusion crop. Right: STRC-Fuse crop.">

</details>

[▶ Play the full video](assets/video/photo-0310-53.mp4) · [Download the offline player (ZIP)](assets/readme/interactive-demo.zip?raw=1)

<a name="paper-figures"></a>

## Learning regional correspondence

<p align="center">
  <a href="assets/figures/graphical-abstract.pdf"><img src="assets/gallery/graphical-abstract.webp" width="37%" alt="How the model selects regional positives and negatives."></a>
  <a href="assets/figures/architecture.pdf"><img src="assets/gallery/architecture.webp" width="61%" alt="Fusion backbone and training-only regional contrastive objectives."></a>
</p>

## Qualitative results

[![Each row shows a different dataset, from the paired source views to STRC-Fuse at the far right.](assets/gallery/fusion-results.webp)](assets/figures/visual-comparison.pdf)

## Quick start

Run from the project root with **Python 3.10+** and **PyTorch 2.0+**. The trained generator is included at [checkpoints/Best.pth](checkpoints/Best.pth). For GPU inference, install a CUDA-enabled PyTorch build for your system first.

Put aligned infrared and visible frames under `/path/to/M3SVD/SEQUENCE/infrared/` and `/path/to/M3SVD/SEQUENCE/visible/`. Each sequence needs at least eight frame pairs with matching filename stems.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_test_data.py --source-root /path/to/M3SVD --dataset M3SVD --output-root data/test
python scripts/test.py --dataset M3SVD --data-root data/test --output-dir outputs/demo
```

Preparation naturally sorts and numbers the paired frames. Inference processes **eight-frame windows**, keeps the first prediction for each frame, and writes one PNG per input pair to `outputs/demo/M3SVD/fused/SEQUENCE/`. CUDA is selected when available. To run on CPU, prefix the test command with `CUDA_VISIBLE_DEVICES=""`.

<details>
<summary><strong>Multiple sequences and checking results</strong></summary>

Put each sequence in its own folder under the source root. Preparation uses symlinks by default. Use `--copy` to copy the frames or `--dry-run` to inspect the pairing. If your data already follows `data/test/DATASET/{ir,vi}/SEQUENCE/`, skip preparation and use zero-padded frame numbers for chronological sorting. Supported dataset labels are `M3SVD`, `HDO`, and `VTMOT`.

For the example above, `outputs/demo/M3SVD/metrics_per_sequence.csv` contains one row per sequence and `metrics_summary.json` contains the dataset summary. The evaluator reports EN, SF, AG, MI, MMCI, and TCPE. Add `--no-save-images` to the test command for reports only.

To compute MMCI and TCPE for an existing fused sequence:

```bash
python Metric_All.py --visible_dir /path/to/visible --infrared_dir /path/to/infrared --fused_dir /path/to/fused
```

</details>

## Training

Use matching `SEQUENCE/FRAME.png` files for the two streams. The infrared and visible source frames provide the reconstruction targets. Supply at least eight paired frames per sequence.

```text
data/
├── train/
│   ├── ir/SEQUENCE/FRAME.png
│   └── vi/SEQUENCE/FRAME.png
└── val/
    ├── ir/SEQUENCE/FRAME.png
    └── vi/SEQUENCE/FRAME.png
```

```bash
python basicsr/train.py -opt options/train/train.yml
```

The [training configuration](options/train/train.yml) uses eight-frame clips, 256 × 256 crops, batch size 8 per GPU, and 100,000 iterations. Adam starts at `2e-4`, with learning-rate drops at 30k and 45k. The contrastive objectives enter progressively: TEC at 5k, C4 at 10k, and HN at 20k.

<details>
<summary><strong>Resume, fine-tune, or evaluate your checkpoint</strong></summary>

**Resume a training run.** Pass a saved generator with its original iteration number in the filename. The trainer also restores the matching optimizer and scheduler state when `optimizer_5000.pth` is present in the same directory.

```bash
python basicsr/train.py -opt options/train/train.yml \
  --resume experiments/STRCFuse_Video_8F_Lite/models/net_g_5000.pth
```

**Fine-tune.** Copy the training YAML, give the run a new `name`, and set `path.pretrain_network_g` to your checkpoint. Run the training command with that YAML to start a fresh schedule.

**Evaluate another checkpoint.** Copy the [test configuration](options/test/test.yml) and set `path.pretrain_network_g` to the new weights. For example, after saving the copy as `options/test/custom.yml`, run:

```bash
python scripts/test.py -opt options/test/custom.yml --dataset M3SVD --data-root data/test --output-dir outputs/custom
```

</details>

## License

The release code and bundled checkpoint are distributed under the [MIT License](LICENSE).
