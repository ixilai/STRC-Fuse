# STRC-Fuse

This is a minimal, GitHub-ready release of the STRC-Fuse video infrared-visible fusion implementation. It includes the Lite model, training and evaluation code, the original 100k-iteration training configuration, and the A3 Full 65k generator checkpoint. Datasets, experiment logs, generated fusion images, evaluation reports, optimizer states, and all other checkpoints are intentionally excluded.

## Setup

Use Python 3.10+ and install a PyTorch build appropriate for your CPU/CUDA environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Verify the distributed checkpoint before use:

```bash
sha256sum checkpoints/Best.pth
# e747635aa8936c22a74eb35232107f4e82cf3a66dcb12d8df966e1a00c9b285f
```

## Training

The included configuration preserves the original architecture and optimization settings: 8-frame clips, 256-pixel crops, batch size 8, `lr=2e-4`, milestones at 30k and 45k, and 100k iterations. Only the dataset locations have been changed to repository-relative paths.

Provide paired images with matching sequence directories and filenames:

```text
data/
├── train/
│   ├── ir/<sequence>/<frame>.png
│   └── vi/<sequence>/<frame>.png
└── val/
    ├── ir/<sequence>/<frame>.png
    └── vi/<sequence>/<frame>.png
```

Run training from the repository root:

```bash
python basicsr/train.py -opt options/train/train.yml
```

The training configuration uses the IR/visible inputs as its two reconstruction targets. Data must contain at least eight paired frames per sequence. `data/` and all generated experiment files are ignored by Git.

## Test data preparation

The test loader requires this layout:

```text
data/test/<dataset>/
├── ir/<sequence>/<frame>
└── vi/<sequence>/<frame>
```

For an external dataset arranged as `dataset/sequence/{infrared,visible}/<frame>`, optionally standardize it with symlinks (the default):

```bash
python scripts/prepare_test_data.py \
  --source-root /path/to/M3SVD \
  --dataset M3SVD \
  --output-root data/test
```

Use `--copy` to copy image files instead, `--dry-run` to audit frame pairing without writing, and `--force` to replace an already generated `data/test/<dataset>` directory. The command accepts `M3SVD`, `VTMOT`, and `HDO` labels.

## Evaluation

The 65k test configuration reproduces the A3 Full model structure and loads the checkpoint strictly. The test script receives all external data paths on the command line and supports `M3SVD`, `VTMOT`, and `HDO`:

```bash
python scripts/test.py \
  --dataset M3SVD \
  --data-root data/test \
  --output-dir outputs
```

The evaluator processes chronological 8-frame sliding windows but retains only the first prediction for every real frame. Consequently, each frame is written and contributes to EN, SF, AG, MI, MMCI, and TCPE exactly once. Results are saved under `outputs/<dataset>/`; both images and reports are ignored by Git. Add `--no-save-images` to compute only the reports.

`Metric_All.py` also provides a standalone MMCI/TCPE command-line utility for pre-existing visible, infrared, and fused sequence folders:

```bash
python Metric_All.py --visible_dir /path/to/visible \
  --infrared_dir /path/to/infrared \
  --fused_dir /path/to/fused
```

## Included files and license

Only the code required to train or evaluate this release, `checkpoints/Best.pth`, configuration, and documentation are included. The release code and the bundled 65k checkpoint are distributed under the [MIT License](LICENSE).
