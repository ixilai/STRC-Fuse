import re
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# =========================
# Shared utilities
# =========================
def natural_key(s):
    """Natural sort key, e.g. frame2 < frame10."""
    s = str(s)
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]


def list_image_files(folder):
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort(key=natural_key)
    return files


def to_gray_float01(img):
    """
    Convert image to grayscale float32 in [0, 1].
    Supports uint8 / uint16 / float images.
    """
    if img is None:
        raise ValueError("Failed to read image.")

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 2:
        gray = img
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    gray = gray.astype(np.float32)
    maxv = float(gray.max()) if gray.size > 0 else 0.0

    if maxv <= 1.0:
        gray = np.clip(gray, 0.0, 1.0)
    elif maxv <= 255.0:
        gray = gray / 255.0
    elif maxv <= 65535.0:
        gray = gray / 65535.0
    else:
        gray = gray / (maxv + 1e-12)

    return np.clip(gray, 0.0, 1.0)


def read_frame(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return to_gray_float01(img)


def maybe_gaussian_blur(img, sigma):
    if sigma is None or sigma <= 0:
        return img
    return cv2.GaussianBlur(
        img, (0, 0), sigmaX=sigma, sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT
    )


def find_common_sequences(visible_dir, infrared_dir, fused_dir):
    visible_dir = Path(visible_dir)
    infrared_dir = Path(infrared_dir)
    fused_dir = Path(fused_dir)

    vis_seqs = {p.name: p for p in visible_dir.iterdir() if p.is_dir()}
    ir_seqs = {p.name: p for p in infrared_dir.iterdir() if p.is_dir()}
    fused_seqs = {p.name: p for p in fused_dir.iterdir() if p.is_dir()}

    common = sorted(set(vis_seqs) & set(ir_seqs) & set(fused_seqs), key=natural_key)

    missing_in_ir = sorted(set(vis_seqs) - set(ir_seqs), key=natural_key)
    missing_in_fused = sorted(set(vis_seqs) - set(fused_seqs), key=natural_key)

    if missing_in_ir:
        print(f"[Warning] Missing in infrared: {missing_in_ir}")
    if missing_in_fused:
        print(f"[Warning] Missing in fused: {missing_in_fused}")

    return common, vis_seqs, ir_seqs, fused_seqs


def load_triplet_sequence(vis_seq_dir, ir_seq_dir, fused_seq_dir):
    """
    Load one sequence of visible / infrared / fused frames.

    Returns:
        frames: list of tuples (V, R, F)
        num_frames: int
    """
    vis_files = list_image_files(vis_seq_dir)
    ir_files = list_image_files(ir_seq_dir)
    fused_files = list_image_files(fused_seq_dir)

    if not vis_files:
        raise ValueError(f"No visible frames found in: {vis_seq_dir}")
    if not ir_files:
        raise ValueError(f"No infrared frames found in: {ir_seq_dir}")
    if not fused_files:
        raise ValueError(f"No fused frames found in: {fused_seq_dir}")

    if not (len(vis_files) == len(ir_files) == len(fused_files)):
        raise ValueError(
            f"Frame count mismatch:\n"
            f"  visible  : {len(vis_files)}\n"
            f"  infrared : {len(ir_files)}\n"
            f"  fused    : {len(fused_files)}"
        )

    frames = []
    for vis_path, ir_path, fused_path in zip(vis_files, ir_files, fused_files):
        V = read_frame(vis_path)
        R = read_frame(ir_path)
        F = read_frame(fused_path)

        if not (V.shape == R.shape == F.shape):
            raise ValueError(
                f"Frame size mismatch:\n"
                f"  {vis_path.name}: {V.shape}\n"
                f"  {ir_path.name}: {R.shape}\n"
                f"  {fused_path.name}: {F.shape}\n"
                f"Please ensure the three modalities are spatially aligned."
            )

        frames.append((V, R, F))

    return frames, len(frames)


# =========================
# MMCI
# =========================
def compute_alpha_map(R, V, F, patch_size=5, eps=1e-6):
    """
    Local least-squares estimate of alpha in:
        F ≈ alpha * R + (1 - alpha) * V

    Closed-form solution on local patch:
        alpha = clip( sum[(R-V)(F-V)] / (sum[(R-V)^2] + eps), 0, 1 )
    """
    D = R - V
    N = F - V
    kernel = (patch_size, patch_size)

    num = cv2.boxFilter(
        D * N, ddepth=-1, ksize=kernel,
        normalize=False, borderType=cv2.BORDER_REFLECT
    )
    den = cv2.boxFilter(
        D * D, ddepth=-1, ksize=kernel,
        normalize=False, borderType=cv2.BORDER_REFLECT
    )

    alpha = num / (den + eps)
    return np.clip(alpha, 0.0, 1.0)


def compute_sequence_mmci_from_frames(
    frames,
    patch_size=5,
    sigma=1.0,
    lambda_alpha=0.5,
    eps=1e-6,
    scale=10.0
):
    if len(frames) < 2:
        raise ValueError("A sequence must contain at least 2 frames for MMCI.")

    prev_alpha = None
    prev_Rs = None
    prev_Vs = None
    prev_Fs = None

    sum_J_alpha = 0.0
    sum_J_r = 0.0
    num_pairs = 0

    for V, R, F in frames:
        alpha = compute_alpha_map(R, V, F, patch_size=patch_size, eps=eps)

        Rs = maybe_gaussian_blur(R, sigma)
        Vs = maybe_gaussian_blur(V, sigma)
        Fs = maybe_gaussian_blur(F, sigma)

        if prev_alpha is not None:
            J_alpha_t = np.mean(np.abs(alpha - prev_alpha))

            dR = Rs - prev_Rs
            dV = Vs - prev_Vs
            dF = Fs - prev_Fs
            alpha_bar = 0.5 * (alpha + prev_alpha)

            residual = dF - alpha_bar * dR - (1.0 - alpha_bar) * dV
            J_r_t = np.mean(np.abs(residual))

            sum_J_alpha += float(J_alpha_t)
            sum_J_r += float(J_r_t)
            num_pairs += 1

        prev_alpha = alpha
        prev_Rs = Rs
        prev_Vs = Vs
        prev_Fs = Fs

    J_alpha = sum_J_alpha / max(num_pairs, 1)
    J_r = sum_J_r / max(num_pairs, 1)
    MMCI = scale * (J_r + lambda_alpha * J_alpha)

    return {
        "MMCI": MMCI,
        "J_r": J_r,
        "J_alpha": J_alpha,
        "num_pairs": num_pairs,
    }


# =========================
# TCPE
# =========================
def local_contrast(img, patch_size=5):
    """C = |X - local_mean(X)|"""
    local_mean = cv2.boxFilter(
        img, ddepth=-1, ksize=(patch_size, patch_size),
        normalize=True, borderType=cv2.BORDER_REFLECT
    )
    return np.abs(img - local_mean)


def gradient_strength(img):
    """G = |dx| + |dy| with Sobel gradients."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    return (np.abs(gx) + np.abs(gy)) / 8.0


def pearson_corr_map(X, Y, eps=1e-6, const_tol=1e-8, mean_tol=1e-6):
    """
    X, Y: shape [K, H, W]
    Returns rho: shape [H, W]
    """
    mean_x = np.mean(X, axis=0)
    mean_y = np.mean(Y, axis=0)

    xc = X - mean_x
    yc = Y - mean_y

    cov = np.mean(xc * yc, axis=0)
    var_x = np.mean(xc * xc, axis=0)
    var_y = np.mean(yc * yc, axis=0)

    denom = np.sqrt(var_x * var_y)
    rho = cov / (denom + eps)

    const_mask = (var_x < const_tol) & (var_y < const_tol)
    same_mean_mask = np.abs(mean_x - mean_y) < mean_tol

    rho = np.where(const_mask & same_mean_mask, 1.0, rho)
    rho = np.where(const_mask & (~same_mean_mask), 0.0, rho)
    return np.clip(rho, -1.0, 1.0)


def compute_window_tcpe(CR_stack, CF_stack, GV_stack, GF_stack, eps=1e-6):
    rho_R = pearson_corr_map(CF_stack, CR_stack, eps=eps)
    rho_V = pearson_corr_map(GF_stack, GV_stack, eps=eps)

    d_R = 0.5 * (1.0 - rho_R)
    d_V = 0.5 * (1.0 - rho_V)

    mean_CR = np.mean(CR_stack, axis=0)
    mean_GV = np.mean(GV_stack, axis=0)
    w = mean_CR / (mean_CR + mean_GV + eps)

    window_error_map = w * d_R + (1.0 - w) * d_V

    return (
        float(np.mean(window_error_map)),
        float(np.mean(d_R)),
        float(np.mean(d_V)),
        float(np.mean(w)),
    )


def compute_sequence_tcpe_from_frames(
    frames,
    window_size=5,
    patch_size=5,
    sigma=0.0,
    stride=1,
    eps=1e-6,
    scale=1.0
):
    num_frames = len(frames)
    if num_frames < window_size:
        raise ValueError(
            f"Sequence has only {num_frames} frames, but window_size={window_size}."
        )

    CR_list, CF_list, GV_list, GF_list = [], [], [], []

    for V, R, F in frames:
        Vp = maybe_gaussian_blur(V, sigma)
        Rp = maybe_gaussian_blur(R, sigma)
        Fp = maybe_gaussian_blur(F, sigma)

        CR_list.append(local_contrast(Rp, patch_size=patch_size))
        CF_list.append(local_contrast(Fp, patch_size=patch_size))
        GV_list.append(gradient_strength(Vp))
        GF_list.append(gradient_strength(Fp))

    window_errors = []
    window_DR = []
    window_DV = []
    window_WIR = []

    for start in range(0, num_frames - window_size + 1, stride):
        end = start + window_size

        CR_stack = np.stack(CR_list[start:end], axis=0)
        CF_stack = np.stack(CF_list[start:end], axis=0)
        GV_stack = np.stack(GV_list[start:end], axis=0)
        GF_stack = np.stack(GF_list[start:end], axis=0)

        E_W, D_R, D_V, W_IR = compute_window_tcpe(
            CR_stack, CF_stack, GV_stack, GF_stack, eps=eps
        )

        window_errors.append(E_W)
        window_DR.append(D_R)
        window_DV.append(D_V)
        window_WIR.append(W_IR)

    raw_tcpe = float(np.mean(window_errors))
    tcpe = scale * raw_tcpe

    return {
        "TCPE": tcpe,
        "TCPE_raw": raw_tcpe,
        "D_R": float(np.mean(window_DR)),
        "D_V": float(np.mean(window_DV)),
        "W_IR": float(np.mean(window_WIR)),
        "num_windows": len(window_errors),
    }


# =========================
# Evaluation loop
# =========================
def save_csv(results, csv_path):
    fieldnames = [
        "sequence",
        "num_frames",
        "MMCI", "J_r", "J_alpha", "num_pairs",
        "TCPE", "TCPE_raw", "D_R", "D_V", "W_IR", "num_windows",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Compute MMCI and TCPE for visible/infrared/fused video folders."
    )

    # shared paths
    parser.add_argument("--visible_dir", type=str, required=True, help="Root directory of visible sequences")
    parser.add_argument("--infrared_dir", type=str, required=True, help="Root directory of infrared sequences")
    parser.add_argument("--fused_dir", type=str, required=True, help="Root directory of fused sequences")

    # MMCI params
    parser.add_argument("--mmci_patch_size", type=int, default=5, help="Local patch size for MMCI alpha estimation")
    parser.add_argument("--mmci_sigma", type=float, default=1.0, help="Gaussian blur sigma for MMCI")
    parser.add_argument("--lambda_alpha", type=float, default=0.5, help="Weight for J_alpha in MMCI")
    parser.add_argument("--mmci_scale", type=float, default=10.0, help="Scale factor for MMCI")

    # TCPE params
    parser.add_argument("--window_size", type=int, default=5, help="Temporal window length for TCPE")
    parser.add_argument("--tcpe_patch_size", type=int, default=5, help="Local patch size for TCPE local contrast")
    parser.add_argument("--tcpe_sigma", type=float, default=0.0, help="Gaussian blur sigma before TCPE feature extraction")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride for TCPE")
    parser.add_argument("--tcpe_scale", type=float, default=1.0, help="Scale factor for TCPE")

    # shared numeric stability / output
    parser.add_argument("--eps", type=float, default=1e-6, help="Numerical stability epsilon")
    parser.add_argument("--output_csv", type=str, default="", help="Optional CSV path to save per-sequence results")

    args = parser.parse_args()

    if args.mmci_patch_size <= 0 or args.mmci_patch_size % 2 == 0:
        raise ValueError("mmci_patch_size must be a positive odd integer, e.g. 5 or 7.")
    if args.tcpe_patch_size <= 0 or args.tcpe_patch_size % 2 == 0:
        raise ValueError("tcpe_patch_size must be a positive odd integer, e.g. 5 or 7.")
    if args.window_size < 2:
        raise ValueError("window_size must be >= 2.")
    if args.stride <= 0:
        raise ValueError("stride must be >= 1.")

    common_sequences, vis_seqs, ir_seqs, fused_seqs = find_common_sequences(
        args.visible_dir, args.infrared_dir, args.fused_dir
    )

    if not common_sequences:
        raise ValueError("No common sequence folders found across visible / infrared / fused.")

    results = []

    weighted_mmci_sum = 0.0
    weighted_tcpe_sum = 0.0
    total_pairs = 0
    total_windows = 0

    print("=" * 96)
    print("Computing MMCI and TCPE (both smaller are better)")
    print("=" * 96)

    for seq_name in common_sequences:
        vis_seq_dir = vis_seqs[seq_name]
        ir_seq_dir = ir_seqs[seq_name]
        fused_seq_dir = fused_seqs[seq_name]

        try:
            frames, num_frames = load_triplet_sequence(vis_seq_dir, ir_seq_dir, fused_seq_dir)

            mmci_metrics = compute_sequence_mmci_from_frames(
                frames=frames,
                patch_size=args.mmci_patch_size,
                sigma=args.mmci_sigma,
                lambda_alpha=args.lambda_alpha,
                eps=args.eps,
                scale=args.mmci_scale,
            )

            tcpe_metrics = compute_sequence_tcpe_from_frames(
                frames=frames,
                window_size=args.window_size,
                patch_size=args.tcpe_patch_size,
                sigma=args.tcpe_sigma,
                stride=args.stride,
                eps=args.eps,
                scale=args.tcpe_scale,
            )

            row = {
                "sequence": seq_name,
                "num_frames": num_frames,
                **mmci_metrics,
                **tcpe_metrics,
            }
            results.append(row)

            weighted_mmci_sum += mmci_metrics["MMCI"] * mmci_metrics["num_pairs"]
            weighted_tcpe_sum += tcpe_metrics["TCPE"] * tcpe_metrics["num_windows"]
            total_pairs += mmci_metrics["num_pairs"]
            total_windows += tcpe_metrics["num_windows"]

            print(
                f"{seq_name:20s} | "
                f"MMCI={mmci_metrics['MMCI']:.6f} | "
                f"TCPE={tcpe_metrics['TCPE']:.6f} | "
                f"frames={num_frames:4d} | "
                f"pairs={mmci_metrics['num_pairs']:4d} | "
                f"windows={tcpe_metrics['num_windows']:4d}"
            )

        except Exception as e:
            print(f"[Error] {seq_name}: {e}")

    if not results:
        raise RuntimeError("No valid sequences were processed.")

    overall_mmci = weighted_mmci_sum / max(total_pairs, 1)
    overall_tcpe = weighted_tcpe_sum / max(total_windows, 1)

    print("-" * 96)
    print(f"Overall weighted MMCI : {overall_mmci:.6f}")
    print(f"Overall weighted TCPE : {overall_tcpe:.6f}")
    print("-" * 96)

    if args.output_csv:
        save_csv(results, args.output_csv)
        print(f"Saved CSV to: {args.output_csv}")


if __name__ == "__main__":
    main()
