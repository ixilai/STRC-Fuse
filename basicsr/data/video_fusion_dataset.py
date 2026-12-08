"""VideoFusionDataset: paired IR/VI sliding-window video dataset for STRC-Fuse.

Structure expected:
    dataroot_ir/seq*/frame_xxx.(png|jpg|jpeg|bmp)
    dataroot_vi/seq*/frame_xxx.(png|jpg|jpeg|bmp)

Returned sample (train/val/test):
    ir, vi   : float tensors [T, C, H, W] in [0,1]
    seq_name : str
    frame_names : list[str]
    key      : "seq/start_idx"

Spatial augmentations (flip/rot/crop) are applied identically across T and
both modalities to preserve temporal+cross-modal consistency (required by the
paper's correspondence-conditioned contrastive learning).
"""
import os
import glob
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from ..utils import DATASET_REGISTRY


_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.PNG', '.JPG', '.JPEG', '.BMP')


def _list_seqs(root):
    if not os.path.isdir(root):
        return []
    seqs = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            seqs.append(name)
    return seqs


def _list_frames(seq_dir):
    files = []
    for f in sorted(os.listdir(seq_dir)):
        if f.endswith(_EXT):
            files.append(f)
    return files


def _read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32) / 255.0


def _read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


@DATASET_REGISTRY.register()
class VideoFusionDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.dataroot_ir = opt['dataroot_ir']
        self.dataroot_vi = opt['dataroot_vi']
        self.dataroot_gt1 = opt.get('dataroot_gt1', None)
        self.dataroot_gt2 = opt.get('dataroot_gt2', None)
        self.num_frame = int(opt.get('num_frame', 8))
        self.phase = opt.get('phase', 'train')
        self.crop_size = int(opt.get('crop_size', 128)) if self.phase == 'train' else None
        self.use_flip = bool(opt.get('use_flip', False))
        self.use_rot = bool(opt.get('use_rot', False))

        seqs_ir = set(_list_seqs(self.dataroot_ir))
        seqs_vi = set(_list_seqs(self.dataroot_vi))
        seqs = sorted(seqs_ir & seqs_vi)

        # If GT paths provided, ensure they also have matching sequences
        if self.dataroot_gt1 is not None:
            seqs_gt1 = set(_list_seqs(self.dataroot_gt1))
            seqs = sorted(set(seqs) & seqs_gt1)
        if self.dataroot_gt2 is not None:
            seqs_gt2 = set(_list_seqs(self.dataroot_gt2))
            seqs = sorted(set(seqs) & seqs_gt2)

        if len(seqs) == 0:
            raise RuntimeError(f"No paired sequences found under {self.dataroot_ir} and {self.dataroot_vi}")

        self.samples = []  # list of (seq_name, frame_names_window)
        stride = 1 if self.phase in ('train', 'test') else self.num_frame
        for s in seqs:
            ir_frames = _list_frames(os.path.join(self.dataroot_ir, s))
            vi_frames = _list_frames(os.path.join(self.dataroot_vi, s))
            n = min(len(ir_frames), len(vi_frames))

            # If GT paths provided, also check GT frame counts
            if self.dataroot_gt1 is not None:
                gt1_frames = _list_frames(os.path.join(self.dataroot_gt1, s))
                n = min(n, len(gt1_frames))
            else:
                gt1_frames = None
            if self.dataroot_gt2 is not None:
                gt2_frames = _list_frames(os.path.join(self.dataroot_gt2, s))
                n = min(n, len(gt2_frames))
            else:
                gt2_frames = None

            if n < self.num_frame:
                continue
            for i in range(0, n - self.num_frame + 1, stride):
                sample = [s, i, ir_frames[i:i + self.num_frame], vi_frames[i:i + self.num_frame]]
                if gt1_frames is not None:
                    sample.append(gt1_frames[i:i + self.num_frame])
                if gt2_frames is not None:
                    sample.append(gt2_frames[i:i + self.num_frame])
                self.samples.append(tuple(sample))

    def __len__(self):
        return len(self.samples) * int(self.opt.get('dataset_enlarge_ratio', 1))

    def _augment(self, ir_stack, vi_stack, gt1_stack=None, gt2_stack=None):
        # ir_stack / vi_stack: [T, H, W] numpy
        # gt1_stack / gt2_stack: [T, H, W, 3] numpy (RGB) or None
        T, H, W = ir_stack.shape
        if self.crop_size is not None and self.phase == 'train':
            cs = self.crop_size
            if H < cs or W < cs:
                ir_stack = np.stack([cv2.resize(f, (max(cs, W), max(cs, H))) for f in ir_stack])
                vi_stack = np.stack([cv2.resize(f, (max(cs, W), max(cs, H))) for f in vi_stack])
                if gt1_stack is not None:
                    gt1_stack = np.stack([cv2.resize(f, (max(cs, W), max(cs, H))) for f in gt1_stack])
                if gt2_stack is not None:
                    gt2_stack = np.stack([cv2.resize(f, (max(cs, W), max(cs, H))) for f in gt2_stack])
                H, W = ir_stack.shape[1:]
            top = random.randint(0, H - cs)
            left = random.randint(0, W - cs)
            ir_stack = ir_stack[:, top:top + cs, left:left + cs]
            vi_stack = vi_stack[:, top:top + cs, left:left + cs]
            if gt1_stack is not None:
                gt1_stack = gt1_stack[:, top:top + cs, left:left + cs, :]
            if gt2_stack is not None:
                gt2_stack = gt2_stack[:, top:top + cs, left:left + cs, :]
        if self.use_flip and self.phase == 'train':
            if random.random() < 0.5:
                ir_stack = ir_stack[:, :, ::-1].copy()
                vi_stack = vi_stack[:, :, ::-1].copy()
                if gt1_stack is not None:
                    gt1_stack = gt1_stack[:, :, ::-1, :].copy()
                if gt2_stack is not None:
                    gt2_stack = gt2_stack[:, :, ::-1, :].copy()
            if random.random() < 0.5:
                ir_stack = ir_stack[:, ::-1, :].copy()
                vi_stack = vi_stack[:, ::-1, :].copy()
                if gt1_stack is not None:
                    gt1_stack = gt1_stack[:, ::-1, :, :].copy()
                if gt2_stack is not None:
                    gt2_stack = gt2_stack[:, ::-1, :, :].copy()
        if self.use_rot and self.phase == 'train':
            k = random.randint(0, 3)
            if k:
                ir_stack = np.rot90(ir_stack, k, axes=(1, 2)).copy()
                vi_stack = np.rot90(vi_stack, k, axes=(1, 2)).copy()
                if gt1_stack is not None:
                    gt1_stack = np.rot90(gt1_stack, k, axes=(1, 2)).copy()
                if gt2_stack is not None:
                    gt2_stack = np.rot90(gt2_stack, k, axes=(1, 2)).copy()
        return ir_stack, vi_stack, gt1_stack, gt2_stack

    def __getitem__(self, index):
        index = index % len(self.samples)
        sample = self.samples[index]
        seq, start, ir_names, vi_names = sample[:4]

        # Load IR and VI (grayscale)
        ir_list, vi_list = [], []
        for fn in ir_names:
            ir_list.append(_read_gray(os.path.join(self.dataroot_ir, seq, fn)))
        for fn in vi_names:
            vi_list.append(_read_gray(os.path.join(self.dataroot_vi, seq, fn)))
        ir_arr = np.stack(ir_list)  # [T,H,W]
        vi_arr = np.stack(vi_list)

        # Load GT1 and GT2 (RGB) if available
        gt1_arr, gt2_arr = None, None
        if self.dataroot_gt1 is not None and len(sample) > 4:
            gt1_names = sample[4]
            gt1_list = []
            for fn in gt1_names:
                gt1_list.append(_read_rgb(os.path.join(self.dataroot_gt1, seq, fn)))
            gt1_arr = np.stack(gt1_list)  # [T,H,W,3]
        if self.dataroot_gt2 is not None and len(sample) > 5:
            gt2_names = sample[5]
            gt2_list = []
            for fn in gt2_names:
                gt2_list.append(_read_rgb(os.path.join(self.dataroot_gt2, seq, fn)))
            gt2_arr = np.stack(gt2_list)  # [T,H,W,3]

        # Resize VI to match IR if needed
        if ir_arr.shape != vi_arr.shape:
            T, H, W = ir_arr.shape
            vi_arr = np.stack([cv2.resize(f, (W, H)) for f in vi_arr])

        # Resize GT to match IR if needed
        if gt1_arr is not None:
            T, H, W = ir_arr.shape
            if gt1_arr.shape[:3] != (T, H, W):
                gt1_arr = np.stack([cv2.resize(f, (W, H)) for f in gt1_arr])
        if gt2_arr is not None:
            T, H, W = ir_arr.shape
            if gt2_arr.shape[:3] != (T, H, W):
                gt2_arr = np.stack([cv2.resize(f, (W, H)) for f in gt2_arr])

        # Apply augmentations (same for all modalities)
        ir_arr, vi_arr, gt1_arr, gt2_arr = self._augment(ir_arr, vi_arr, gt1_arr, gt2_arr)

        # Convert to tensors
        ir_t = torch.from_numpy(ir_arr).unsqueeze(1).float()  # [T,1,H,W]
        vi_t = torch.from_numpy(vi_arr).unsqueeze(1).float()

        result = {
            'ir': ir_t,
            'vi': vi_t,
            'seq_name': seq,
            'frame_names': ir_names,
            'key': f"{seq}/{start:06d}",
        }

        # Add GT tensors if available
        if gt1_arr is not None:
            gt1_t = torch.from_numpy(gt1_arr).permute(0, 3, 1, 2).float()  # [T,3,H,W]
            result['gt1'] = gt1_t
        if gt2_arr is not None:
            gt2_t = torch.from_numpy(gt2_arr).permute(0, 3, 1, 2).float()  # [T,3,H,W]
            result['gt2'] = gt2_t

        return result
