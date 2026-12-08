"""Fusion losses for STRC-Fuse.

Adapted from a BasicSR-style fusion loss implementation (Fusion_loss):
  L_base =  int_weight      * L_intensity_max (|max(IR,VI) - F|)
          + consist_weight  * L_intensity_consist (|F-VI| + ir_compose*|F-IR|)
          + grad_weight     * L_gradient_max (Sobel x/y max)
          + ssim_weight     * (SSIM(VI,F) + ssim_ir_weight * SSIM(IR,F))
          + color_weight    * L_color (|Cb_f-Cb_vi|+|Cr_f-Cr_vi|)  [RGB visible only]

Works on video tensors of shape [B, T, C, H, W] by flattening time into batch.
Grayscale inputs automatically skip the color term.
"""
from math import exp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import LOSS_REGISTRY


# ---------------------------------------------------------------------------
# Color-space helpers
# ---------------------------------------------------------------------------
def _rgb2ycrcb(rgb):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


# ---------------------------------------------------------------------------
# Gradient operator (Sobel, fixed)
# ---------------------------------------------------------------------------
class _Gradient(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    def forward(self, x):
        # x: [N,1,H,W]
        x = F.pad(x, (1, 1, 1, 1), mode='replicate')
        return F.conv2d(x, self.sx).abs(), F.conv2d(x, self.sy).abs()


# ---------------------------------------------------------------------------
# SSIM (per-channel gray SSIM)
# ---------------------------------------------------------------------------
def _gauss_window(ws, sigma, device, dtype):
    g = torch.tensor([exp(-(x - ws // 2) ** 2 / float(2 * sigma ** 2)) for x in range(ws)],
                     device=device, dtype=dtype)
    g = g / g.sum()
    w2d = g[:, None] * g[None, :]
    return w2d.view(1, 1, ws, ws)


def _ssim(x, y, ws=11):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    w = _gauss_window(ws, 1.5, x.device, x.dtype)
    pad = ws // 2
    mux = F.conv2d(x, w, padding=pad)
    muy = F.conv2d(y, w, padding=pad)
    mux2, muy2, muxy = mux * mux, muy * muy, mux * muy
    sx2 = F.conv2d(x * x, w, padding=pad) - mux2
    sy2 = F.conv2d(y * y, w, padding=pad) - muy2
    sxy = F.conv2d(x * y, w, padding=pad) - muxy
    m = ((2 * muxy + C1) * (2 * sxy + C2)) / ((mux2 + muy2 + C1) * (sx2 + sy2 + C2))
    return m.mean()


# ---------------------------------------------------------------------------
# FusionBaseLoss
# ---------------------------------------------------------------------------
@LOSS_REGISTRY.register()
class FusionBaseLoss(nn.Module):
    """Combined fusion loss (intensity-max, intensity-consist, gradient-max,
    SSIM(F,IR)+SSIM(F,VI), and color on Cb/Cr when inputs are RGB).

    Supports either [B,T,C,H,W] (video) or [B,C,H,W] (image) tensors.
    Grayscale inputs automatically disable the color term.
    """

    def __init__(self,
                 int_weight=15.0,
                 consist_weight=1.0,
                 ssim_weight=1.0,
                 ssim_ir_weight=1.0,
                 ir_compose=0.5,
                 grad_weight=1.0,
                 # legacy short names for backward compatibility
                 lambda_int=None, lambda_grad=None, lambda_ssim=None,
                 lambda_color=None, lambda_consist=None, lambda_temp=0.0,
                 color_weight=None):
        super().__init__()
        # legacy keys override defaults if provided
        if lambda_int is not None:
            int_weight = lambda_int
        if lambda_grad is not None:
            grad_weight = lambda_grad
        if lambda_ssim is not None:
            ssim_weight = lambda_ssim
        if lambda_consist is not None:
            consist_weight = lambda_consist
        # color_weight / lambda_color accepted for backward compat but ignored

        self.int_w = int_weight
        self.consist_w = consist_weight
        self.ssim_w = ssim_weight
        self.ssim_ir_w = ssim_ir_weight
        self.ir_compose = ir_compose
        self.grad_w = grad_weight
        self.temp_w = lambda_temp

        self.grad = _Gradient()

    # ------------------------------------------------------------------
    @staticmethod
    def _flatten_time(x):
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            return x.reshape(B * T, C, H, W), (B, T)
        return x, None

    def forward(self, fused, ir, vi, gt1=None, gt2=None):
        """
        Args:
            fused: [B,T,C,H,W] or [B,C,H,W] - fused output
            ir: [B,T,1,H,W] or [B,1,H,W] - IR input (for fallback)
            vi: [B,T,1,H,W] or [B,1,H,W] - VI input (for fallback)
            gt1: [B,T,3,H,W] or [B,3,H,W] - first GT (optional)
            gt2: [B,T,3,H,W] or [B,3,H,W] - second GT (optional)

        If gt1 and gt2 are provided, use them as targets.
        Otherwise, fall back to using ir and vi as targets (original behavior).
        """
        f, tinfo = self._flatten_time(fused)
        i, _ = self._flatten_time(ir)
        v, _ = self._flatten_time(vi)

        # Use GT if provided, otherwise use IR/VI
        use_gt = (gt1 is not None and gt2 is not None)
        if use_gt:
            g1, _ = self._flatten_time(gt1)
            g2, _ = self._flatten_time(gt2)

        # luminance (Y) channel for intensity / gradient / SSIM terms
        if f.size(1) == 3:
            y_f, _, _ = _rgb2ycrcb(f)
        else:
            y_f = f

        if use_gt:
            # Extract Y channel from GT (RGB)
            if g1.size(1) == 3:
                y_g1, _, _ = _rgb2ycrcb(g1)
            else:
                y_g1 = g1
            if g2.size(1) == 3:
                y_g2, _, _ = _rgb2ycrcb(g2)
            else:
                y_g2 = g2
        else:
            # Use IR/VI as before
            if v.size(1) == 3:
                y_v, _, _ = _rgb2ycrcb(v)
            else:
                y_v = v
            if i.size(1) == 3:
                y_i, _, _ = _rgb2ycrcb(i)
            else:
                y_i = i

        if use_gt:
            # L_intensity: match GT1 and GT2
            l_int = F.l1_loss(y_f, y_g1) + F.l1_loss(y_f, y_g2)

            # L_consist: stay close to both GTs
            l_consist = F.l1_loss(y_f, y_g1) + self.ir_compose * F.l1_loss(y_f, y_g2)

            # L_gradient: match GT gradients
            gfx, gfy = self.grad(y_f)
            gg1x, gg1y = self.grad(y_g1)
            gg2x, gg2y = self.grad(y_g2)
            l_grad = F.l1_loss(gfx, torch.max(gg1x, gg2x)) + F.l1_loss(gfy, torch.max(gg1y, gg2y))

            # L_SSIM: with both GTs
            l_ssim = (1.0 - _ssim(y_g1, y_f)) + self.ssim_ir_w * (1.0 - _ssim(y_g2, y_f))
        else:
            # Original behavior: use IR/VI
            y_max = torch.max(y_v, y_i)
            l_int = F.l1_loss(y_f, y_max)
            l_consist = F.l1_loss(y_f, y_v) + self.ir_compose * F.l1_loss(y_f, y_i)
            gfx, gfy = self.grad(y_f)
            gvx, gvy = self.grad(y_v)
            gix, giy = self.grad(y_i)
            l_grad = F.l1_loss(gfx, torch.max(gvx, gix)) + F.l1_loss(gfy, torch.max(gvy, giy))
            l_ssim = (1.0 - _ssim(y_v, y_f)) + self.ssim_ir_w * (1.0 - _ssim(y_i, y_f))

        total = (self.int_w * l_int
                 + self.consist_w * l_consist
                 + self.grad_w * l_grad
                 + self.ssim_w * l_ssim)

        loss_dict = {
            'l_int': l_int.detach(),
            'l_consist': l_consist.detach(),
            'l_grad': l_grad.detach(),
            'l_ssim': l_ssim.detach(),
        }

        # optional temporal smoothness (off by default, kept for compatibility)
        if self.temp_w > 0 and tinfo is not None:
            B, T = tinfo
            if T > 1:
                f_bt = f.view(B, T, *f.shape[1:])
                l_temp = (f_bt[:, 1:] - f_bt[:, :-1]).abs().mean()
                total = total + self.temp_w * l_temp
                loss_dict['l_temp'] = l_temp.detach()

        return total, loss_dict
