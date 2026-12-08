import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import ARCH_REGISTRY

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def _tk(k):
    return (k, 3, 3)

class DepthwiseSeparableConv3D(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv3d(c_in, c_in, kernel_size, stride, padding, groups=c_in)
        self.pointwise = nn.Conv3d(c_in, c_out, 1)
        self.act = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x):
        return self.act(self.pointwise(self.depthwise(x)))

class LightResBlock3D(nn.Module):
    def __init__(self, c, tks=3):
        super().__init__()
        k = _tk(tks)
        p = (tks // 2, 1, 1)
        self.conv1 = DepthwiseSeparableConv3D(c, c, k, 1, p)
        self.conv2 = nn.Conv3d(c, c, 1)
        self.act = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))

class DownBlock3D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.act = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x):
        return self.act(self.conv(x))

class UpBlock3D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, (1, 3, 3), 1, (0, 1, 1))
        self.act = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode='trilinear', align_corners=True)
        return self.act(self.conv(x))

class LightStage(nn.Module):
    def __init__(self, c, depth, tks=3):
        super().__init__()
        self.blocks = nn.Sequential(*[LightResBlock3D(c, tks=tks) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(x)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
class LightCrossModalInteraction(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ch_fc = nn.Sequential(
            nn.Conv3d(c * 2, c // 2, 1),
            nn.GELU(),
            nn.Conv3d(c // 2, c * 2, 1)
        )
        self.sp_gate = nn.Conv3d(c * 2, 1, (1, 3, 3), 1, (0, 1, 1))
        self.cross_ir = nn.Conv3d(c, c, 1)
        self.cross_vi = nn.Conv3d(c, c, 1)

    def forward(self, f_ir, f_vi):
        cat = torch.cat([f_ir, f_vi], dim=1)

        ca = F.adaptive_avg_pool3d(cat, 1)
        ca = torch.sigmoid(self.ch_fc(ca))
        c_ir, c_vi = ca.chunk(2, dim=1)
        f_ir_c = f_ir * c_ir
        f_vi_c = f_vi * c_vi

        gate = torch.sigmoid(self.sp_gate(cat))

        ir_new = f_ir_c + gate * self.cross_vi(f_vi_c)
        vi_new = f_vi_c + gate * self.cross_ir(f_ir_c)

        return ir_new, vi_new

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
class LightTemporalAggregation(nn.Module):
    def __init__(self, c, tks=5):
        super().__init__()
        p = (tks // 2, 0, 0)
        self.dw = nn.Conv3d(c, c, (tks, 1, 1), 1, p, groups=c)
        self.pw = nn.Conv3d(c, c, 1)

    def forward(self, x):
        return x + self.pw(self.dw(x))

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
class LightFusionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv3d(c * 2, c, 1)
        self.gate = nn.Sequential(
            nn.Conv3d(c * 2, c, 1),
            nn.Sigmoid()
        )
        self.refine = LightResBlock3D(c)

    def forward(self, f_ir, f_vi):
        cat = torch.cat([f_ir, f_vi], dim=1)
        g = self.gate(cat)
        fused = self.conv(cat)
        fused = fused * g + (1 - g) * 0.5 * (f_ir + f_vi)
        return self.refine(fused)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
@ARCH_REGISTRY.register()
class STRCFuseNetLite(nn.Module):
    def __init__(self,
                 in_channels=1,
                 base_channels=20,  
                 depths=(2, 2, 2),  
                 temporal_kernel_size=3,
                 use_cross_modal_interaction=True,
                 use_temporal_attention=True,
                 use_residual_prediction=True,
                 return_feats=True,
                 contrast_feat_dim=128,
                 in_ch=None, num_feat=None, num_blocks=None):
        super().__init__()

        if in_ch is not None:
            in_channels = in_ch
        if num_feat is not None:
            base_channels = num_feat
        if num_blocks is not None:
            depths = (max(1, num_blocks // 3),) * 3

        C = base_channels
        self.use_cmi = use_cross_modal_interaction
        self.use_ta = use_temporal_attention
        self.use_res = use_residual_prediction
        self.return_feats = return_feats

        tks = temporal_kernel_size

        self.stem_ir = DepthwiseSeparableConv3D(in_channels, C, _tk(tks), 1, (tks // 2, 1, 1))
        self.stem_vi = DepthwiseSeparableConv3D(in_channels, C, _tk(tks), 1, (tks // 2, 1, 1))

        # Stage 1 (C)
        self.s1_ir = LightStage(C, depths[0], tks=tks)
        self.s1_vi = LightStage(C, depths[0], tks=tks)
        self.cmi1 = LightCrossModalInteraction(C) if use_cross_modal_interaction else None

        # Stage 2 (2C)
        self.d1_ir = DownBlock3D(C, 2 * C)
        self.d1_vi = DownBlock3D(C, 2 * C)
        self.s2_ir = LightStage(2 * C, depths[1], tks=tks)
        self.s2_vi = LightStage(2 * C, depths[1], tks=tks)
        self.cmi2 = LightCrossModalInteraction(2 * C) if use_cross_modal_interaction else None

        # Stage 3 (4C) - bottleneck
        self.d2_ir = DownBlock3D(2 * C, 4 * C)
        self.d2_vi = DownBlock3D(2 * C, 4 * C)
        self.s3_ir = LightStage(4 * C, depths[2], tks=tks)
        self.s3_vi = LightStage(4 * C, depths[2], tks=tks)
        self.cmi3 = LightCrossModalInteraction(4 * C) if use_cross_modal_interaction else None

        if use_temporal_attention:
            self.ta_s1 = LightTemporalAggregation(C, tks=5)
            self.ta_s2 = LightTemporalAggregation(2 * C, tks=5)
            self.ta_s3 = LightTemporalAggregation(4 * C, tks=5)

        self.fuse_s1 = LightFusionBlock(C)
        self.fuse_s2 = LightFusionBlock(2 * C)
        self.fuse_s3 = LightFusionBlock(4 * C)

        self.up2 = UpBlock3D(4 * C, 2 * C)
        self.dec2 = nn.Sequential(LightResBlock3D(2 * C, tks=tks), LightResBlock3D(2 * C, tks=tks))
        self.up1 = UpBlock3D(2 * C, C)
        self.dec1 = nn.Sequential(LightResBlock3D(C, tks=tks), LightResBlock3D(C, tks=tks))

        self.out_conv = nn.Conv3d(C, 1, (1, 3, 3), 1, (0, 1, 1))
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

        self.proj_ir = nn.Conv3d(C, contrast_feat_dim, 1)
        self.proj_vi = nn.Conv3d(C, contrast_feat_dim, 1)
        self.proj_f = nn.Conv3d(C, contrast_feat_dim, 1)

    @staticmethod
    def _to_cthw(x):
        return x.permute(0, 2, 1, 3, 4).contiguous()

    @staticmethod
    def _to_tchw(x):
        return x.permute(0, 2, 1, 3, 4).contiguous()

    def forward(self, ir, vi, return_feats=None):
        if return_feats is None:
            return_feats = self.return_feats

        assert ir.dim() == 5 and vi.dim() == 5, "expect [B,T,C,H,W]"
        ir_c = self._to_cthw(ir)
        vi_c = self._to_cthw(vi)

        # Padding
        _, _, _, h, w = ir_c.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h or pad_w:
            ir_c = F.pad(ir_c, (0, pad_w, 0, pad_h))
            vi_c = F.pad(vi_c, (0, pad_w, 0, pad_h))

        # Stems
        f_ir = self.stem_ir(ir_c)
        f_vi = self.stem_vi(vi_c)

        # Stage 1
        f_ir = self.s1_ir(f_ir)
        f_vi = self.s1_vi(f_vi)
        if self.cmi1 is not None:
            f_ir, f_vi = self.cmi1(f_ir, f_vi)
        if self.use_ta:
            f_ir = self.ta_s1(f_ir)
            f_vi = self.ta_s1(f_vi)
        s1_ir, s1_vi = f_ir, f_vi

        # Stage 2
        f_ir = self.s2_ir(self.d1_ir(f_ir))
        f_vi = self.s2_vi(self.d1_vi(f_vi))
        if self.cmi2 is not None:
            f_ir, f_vi = self.cmi2(f_ir, f_vi)
        if self.use_ta:
            f_ir = self.ta_s2(f_ir)
            f_vi = self.ta_s2(f_vi)
        s2_ir, s2_vi = f_ir, f_vi

        # Stage 3
        f_ir = self.s3_ir(self.d2_ir(f_ir))
        f_vi = self.s3_vi(self.d2_vi(f_vi))
        if self.cmi3 is not None:
            f_ir, f_vi = self.cmi3(f_ir, f_vi)
        if self.use_ta:
            f_ir = self.ta_s3(f_ir)
            f_vi = self.ta_s3(f_vi)
        s3_ir, s3_vi = f_ir, f_vi

        fuse3 = self.fuse_s3(s3_ir, s3_vi)
        fuse2 = self.fuse_s2(s2_ir, s2_vi)
        fuse1 = self.fuse_s1(s1_ir, s1_vi)

        d = self.up2(fuse3) + fuse2
        d = self.dec2(d)
        d = self.up1(d) + fuse1
        d = self.dec1(d)

        residual = torch.tanh(self.out_conv(d))
        if self.use_res:
            base = 0.5 * (ir_c + vi_c)
            fused_c = (base + residual).clamp(0.0, 1.0)
        else:
            fused_c = torch.sigmoid(residual)

        fused = self._to_tchw(fused_c)
        if pad_h or pad_w:
            fused = fused[:, :, :, :h, :w]

        feat_dict = {
            'ir_feat': self.proj_ir(s1_ir),
            'vi_feat': self.proj_vi(s1_vi),
            'fused_feat': self.proj_f(d),
            'ir_feats_ms': [s1_ir, s2_ir, s3_ir],
            'vi_feats_ms': [s1_vi, s2_vi, s3_vi],
            'fused_feats_ms': [fuse1, fuse2, fuse3],
        }
        return fused, feat_dict
