"""VideoFusionModel: BasicSR-style model class for STRC-Fuse.

Supports: feed_data / optimize_parameters / test / nondist_validation /
save / get_current_visuals.

Training: L_total = L_base (FusionBaseLoss) + L_contrast (STRCContrastiveLoss)
Validation: saves fused frames, computes MMCI and TCPE metrics.
"""
import os
import sys
import numpy as np
import cv2
import torch
from collections import OrderedDict

from ..utils import MODEL_REGISTRY, ARCH_REGISTRY, LOSS_REGISTRY, get_root_logger

# Import MMCI and TCPE computation functions
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
try:
    from Metric_All import (
        compute_sequence_mmci_from_frames,
        compute_sequence_tcpe_from_frames,
    )
except ImportError:
    compute_sequence_mmci_from_frames = None
    compute_sequence_tcpe_from_frames = None


@MODEL_REGISTRY.register()
class VideoFusionModel:
    def __init__(self, opt):
        self.opt = opt
        self.is_train = opt.get('is_train', True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = get_root_logger()

        net_opt = dict(opt['network_g'])
        net_type = net_opt.pop('type')
        self.net_g = ARCH_REGISTRY.get(net_type)(**net_opt).to(self.device)

        if self.is_train:
            self._init_training()

        # For training, initialise the contrastive loss before loading a
        # checkpoint so its saved contrast_params are restored as well.
        path = opt.get('path', {}).get('pretrain_network_g', None)
        if path:
            self.load_network(path)

    # --------------- training init ---------------
    def _init_training(self):
        t_opt = self.opt['train']
        losses_opt = t_opt['losses']
        pix_opt = dict(losses_opt['pixel_opt'])
        pix_type = pix_opt.pop('type')
        self.pix_loss = LOSS_REGISTRY.get(pix_type)(**pix_opt).to(self.device)

        self.contrast_loss = None
        if 'contrast_opt' in losses_opt:
            c_opt = dict(losses_opt['contrast_opt'])
            c_type = c_opt.pop('type')
            # fill in_dim from network
            c_opt.setdefault('in_dim', self.opt['network_g'].get('contrast_feat_dim', 128))
            self.contrast_loss = LOSS_REGISTRY.get(c_type)(**c_opt).to(self.device)
        self.lambda_contrast = float(t_opt.get('lambda_contrast', 1.0))

        # curriculum learning schedule
        self.tec_start = int(t_opt.get('tec_start_iter', 0))
        self.c4_start = int(t_opt.get('c4_start_iter', 0))
        self.hn_start = int(t_opt.get('hn_start_iter', 0))
        self.contrast_warmup = int(t_opt.get('contrast_warmup_iter', 0))
        self.contrast_ramp = int(t_opt.get('contrast_ramp_iter', 1))

        params = list(self.net_g.parameters())
        if self.contrast_loss is not None:
            params += list(self.contrast_loss.parameters())
        opt_g = t_opt['optim_g']
        self.optimizer = torch.optim.Adam(
            params, lr=opt_g['lr'],
            betas=tuple(opt_g.get('betas', (0.9, 0.99))),
            weight_decay=opt_g.get('weight_decay', 0))

        sch = t_opt.get('scheduler', {})
        if sch.get('type') == 'MultiStepLR':
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=sch.get('milestones', [50000]),
                gamma=sch.get('gamma', 0.5))
        else:
            self.scheduler = None

        self.log_dict = {}

    # --------------- data/feed ---------------
    def feed_data(self, data):
        self.ir = data['ir'].to(self.device, non_blocking=True)
        self.vi = data['vi'].to(self.device, non_blocking=True)
        self.gt1 = data.get('gt1', None)
        self.gt2 = data.get('gt2', None)
        if self.gt1 is not None:
            self.gt1 = self.gt1.to(self.device, non_blocking=True)
        if self.gt2 is not None:
            self.gt2 = self.gt2.to(self.device, non_blocking=True)
        self.seq_name = data.get('seq_name', ['unknown'])
        self.frame_names = data.get('frame_names', None)

    # --------------- train step ---------------
    def optimize_parameters(self, current_iter):
        self.optimizer.zero_grad()
        self.fused, feat_dict = self.net_g(self.ir, self.vi)
        l_base, loss_dict = self.pix_loss(self.fused, self.ir, self.vi, self.gt1, self.gt2)
        total = l_base
        if self.contrast_loss is not None:
            # DEBUG: check feature gradient flow every 100 iters
            if current_iter % 100 == 0:
                ir_f = feat_dict['ir_feat']
                vi_f = feat_dict['vi_feat']
                fu_f = feat_dict['fused_feat']
                print(f"  [DEBUG iter {current_iter}] "
                      f"ir_feat.requires_grad={ir_f.requires_grad}, "
                      f"ir_feat.std={ir_f.std().item():.4f}, "
                      f"vi_feat.std={vi_f.std().item():.4f}, "
                      f"fu_feat.std={fu_f.std().item():.4f}")            # curriculum: gate each contrastive term on/off and ramp overall weight
            active = {
                'tec': current_iter >= self.tec_start,
                'c4': current_iter >= self.c4_start,
                'hn': current_iter >= self.hn_start,
            }
            # ramp factor after warmup
            if current_iter < self.contrast_warmup:
                ramp = 0.0
            else:
                ramp = min(1.0, (current_iter - self.contrast_warmup) /
                           max(1, self.contrast_ramp))
            l_ramped, l_always, c_dict = self.contrast_loss(
                feat_dict['ir_feat'], feat_dict['vi_feat'], feat_dict['fused_feat'],
                active=active, current_iter=current_iter)
            # DEBUG: check loss values every 100 iters
            if current_iter % 100 == 0:
                print(f"  [DEBUG iter {current_iter}] "
                      f"ramp={ramp:.3f}  l_tec={c_dict.get('l_tec',0):.4f}  "
                      f"l_c4={c_dict.get('l_c4',0):.4f}  "
                      f"l_reg={c_dict.get('l_reg',0):.4f}  "
                      f"l_hn={c_dict.get('l_hn',0):.4f}")
            total = total + self.lambda_contrast * (ramp * l_ramped + l_always)
            loss_dict.update(c_dict)
            loss_dict['l_contrast'] = (l_ramped + l_always).detach()
        total.backward()
        # gradient clipping to prevent numerical explosion
        torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), max_norm=1.0)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        loss_dict['l_total'] = total.detach()
        self.log_dict = {k: float(v.item()) if torch.is_tensor(v) else float(v)
                         for k, v in loss_dict.items()}

    def get_current_log(self):
        return self.log_dict

    def get_current_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    # --------------- test/inference ---------------
    @torch.no_grad()
    def test(self):
        self.net_g.eval()
        self.fused, _ = self.net_g(self.ir, self.vi)
        self.net_g.train()

    def get_current_visuals(self):
        return {
            'ir': self.ir.detach().cpu(),
            'vi': self.vi.detach().cpu(),
            'fused': self.fused.detach().cpu(),
        }

    # --------------- validation ---------------
    @torch.no_grad()
    def nondist_validation(self, dataloader, current_iter, tb_logger=None, save_img=True):
        self.net_g.eval()
        vis_root = self.opt['path']['visualization']

        # Collect frames per sequence for MMCI/TCPE computation
        seq_frames = {}  # seq_name -> list of (V, R, F) tuples
        saved_seqs = {}  # Track saved frame names to deduplicate

        for data in dataloader:
            self.feed_data(data)
            fused, _ = self.net_g(self.ir, self.vi)
            self.fused = fused
            seq = data['seq_name'][0] if isinstance(data['seq_name'], list) else data['seq_name']
            key = data['key'][0] if isinstance(data['key'], list) else data['key']

            fused_np = fused[0].cpu().numpy()  # [T,C,H,W]
            ir_np = self.ir[0].cpu().numpy()
            vi_np = self.vi[0].cpu().numpy()
            T, C = fused_np.shape[:2]

            # Convert to grayscale for metrics
            if C == 3:
                # RGB to grayscale: Y = 0.299*R + 0.587*G + 0.114*B
                fused_gray = 0.299 * fused_np[:, 0] + 0.587 * fused_np[:, 1] + 0.114 * fused_np[:, 2]  # [T,H,W]
            else:
                fused_gray = fused_np[:, 0]  # [T,H,W]

            # Collect frames for MMCI/TCPE (V, R, F as grayscale [H,W])
            if seq not in seq_frames:
                seq_frames[seq] = []
            for t in range(T):
                V = vi_np[t, 0]  # [H,W]
                R = ir_np[t, 0]  # [H,W]
                F = fused_gray[t]  # [H,W]
                seq_frames[seq].append((V, R, F))

            # Save images
            if save_img:
                for t in range(T):
                    out_dir = os.path.join(vis_root, seq)
                    os.makedirs(out_dir, exist_ok=True)
                    if self.frame_names is not None:
                        try:
                            orig_name = self.frame_names[t][0]
                            if seq not in saved_seqs:
                                saved_seqs[seq] = set()
                            if orig_name not in saved_seqs[seq]:
                                saved_seqs[seq].add(orig_name)
                                name = orig_name
                                if not name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                                    name = name + '.jpg'
                                else:
                                    name = name.rsplit('.', 1)[0] + '.jpg'

                                if C == 3:
                                    img_rgb = fused_np[t].transpose(1, 2, 0)  # [H,W,3]
                                    img_bgr = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                                    cv2.imwrite(os.path.join(out_dir, name), img_bgr)
                                else:
                                    cv2.imwrite(os.path.join(out_dir, name),
                                                np.clip(fused_np[t, 0] * 255, 0, 255).astype(np.uint8))
                        except Exception:
                            pass
                    else:
                        name = f"{key.replace('/', '_')}_{t:03d}.jpg"
                        if C == 3:
                            img_rgb = fused_np[t].transpose(1, 2, 0)
                            img_bgr = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                            cv2.imwrite(os.path.join(out_dir, name), img_bgr)
                        else:
                            cv2.imwrite(os.path.join(out_dir, name),
                                        np.clip(fused_np[t, 0] * 255, 0, 255).astype(np.uint8))

        # Compute MMCI and TCPE for each sequence
        metrics = {'MMCI': [], 'TCPE': []}
        if compute_sequence_mmci_from_frames is not None and compute_sequence_tcpe_from_frames is not None:
            for seq_name, frames in seq_frames.items():
                if len(frames) < 2:
                    continue
                try:
                    # MMCI
                    mmci_result = compute_sequence_mmci_from_frames(
                        frames=frames,
                        patch_size=5,
                        sigma=1.0,
                        lambda_alpha=0.5,
                        eps=1e-6,
                        scale=10.0
                    )
                    metrics['MMCI'].append(mmci_result['MMCI'])

                    # TCPE
                    if len(frames) >= 5:
                        tcpe_result = compute_sequence_tcpe_from_frames(
                            frames=frames,
                            window_size=5,
                            patch_size=5,
                            sigma=0.0,
                            stride=1,
                            eps=1e-6,
                            scale=1.0
                        )
                        metrics['TCPE'].append(tcpe_result['TCPE'])
                except Exception as e:
                    self.logger.warning(f"Failed to compute metrics for {seq_name}: {e}")

        # Average metrics
        avg_mmci = float(np.mean(metrics['MMCI'])) if metrics['MMCI'] else 0.0
        avg_tcpe = float(np.mean(metrics['TCPE'])) if metrics['TCPE'] else 0.0

        msg = f"[val iter {current_iter}] MMCI:{avg_mmci:.6f} TCPE:{avg_tcpe:.6f}"
        self.logger.info(msg)
        self.net_g.train()
        return {'MMCI': avg_mmci, 'TCPE': avg_tcpe}

    # --------------- save/load ---------------
    def save(self, epoch, current_iter):
        out = os.path.join(self.opt['path']['models'], f'net_g_{current_iter}.pth')
        sd = {'params': self.net_g.state_dict()}
        if self.contrast_loss is not None:
            sd['contrast_params'] = self.contrast_loss.state_dict()
        torch.save(sd, out)
        self.logger.info(f"saved checkpoint to {out}")

        # also save optimizer / scheduler state separately for clean resume
        if self.optimizer is not None:
            opt_out = os.path.join(self.opt['path']['models'], f'optimizer_{current_iter}.pth')
            opt_state = {'optimizer': self.optimizer.state_dict()}
            if self.scheduler is not None:
                opt_state['scheduler'] = self.scheduler.state_dict()
            torch.save(opt_state, opt_out)
            self.logger.info(f"saved optimizer state to {opt_out}")

    def load_network(self, path):
        sd = torch.load(path, map_location=self.device)
        if isinstance(sd, dict) and 'params' in sd:
            self.net_g.load_state_dict(sd['params'], strict=self.opt.get('path', {}).get('strict_load_g', True))
            if 'contrast_params' in sd and getattr(self, 'contrast_loss', None) is not None:
                self.contrast_loss.load_state_dict(sd['contrast_params'], strict=False)
        else:
            self.net_g.load_state_dict(sd, strict=False)
        self.logger.info(f"loaded checkpoint from {path}")
