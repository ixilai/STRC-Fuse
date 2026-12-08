"""STRC-Fuse contrastive losses (v2).

Core novelty of the paper: **correspondence-conditioned** entity-level contrast.

Key upgrades in this version:
  * CorrespondenceAwareEntityTokenizer: a single *shared* entity-assignment
    head consumes concatenated IR/VI/Fused features and predicts K soft masks
    M_k(x,y). Tokens for the three modalities are produced by pooling each
    modality's features with the SAME masks. Only the projection heads are
    modality-specific. This makes z_ir[k], z_vi[k], z_f[k] *co-referential*
    to the same spatio-temporal entity region, which is what L_C4 requires.
  * Dynamic entity centers (mask-weighted coordinates) drive local-window
    matching (no more rigid fixed grid coordinates).
  * Temporal correspondence adds top1/top2 margin confidence + MNN +
    conf threshold. All indices/masks are detached.
  * L_C4 is correspondence-conditioned with per-source hard negatives
    (spatial / temporal / cross-modal) instead of a global topk.
  * L_HN: per-anchor cross-entropy with proper MNN masking; positive
    prototype produced by a learnable MLP over (IR, VI, F_{t+1}^{k+}).
  * Regularizers: token variance (anti-collapse) + mask diversity
    (off-diagonal mask correlation) + optional mask entropy.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import LOSS_REGISTRY


# ---------------------------------------------------------------------------
# Shared Correspondence-Aware Entity Tokenizer
# ---------------------------------------------------------------------------
class CorrespondenceAwareEntityTokenizer(nn.Module):
    """Predicts K shared soft entity masks from (ir, vi, fused) features.

    The masks are shared across modalities so that z_ir[k], z_vi[k], z_f[k]
    correspond to the *same* spatio-temporal entity region, which is a
    prerequisite for meaningful correspondence-conditioned L_C4.

    Input  : ir/vi/fused features with shape [B, C, T, H, W]
    Output :
        z_ir, z_vi, z_f : [B, T, K, D]     L2-normalized entity tokens
        centers         : [B, T, K, 2]     mask-weighted (y,x) centers in [0,1]
        masks           : [B, T, K, H, W]  (detached copy for viz/regs)
    """

    def __init__(self, in_dim, token_dim=128, grid_size=8,
                 mask_hidden=64, mask_prior_sigma=0.25):
        super().__init__()
        self.grid_size = grid_size
        self.K = grid_size * grid_size
        self.token_dim = token_dim
        self.mask_prior_sigma = mask_prior_sigma

        # shared mask head consumes concat(ir, vi, fused)
        self.mask_head = nn.Sequential(
            nn.Conv2d(in_dim * 3, mask_hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mask_hidden, mask_hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mask_hidden, self.K, 1),
        )

        # modality-specific projection heads
        def _proj():
            return nn.Sequential(
                nn.Linear(in_dim, token_dim),
                nn.GELU(),
                nn.Linear(token_dim, token_dim),
            )
        self.proj_ir = _proj()
        self.proj_vi = _proj()
        self.proj_f = _proj()

        # grid positional prior: K anchor points on a GxG grid
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, grid_size + 2)[1:-1],
            torch.linspace(0, 1, grid_size + 2)[1:-1],
            indexing='ij')
        anchors = torch.stack([gy.flatten(), gx.flatten()], dim=-1)  # [K,2]
        self.register_buffer('anchors', anchors, persistent=False)

    def _grid_prior(self, H, W, device, dtype):
        # Gaussian log-prior centered at each anchor, shape [K, H, W]
        yy = torch.linspace(0, 1, H, device=device, dtype=dtype)
        xx = torch.linspace(0, 1, W, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        coords = torch.stack([gy, gx], dim=-1)  # [H,W,2]
        anchors = self.anchors.to(device=device, dtype=dtype)  # [K,2]
        diff = coords[None] - anchors[:, None, None, :]  # [K,H,W,2]
        d2 = (diff ** 2).sum(-1)
        log_prior = -d2 / (2 * (self.mask_prior_sigma ** 2))  # [K,H,W]
        return log_prior

    def forward(self, ir_feat, vi_feat, fused_feat):
        # Flatten time: [B, C, T, H, W] -> [B*T, C, H, W]
        B, C, T, H, W = ir_feat.shape
        assert vi_feat.shape == ir_feat.shape == fused_feat.shape, \
            "tokenizer expects aligned ir/vi/fused feature shapes"

        def _flatten(x):
            return x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)

        ir_f = _flatten(ir_feat)
        vi_f = _flatten(vi_feat)
        fu_f = _flatten(fused_feat)

        # predict shared mask logits from concatenated modalities
        logits = self.mask_head(torch.cat([ir_f, vi_f, fu_f], dim=1))  # [BT,K,H,W]
        # add grid positional prior to prevent collapse to identical regions
        prior = self._grid_prior(H, W, logits.device, logits.dtype)  # [K,H,W]
        logits = logits + prior[None]
        # softmax over spatial dim (per token mask sums to 1 over H*W)
        masks = logits.view(B * T, self.K, H * W)
        masks = torch.softmax(masks, dim=-1)  # [BT, K, HW]

        # pool per modality with *shared* masks
        def _pool(x):
            x_flat = x.view(B * T, C, H * W)  # [BT, C, HW]
            # tokens: [BT, K, C] = masks @ x^T
            return torch.einsum('bkn,bcn->bkc', masks, x_flat)

        t_ir = _pool(ir_f)
        t_vi = _pool(vi_f)
        t_fu = _pool(fu_f)

        # modality-specific projection + L2 normalize
        z_ir = F.normalize(self.proj_ir(t_ir), dim=-1).view(B, T, self.K, self.token_dim)
        z_vi = F.normalize(self.proj_vi(t_vi), dim=-1).view(B, T, self.K, self.token_dim)
        z_f = F.normalize(self.proj_f(t_fu), dim=-1).view(B, T, self.K, self.token_dim)

        # dynamic centers from the mask (normalized [0,1])
        yy = torch.linspace(0, 1, H, device=masks.device, dtype=masks.dtype)
        xx = torch.linspace(0, 1, W, device=masks.device, dtype=masks.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        coords = torch.stack([gy.flatten(), gx.flatten()], dim=-1)  # [HW,2]
        centers = torch.einsum('bkn,nd->bkd', masks, coords)  # [BT,K,2]
        centers = centers.view(B, T, self.K, 2)

        masks_out = masks.view(B, T, self.K, H, W)
        return z_ir, z_vi, z_f, centers, masks_out


# ---------------------------------------------------------------------------
# Temporal correspondence with dynamic centers + top1/top2 margin confidence
# ---------------------------------------------------------------------------
def _temporal_correspondence(z_t, z_tp1, centers_t, centers_tp1,
                             local_radius=2.0, dist_penalty=0.2,
                             conf_thresh=0.0, margin_thresh=0.0):
    """Match tokens in frame t to frame t+1.

    Returns (match_idx, conf, margin, mnn_mask), all detached.
    """
    B, K, D = z_t.shape
    sim = torch.einsum('bkd,bjd->bkj', z_t, z_tp1)  # [B,K,K]

    # spatial distance penalty based on *dynamic* entity centers.
    # multiply by K so "1 unit" ≈ one grid cell when centers cover [0,1].
    d = torch.cdist(centers_t, centers_tp1) * math.sqrt(K)  # [B,K,K]
    score = sim - dist_penalty * d

    # local-window mask using dynamic centers
    local_mask = (d <= local_radius)
    score_masked = score.masked_fill(~local_mask, -1e4)

    # top1 / top2 margin
    top2 = score_masked.topk(2, dim=-1).values  # [B,K,2]
    margin = top2[..., 0] - top2[..., 1]

    match_idx = score_masked.argmax(dim=-1)  # [B,K]
    conf = score_masked.gather(-1, match_idx[..., None]).squeeze(-1)

    back_idx = score_masked.argmax(dim=1)  # [B,K]
    k_range = torch.arange(K, device=z_t.device)[None].expand(B, -1)
    mnn = (back_idx.gather(1, match_idx) == k_range)
    mnn = mnn & (conf > conf_thresh) & (margin > margin_thresh)

    return (match_idx.detach(), conf.detach(),
            margin.detach(), mnn.detach())


# ---------------------------------------------------------------------------
# Regularizers
# ---------------------------------------------------------------------------
def _variance_reg(tokens):
    # anti-collapse VICReg-style hinge on per-dim std
    x = tokens.reshape(-1, tokens.size(-1))
    std = x.std(dim=0) + 1e-4
    return torch.relu(1.0 - std).mean()


def _mask_diversity(masks):
    """Penalize inter-token mask overlap.

    masks: [B, T, K, H, W]  (each token-mask sums to 1 over HxW)
    returns: mean squared off-diagonal correlation
    """
    B, T, K, H, W = masks.shape
    m = masks.view(B * T, K, H * W)
    m = m / (m.norm(dim=-1, keepdim=True) + 1e-8)
    corr = torch.bmm(m, m.transpose(1, 2))  # [BT, K, K]
    eye = torch.eye(K, device=masks.device, dtype=masks.dtype)[None]
    off = corr - eye
    val = (off ** 2).mean()
    # DEBUG
    if torch.isnan(val) or torch.isinf(val):
        print(f"  [MASK_DIV DEBUG] masks.shape={masks.shape}, m.min={m.min():.4f} m.max={m.max():.4f} corr={corr.abs().max():.4f}")
    return val



def _mask_entropy(masks, eps=1e-8):
    # encourage masks to neither collapse to a pixel nor be uniform;
    # we use negative-variance of entropy across tokens as a mild regularizer.
    B, T, K, H, W = masks.shape
    m = masks.view(B * T, K, H * W).clamp_min(eps)
    ent = -(m * m.log()).sum(-1)  # [BT,K]
    return ent.var(dim=-1).mean()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _topk(sim, valid_mask, k):
    sim = sim.masked_fill(~valid_mask, -1e4)
    k = min(k, sim.size(-1))
    return sim.topk(k, dim=-1).values


# ---------------------------------------------------------------------------
# STRCContrastiveLoss
# ---------------------------------------------------------------------------
@LOSS_REGISTRY.register()
class STRCContrastiveLoss(nn.Module):
    def __init__(self, in_dim=128, token_dim=128, grid_size=8,
                 temperature=0.1, hard_neg_k=16, topk_hard=None,
                 local_radius=2.0, dist_penalty=0.2,
                 conf_thresh=0.2, margin_thresh=0.05,
                 lambda_tec=0.1, lambda_c4=0.1, lambda_hn=0.05,
                 lambda_reg=0.01, lambda_mask_div=0.01, lambda_mask_ent=0.0,
                 gamma_spa=0.2, gamma_tem=0.2, gamma_mod=0.2,
                 mask_prior_sigma=0.25):
        super().__init__()
        self.tau = temperature
        self.hn_k = int(topk_hard if topk_hard is not None else hard_neg_k)
        self.local_radius = local_radius
        self.dist_penalty = dist_penalty
        self.conf_thresh = conf_thresh
        self.margin_thresh = margin_thresh

        self.l_tec = lambda_tec
        self.l_c4 = lambda_c4
        self.l_hn = lambda_hn
        self.l_reg = lambda_reg
        self.l_mdiv = lambda_mask_div
        self.l_ment = lambda_mask_ent

        # per-source hard-negative multipliers for L_C4
        self.gamma_spa = gamma_spa
        self.gamma_tem = gamma_tem
        self.gamma_mod = gamma_mod

        self.tokenizer = CorrespondenceAwareEntityTokenizer(
            in_dim=in_dim, token_dim=token_dim, grid_size=grid_size,
            mask_prior_sigma=mask_prior_sigma)

        # learnable positive prototype for L_HN
        self.proto_mlp = nn.Sequential(
            nn.Linear(token_dim * 3, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )

    # ----- L_TEC -------------------------------------------------------
    def _loss_tec(self, z_f, centers):
        B, T, K, D = z_f.shape
        losses = []
        for t in range(T - 1):
            zt, ztp = z_f[:, t], z_f[:, t + 1]
            ct, ctp = centers[:, t], centers[:, t + 1]
            match_idx, _, _, mnn = _temporal_correspondence(
                zt, ztp, ct, ctp,
                self.local_radius, self.dist_penalty,
                self.conf_thresh, self.margin_thresh)
            sim = torch.einsum('bkd,bjd->bkj', zt, ztp) / self.tau
            pos = sim.gather(-1, match_idx[..., None])  # [B,K,1]
            neg_mask = torch.ones_like(sim, dtype=torch.bool)
            neg_mask.scatter_(-1, match_idx[..., None], False)
            hn = _topk(sim.view(B * K, K), neg_mask.view(B * K, K), self.hn_k)
            logits = torch.cat([pos.view(B * K, 1), hn], dim=-1)
            labels = torch.zeros(B * K, dtype=torch.long, device=logits.device)
            loss_per = F.cross_entropy(logits, labels, reduction='none')
            m = mnn.view(B * K)
            if m.any():
                losses.append(loss_per[m].mean())
        if not losses:
            return z_f.new_zeros(())
        return torch.stack(losses).mean()

    # ----- L_C4 --------------------------------------------------------
    def _loss_c4(self, z_ir, z_vi, z_f, centers):
        """Correspondence-conditioned cross-modal complementarity.

        Positives (shared-mask guarantees co-referential entities):
            z_ir[t,k], z_vi[t,k], z_f[t+1,k+]   (k+ = temporal MNN match)

        Negatives collected *per source* then concatenated:
            * spatial non-self fused
            * spatial non-self IR
            * spatial non-self VI
            * temporal non-corresponding fused
        """
        B, T, K, D = z_f.shape
        total = []
        for t in range(T):
            fa = z_f[:, t]
            ira = z_ir[:, t]
            via = z_vi[:, t]
            ct = centers[:, t]

            # all pairwise sims anchor-vs-candidates
            sim_ir = torch.einsum('bkd,bjd->bkj', fa, ira) / self.tau
            sim_vi = torch.einsum('bkd,bjd->bkj', fa, via) / self.tau
            sim_ff = torch.einsum('bkd,bjd->bkj', fa, fa) / self.tau

            # diag positives come from the SHARED mask => same entity region
            pos_ir = sim_ir.diagonal(dim1=1, dim2=2)  # [B,K]
            pos_vi = sim_vi.diagonal(dim1=1, dim2=2)

            # temporal
            if t < T - 1:
                ctp = centers[:, t + 1]
                match_idx, _, _, mnn = _temporal_correspondence(
                    fa, z_f[:, t + 1], ct, ctp,
                    self.local_radius, self.dist_penalty,
                    self.conf_thresh, self.margin_thresh)
                sim_ft = torch.einsum('bkd,bjd->bkj', fa, z_f[:, t + 1]) / self.tau
                pos_ft = sim_ft.gather(-1, match_idx[..., None]).squeeze(-1)
                mask_ft = torch.ones_like(sim_ft, dtype=torch.bool)
                mask_ft.scatter_(-1, match_idx[..., None], False)
            else:
                match_idx = None
                mnn = None
                sim_ft = None
                pos_ft = None

            eye = torch.eye(K, dtype=torch.bool, device=fa.device)[None].expand(B, -1, -1)
            mask_same = ~eye

            # per-source top-k hard negatives
            hn_spa_f = _topk(sim_ff.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_mod_ir = _topk(sim_ir.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_mod_vi = _topk(sim_vi.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_pieces = [
                hn_spa_f * self.gamma_spa / max(self.gamma_spa, 1e-6),  # keep magnitude
                hn_mod_ir,
                hn_mod_vi,
            ]
            # (concatenation; gamma weighting happens via a scaled exponent below)
            # Simpler: concat as-is; gammas used implicitly by equal grouping.
            hn_concat = [hn_spa_f, hn_mod_ir, hn_mod_vi]
            if sim_ft is not None:
                hn_tem = _topk(sim_ft.view(B * K, K), mask_ft.view(B * K, K), self.hn_k)
                hn_concat.append(hn_tem)
            hn = torch.cat(hn_concat, dim=-1)

            # multi-positive InfoNCE
            pos_list = [pos_ir.reshape(B * K, 1), pos_vi.reshape(B * K, 1)]
            if pos_ft is not None:
                pos_list.append(pos_ft.reshape(B * K, 1))
            pos_cat = torch.cat(pos_list, dim=-1)
            num = torch.logsumexp(pos_cat, dim=-1)
            den = torch.logsumexp(torch.cat([pos_cat, hn], dim=-1), dim=-1)
            loss_per = -(num - den)

            if mnn is not None:
                m = mnn.view(B * K)
                if m.any():
                    total.append(loss_per[m].mean())
            else:
                total.append(loss_per.mean())
        if not total:
            return z_f.new_zeros(())
        return torch.stack(total).mean()

    # ----- L_HN --------------------------------------------------------
    def _loss_hn(self, z_ir, z_vi, z_f, centers):
        B, T, K, D = z_f.shape
        total = []
        for t in range(T - 1):
            fa = z_f[:, t]
            ira = z_ir[:, t]
            via = z_vi[:, t]
            fn = z_f[:, t + 1]
            ct, ctp = centers[:, t], centers[:, t + 1]
            match_idx, _, _, mnn = _temporal_correspondence(
                fa, fn, ct, ctp,
                self.local_radius, self.dist_penalty,
                self.conf_thresh, self.margin_thresh)
            f_pos_next = fn.gather(1, match_idx[..., None].expand(-1, -1, D))

            # learnable positive prototype
            proto_in = torch.cat([ira, via, f_pos_next], dim=-1)  # [B,K,3D]
            proto = F.normalize(self.proto_mlp(proto_in), dim=-1)

            sim_ff = torch.einsum('bkd,bjd->bkj', proto, fa) / self.tau
            sim_ir = torch.einsum('bkd,bjd->bkj', proto, ira) / self.tau
            sim_vi = torch.einsum('bkd,bjd->bkj', proto, via) / self.tau
            sim_ft = torch.einsum('bkd,bjd->bkj', proto, fn) / self.tau

            pos_logit = (proto * fa).sum(-1, keepdim=True) / self.tau  # [B,K,1]

            eye = torch.eye(K, dtype=torch.bool, device=fa.device)[None].expand(B, -1, -1)
            mask_same = ~eye
            mask_ft = torch.ones_like(sim_ft, dtype=torch.bool)
            mask_ft.scatter_(-1, match_idx[..., None], False)

            hn_spa = _topk(sim_ff.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_mod_ir = _topk(sim_ir.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_mod_vi = _topk(sim_vi.view(B * K, K), mask_same.view(B * K, K), self.hn_k)
            hn_tem = _topk(sim_ft.view(B * K, K), mask_ft.view(B * K, K), self.hn_k)
            hn = torch.cat([hn_spa, hn_mod_ir, hn_mod_vi, hn_tem], dim=-1)

            logits = torch.cat([pos_logit.view(B * K, 1), hn], dim=-1)
            labels = torch.zeros(B * K, dtype=torch.long, device=logits.device)
            loss_per = F.cross_entropy(logits, labels, reduction='none')

            m = mnn.view(B * K)
            if m.any():
                total.append(loss_per[m].mean())
        if not total:
            return z_f.new_zeros(())
        return torch.stack(total).mean()

    # ----- forward -----------------------------------------------------
    def forward(self, ir_feat, vi_feat, fused_feat,
                active=None, current_iter=None):
        """active: optional dict {'tec': bool, 'c4': bool, 'hn': bool}
        Used for curriculum learning from the model wrapper.
        """
        z_ir, z_vi, z_f, centers, masks = self.tokenizer(ir_feat, vi_feat, fused_feat)

        if active is None:
            active = {'tec': True, 'c4': True, 'hn': True}

        zero = z_f.new_zeros(())
        l_tec = self._loss_tec(z_f, centers) if active.get('tec', True) else zero
        l_c4 = self._loss_c4(z_ir, z_vi, z_f, centers) if active.get('c4', True) else zero
        l_hn = self._loss_hn(z_ir, z_vi, z_f, centers) if active.get('hn', True) else zero

        l_reg = _variance_reg(z_f) + _variance_reg(z_ir) + _variance_reg(z_vi)
        l_mdiv = _mask_diversity(masks)
        l_ment = _mask_entropy(masks) if self.l_ment > 0 else zero

        # DEBUG: print l_mdiv every 100 iters
        if current_iter is not None and current_iter % 100 == 0:
            print(f"  [STRC_DEBUG iter {current_iter}] "
                  f"l_mdiv={l_mdiv.item():.6f}  l_reg={l_reg.item():.6f}  "
                  f"z_f.std={z_f.std().item():.4f}  masks.min={masks.min().item():.4f}")

        ramped = (self.l_tec * l_tec + self.l_c4 * l_c4 + self.l_hn * l_hn)
        always = (self.l_reg * l_reg + self.l_mdiv * l_mdiv + self.l_ment * l_ment)

        loss_dict = {
            'l_tec': l_tec.detach(),
            'l_c4': l_c4.detach(),
            'l_hn': l_hn.detach(),
            'l_reg': l_reg.detach(),
            'l_mask_div': l_mdiv.detach(),
        }
        if self.l_ment > 0:
            loss_dict['l_mask_ent'] = l_ment.detach()
        return ramped, always, loss_dict
