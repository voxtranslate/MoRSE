"""
StageLoss: reach-weighted error on the stage-discharge curve over the in-range grid levels.
  L = sum_r w_r [ mean_k (H^_rk - H_rk)^2 / 1e-4 + lambda_log mean_k (log(H^_rk + e) - log(H_rk + e))^2 ] / sum_r w_r
      + lambda_gate * BCE(p_r, 1[reach active]), class-balanced
The log term keeps the shape of the many centimetre-scale curves; the gate term trains the activity probability of the two-part model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class StageLoss(nn.Module):
    def __init__(self, c, use_gate=True):
        super().__init__()
        self.c, self.use_gate = c, use_gate and c.GATE

    def forward(self, h, p, y, active, w):
        c = self.c; k = y.shape[1]; h = h[:, :k]
        mse = ((h - y) ** 2).mean(1)
        lg = ((torch.log(h.clamp_min(0) + c.LOG_EPS) - torch.log(y + c.LOG_EPS)) ** 2).mean(1)
        rec = ((mse / 1e-4 + c.LAMBDA_LOG * lg) * w).sum() / w.sum()       # stages are a few cm: 1e-4 m2 puts the two terms on one scale
        out = {"rec": rec, "rmse": torch.sqrt(((mse * w).sum() / w.sum()).detach())}
        loss = rec
        if self.use_gate:
            a = active.float(); pos = a.mean().clamp(0.05, 0.95)
            cw = torch.where(a > 0.5, 0.5 / pos, 0.5 / (1 - pos))          # class-balanced: the inactive minority is not ignored
            g = F.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), a, weight=w / w.mean() * cw)
            loss = loss + c.LAMBDA_GATE * g; out["gate"] = g.detach()
        out["loss"] = loss
        return out
