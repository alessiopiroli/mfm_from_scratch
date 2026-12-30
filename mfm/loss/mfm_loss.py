import torch
import torch.nn as nn

from mfm.utils.misc import compute_fft


class MFMLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.loss = nn.L1Loss()

    def forward(self, orig, pred, mask):
        orig_fft = compute_fft(orig)
        pred_fft = compute_fft(pred)
        mask = ~mask.unsqueeze(dim=1).expand(-1, 3, -1, -1)
        loss = self.loss(pred_fft[mask], orig_fft[mask])

        return loss
