from copy import deepcopy
import warnings
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")


class EMA(nn.Module):
    def __init__(self, model: nn.Module, decay: float = 0.995):
        super().__init__()
        self.model = model
        self.decay = decay
        self.shadow = deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.backup = []
        self._refresh_params()

    def _refresh_params(self):
        self.params = [p.data for p in self.model.parameters() if p.requires_grad]
        self.shadow_params = [
            sp.data
            for p, sp in zip(self.model.parameters(), self.shadow.parameters())
            if p.requires_grad
        ]

    @torch.no_grad()
    def update(self):
        if len(self.params) == 0:
            self._refresh_params()
        if not self.params:
            return
        if self.shadow_params[0].device != self.params[0].device:
            self.shadow.to(self.params[0].device)
            self._refresh_params()
        torch._foreach_lerp_(self.shadow_params, self.params, 1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self):
        self._refresh_params()
        self.backup = [p.clone() for p in self.params]
        if self.params:
            if self.shadow_params[0].device != self.params[0].device:
                self.shadow.to(self.params[0].device)
                self._refresh_params()
            torch._foreach_copy_(self.params, self.shadow_params)

    @torch.no_grad()
    def restore(self):
        if self.backup:
            torch._foreach_copy_(self.params, self.backup)
            self.backup = []
