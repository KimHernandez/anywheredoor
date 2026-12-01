from __future__ import  absolute_import

import torch

# class LearnableSpectrum(torch.nn.Module):
#     def __init__(self, init_spectrum):
#         super().__init__()
#         logits = torch.logit(init_spectrum.clamp(1e-4, 1 - 1e-4))
#         self.logits = torch.nn.Parameter(logits)

#     def forward(self):
#         return torch.sigmoid(self.logits)

    
class LearnableSpectrum(torch.nn.Module):
    def __init__(self, init_spectrum):
        super().__init__()
        self.register_buffer("init_spectrum", init_spectrum)
        self.logits = torch.nn.Parameter(
            torch.zeros_like(init_spectrum)
        )

    def forward(self):
        correction = 2 * torch.sigmoid(self.logits)
        return self.init_spectrum * correction
