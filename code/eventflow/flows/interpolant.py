import torch.nn as nn
import torch as th
from torch.nn.parameter import Parameter

## Interpolant class
class Interpolant(nn.Module):    
    def __init__(self):
        super(Interpolant, self).__init__()
        return

    def gradient(self, x0, x1, t, x_t):
        pass
        
    def interpolant(self, x0, x1, t):
        pass

    def forward(self, x0, x1, t):
        with th.no_grad():
            x_t = self.interpolant(x0, x1, t)
            return x_t, self.gradient(x0, x1, t, x_t)

class GaussianInterpolant(Interpolant):

    def __init__(self, std = 0.1):
        super(GaussianInterpolant, self).__init__()
        self.std =  Parameter( th.Tensor( [std] ) )
        return
    
    def gradient(self, x0, x1, t, x_t):
        # interpolant
        return (x1 - x0)
    
    def interpolant(self, x0, x1, t):
        ## linear interpolant
        return t[:, None] * x1 + (1. - t[:, None]) * x0 + th.randn_like(x0).to(x0.device) * self.std