import torch.nn as nn
import torch as th
import torch.distributions as D
from torch.nn.parameter import Parameter

class prior(nn.Module):
    def sample(self, mask):
        super(prior, self).__init__()

    def ll(self, points, mask):
        pass

class HPP_prior(prior):
    def __init__(self, lambd = 1.0):
        super(HPP_prior, self).__init__()

        self.HPP_lambd = Parameter(
                        th.Tensor([lambd]) 
                        )

    def sample(self, mask):
        waiting_time_prior = D.exponential.Exponential(self.HPP_lambd)
        return th.cumsum( waiting_time_prior.sample( mask.shape ), dim = 1).to(mask.device) * mask

class UNIFORM_prior(prior):
    def __init__(self, offset = 0.5):
        super(UNIFORM_prior, self).__init__()

        self.UNIFORM_offset = Parameter(
                        th.Tensor([offset]) 
                        )

    def sample(self, mask):
        return th.cumsum( self.UNIFORM_offset + th.rand( mask.shape ), dim = 1).to(mask.device) * mask

class GAUSS_prior(prior):
    def __init__(self, var = 1.0, mean = 0.0):
        super(GAUSS_prior, self).__init__()

        self.GAUSS_var = Parameter(
                        th.Tensor([var]) 
                        )
        self.GAUSS_mean = Parameter(
                        th.Tensor([mean]) 
                        )
        self.dist = D.Normal(mean, var)
       
    def sample(self, mask):
        return self.dist.sample( sample_shape = mask.shape).to(mask.device) * mask

    def ll(self, points, mask):
      log_probs = self.dist.log_prob(points) * mask
      ## return the per point log liklihood
      return log_probs.mean()

def sort_masked(x, mask):
    x = (x * mask) + (1-mask.long()) * 1e6
    x, _ = x.sort(axis = 1)
    ## set other entries to zero
    x[x == 1e6] = 0

    return x

## TODO: use inheritance to make this more concise
class GAUSS_prior_sorted(prior):

    def __init__(self, var = 1.0, mean = 0.0):
        super(GAUSS_prior_sorted, self).__init__()

        self.GAUSS_var = Parameter(
                        th.Tensor([var]) 
                        )
        self.GAUSS_mean = Parameter(
                        th.Tensor([mean]) 
                        )
        self.dist = D.Normal(mean, var)
       
    def sample(self, mask):
        mask = mask * 1.0
        gauss = self.dist.sample( sample_shape = mask.shape).to(mask.device)
        
        return sort_masked(gauss, mask)

    def ll(self, points, mask):
      log_probs = self.dist.log_prob(points) * mask
      ## return the per point log liklihood
      return log_probs.mean()