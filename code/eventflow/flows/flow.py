import torch as th
import pytorch_lightning as L

from flows.eval import *


def normalize(tensor, T_max):
  return (tensor / T_max) * 2 - 1.0

def unnormalize(tensor, T_max):
  return ( (tensor + 1.0) / 2.0) * T_max

## lightning module for flows
class FlowMatching(L.LightningModule):
 
  def __init__(self, model, interpolant, prior, mask_maker,
              lr = 1e-3, weight_decay = 0.0, annealing = None, T_max = 100.0, epochs = 1000):
    super(FlowMatching, self).__init__()
    self.save_hyperparameters()
    ## NN.modules
    self.model = model
    self.interpolant = interpolant
    self.prior = prior
    ## Other parameters
    self.mask_maker = mask_maker
    self.epochs = epochs
    self.loss = th.nn.MSELoss(reduction = 'sum')

  def sample(self, mask, n_steps = 25):
    ## sample the prior based off of the mask
    x0 = self.prior.sample(mask)
    B = mask.shape[0]
    device = mask.device

    ## sample forward with the masked data
    with th.no_grad():
      ## setup time and delta time
      h = th.ones(B).to(device) / n_steps
      t = th.zeros(B).to(device)
      z = x0

      zs = [unnormalize( z.cpu().detach(), self.hparams.T_max) ]

      ## sample for each timestep in the discretization
      for i_step in range(n_steps):
          z = z + h[:, None] * self(z, mask, t) * mask
          zs += [unnormalize ( z.cpu().detach(), self.hparams.T_max)]
          t = t + h
    
    return zs
  
  
  def sample_impute(self, pred_mask, cond_mask, x_cond, n_steps = 25):
    ## sample the prior based off of the mask
    pred_mask, _ = (pred_mask*1.0).sort(axis = -1, descending = True)
    
    B = pred_mask.shape[0]
    device = pred_mask.device

    mask_concat = th.concat([cond_mask, pred_mask], axis = -1)
    mask_flow = th.concat([cond_mask * 0, pred_mask], axis = -1)
    mask_cond = th.concat([cond_mask, pred_mask* 0], axis = -1)
    points_concat = th.concat([x_cond, pred_mask * 0], axis = -1)
    
    x0 = self.prior.sample(mask_concat)
    delta = points_concat - x0

    ## sample forward with the masked data
    with th.no_grad():
      ## setup time and delta time
      h = th.ones(B).to(device) / n_steps
      t = th.zeros(B).to(device)

      z = x0
      zs = [unnormalize( z.cpu().detach(), self.hparams.T_max) ]
 
      ## sample for each timestep in the discretization
      for i_step in range(n_steps):
          z = z + h[:, None] * self(z, mask_concat, t) * mask_flow + delta * mask_cond
          zs += [unnormalize ( z.cpu().detach(), self.hparams.T_max)]
          t = t + h
    return zs, mask_flow
  
  def forward(self, xt, mask, t):
    return self.model(xt, mask, t)

  def configure_optimizers(self):
    opt = th.optim.Adam(self.model.parameters(), 
                          lr = self.hparams.lr, 
                          weight_decay = self.hparams.weight_decay)
    
    if self.hparams.annealing is None or self.hparams.annealing == 'None':
      return opt
    
    if self.hparams.annealing == 'Cosine':
      print('Cosine LR')
      return [opt], [th.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = self.epochs)]

    return None

  def training_step(self, batch, batch_idx):
    ## grab the data
    device = batch.device

    ## grab neccecsary information
    x1 = normalize( batch.time.to(device), self.hparams.T_max)
    mask = batch.mask.to(device)

    ## sample x0 from the model prior distribution
    x0 = self.prior.sample(mask)
    B, _ = x0.shape

    ## t (time tensor) (t, )    
    t = th.rand(B).to(device)

    ## xt (B, L), gr (B, L)
    xt, gr = self.interpolant(x0, x1, t)
    gr_hat = self(xt, mask, t)

    ## calculate the loss
    MSE_loss = self.loss( (gr * mask), 
                          (gr_hat * mask)) / mask.sum()
    self.log('train_loss', MSE_loss)

    return MSE_loss

  def validation_step(self, batch, batch_idx):

    with th.no_grad():
      mmd = calcMMD(self, batch, self.mask_maker)
    self.log('MMD val', mmd)

    print(f'MMD {mmd}')