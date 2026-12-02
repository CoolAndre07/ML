import torch.nn as nn

from flows.prior import sort_masked
from flows.flow import *
from flows.eval import *


## lightning module for flows
class ConditionalFlowMatching(FlowMatching):
  def __init__(self, model : nn.Module, interpolant : nn.Module, prior : nn.Module, 
              horizon, long_range = False, lr = 1e-3, weight_decay = 0.0, 
              annealing = None, T_max = 100.0, epochs = 1000):
    super(ConditionalFlowMatching, self).__init__(model = model, interpolant = interpolant, 
                                      prior = prior, lr = lr, 
                                      weight_decay = weight_decay, annealing = annealing, 
                                      T_max = T_max, mask_maker = None, epochs = epochs)
    self.save_hyperparameters()

  def sample(self, mask, x_cond, cond_mask, split_times, n_steps = 25):
    ## sample the prior based off of the mask
    mask, _ = (mask*1.0).sort(axis = -1, descending = True)
    x0 = self.prior.sample(mask)
    B = mask.shape[0]
    device = mask.device    
    ## normalize the x_cond
    x_cond = normalize(x_cond, self.hparams.T_max)
    split_times_norm = normalize(split_times, self.hparams.T_max)
    ## sample forward with the masked data
    with th.no_grad():
      ## setup time and delta time
      h = th.ones(B).to(device) / n_steps
      t = th.zeros(B).to(device)
      z = x0
      zs = []
      ## sample for each timestep in the discretization
      for i_step in range(n_steps):
          z = z + h[:, None] * self(z*mask, mask, x_cond*cond_mask, cond_mask, t, split_times_norm) * mask
          t = t + h
          zs += [ (unnormalize(z, self.hparams.T_max)+split_times[:, None]).cpu().detach() ]
    return zs, mask

  def forward(self, xt, mask, x_cond, mask_cond, t, h):
    return self.model(xt, mask, x_cond, mask_cond, t, h)
      
  def split_events(self, x1, mask, split_times = None):
    ## get the prediction horizon times
    h = self.hparams.horizon
    B = mask.shape[0]
    if split_times is None:
      split_times = self.hparams.horizon + th.rand(B).to(x1.device) * (self.hparams.T_max - 2*self.hparams.horizon)    
    ## split into conditioning and prediction sets
    mask_cond = (x1 <= split_times[:, None]) * mask
    
    if self.hparams.long_range:
      pred_mask = (x1 > split_times[:, None]) * mask
    else:
      pred_mask = (x1 > split_times[:, None]) * (x1 < split_times[:, None] + self.hparams.horizon) * mask
      
    return mask_cond, pred_mask, split_times

  def training_step(self, batch, batch_idx):
    ## grab the data
    device = batch.device

    ## grab neccecsary information
    x1 = batch.time.to(device)
    mask = batch.mask.to(device)

    ## split the data into conditioning and prediction
    mask_cond, pred_mask, split_times = self.split_events(x1, mask)

    ## normalize the conditioning information and the target
    x_cond = normalize(x1, self.hparams.T_max) * mask_cond
    x1 = normalize(x1 - split_times[:, None], self.hparams.T_max) * pred_mask
    split_times = normalize(split_times, self.hparams.T_max)

    ## sort x1 to align with prior samples
    x1 = sort_masked(x1, pred_mask)
    pred_mask, _ = pred_mask.long().sort(axis = -1, descending = True)
    pred_mask = pred_mask.bool()

    ## sample x0 from the model prior distribution
    x0 = self.prior.sample(pred_mask)
    B, L = x0.shape

    ## t (time tensor) (t, )    
    t = th.rand(B).to(device)

    ## xt (B, L), gr (B, L)
    xt, gr = self.interpolant(x0, x1, t)

    gr_hat = self.forward(xt*pred_mask, pred_mask, 
                        x_cond*mask_cond, mask_cond,
                        t, split_times)
    
    ## calculate the loss
    MSE_loss = self.loss( (gr * pred_mask), 
                          (gr_hat * pred_mask)) / (pred_mask.sum() + 1e-9)
    self.log('train_loss', MSE_loss)
    
    return MSE_loss

  def validation_step(self, batch, batch_idx):
    ## retrieve the device
    device = batch.device
    ## calculate the MMD
    w1 = calc_forecast_w1(self, batch)
    ## log all the information
    self.log('w1 val', w1)


## lightning module for flows
class NPoint(ConditionalFlowMatching):
  def __init__(self, model : nn.Module, 
              horizon, long_range = False, lr = 1e-3, weight_decay = 1e-5, 
              annealing = None, T_max = 100.0, epochs = 1000):
    super(NPoint, self).__init__(model = model, interpolant = None, 
                                      prior = None, lr = lr, long_range = long_range,
                                      weight_decay = weight_decay, annealing = annealing, 
                                      T_max = T_max, horizon = horizon, epochs = epochs)
    self.save_hyperparameters()

  def sample(self, mask, x_cond, cond_mask, horizon, n_steps = 100):
    pass
  
  def get_mask(self, x_cond, mask_cond, h):
    h = normalize(h, self.hparams.T_max)
    x_cond = normalize(x_cond, self.hparams.T_max) * mask_cond
    return self.model.get_n_points(x_cond, mask_cond, h)
  
  def get_logits(self, x_cond, mask_cond, h):
    h = normalize(h, self.hparams.T_max)
    x_cond = normalize(x_cond, self.hparams.T_max) * mask_cond
    return self.model.point_logits(x_cond, mask_cond, h)
  
  def forward(self, x_cond, mask_cond, h, n):
    return self.model.loss(x_cond, mask_cond, h, n)

  def training_step(self, batch, batch_idx):
    ## grab the data
    device = batch.device
    ## grab neccecsary information
    x1 = batch.time.to(device)
    mask = batch.mask.to(device)
    ## split the data into conditioning and prediction
    mask_cond, pred_mask, horizon = self.split_events(x1, mask)
    ## normalize the conditioning information and the target
    x_cond = normalize(x1, self.hparams.T_max) * mask_cond
    horizon = normalize(horizon, self.hparams.T_max)
    n = pred_mask.sum(-1).long()
    loss = self.forward(x_cond * mask_cond, mask_cond, horizon, n)

    return loss

  def validation_step(self, batch, batch_idx):
    ## log the validation loss
    with th.no_grad():
      MSE_loss = self.training_step(batch, batch_idx)
    ## calculate the MMD
    mape = calc_forecast_mape(self, batch)
    ## log all the information
    self.log('val_loss', MSE_loss)
    self.log('mape val', mape)
    print(f'mape {mape}')