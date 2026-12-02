import numpy as np
import torch as th
import torch
from einops import repeat
from point_processes.metrics import MMD, counting_distance, match_shapes
from collections import defaultdict

NUM_TEST_STEPS = 25

def forecast_wasserstein(
    X,
    Y,
    forecast_start: float,
    forecast_end: float,
):
    # normalizes sequences [forecast_start, forecast_end] --> [0, Delta T] --> [0, 1]
    # Really computes: 1/deltaT (\sum |t_k - t_k'| + \sum|t_end - t_k'|)
    
    
    # Do some shape matching
    X, Y = match_shapes(X, Y, forecast_end)  # pads with forecast_end
    
    delta_t = forecast_end - forecast_start
    X = (X - forecast_start) / delta_t
    Y = (Y - forecast_start) / delta_t

    distance = []
    for x, y in zip(X, Y):
        distance.append(counting_distance(x, y.reshape(1, -1), t_max=1.))
    return np.concatenate(distance).mean()


## function to calculate mmd for a batch
def calcMMD(flow, batch, mask_maker, num_samples = 1000):
    ## set the device
    device = batch.device

    ## true points
    true_points = batch.time.cpu()
    true_mask = batch.mask.cpu()

    B = true_points.shape[0]

    true_seq = []
    gen_seq = []

    for truth_values, row_mask2 in zip(true_points, true_mask):
          true_seq.append( truth_values[row_mask2.bool()].numpy() ) 

    for i in range( num_samples // B):
      generated_mask = mask_maker()
      ## mask for generated samples and true samples respectivley
      generated_mask = generated_mask.to(device)
      zs = flow.sample(generated_mask)
      generated_points = zs[-1]
      generated_mask = generated_mask.cpu()
      ## calculate the MMD
      for samples_values,  row_mask1 in zip(generated_points,  generated_mask):
          gen_seq.append( samples_values[row_mask1.bool()].numpy() ) 

    return MMD(true_seq, gen_seq, t_max = batch.tmax.cpu().numpy() )[0]

def percentage_error(actual, predicted):
    res = np.empty(actual.shape)
    for j in range(actual.shape[0]):
        if actual[j] != 0:
          res[j] = (actual[j] - predicted[j]) / actual[j]
        else:
          res[j] = predicted[j] / (np.mean(actual) + 1)
    return res

def mean_absolute_percentage_error(y_true, y_pred): 
    return np.mean(np.abs(percentage_error(np.asarray(y_true), np.asarray(y_pred)))) * 100


def generate_split_times(flow, horizon, n = 50):
  if horizon <= flow.hparams.T_max:
    return [ float ( horizon + (th.rand(1)) * (flow.hparams.T_max - 2*horizon) ) for i in range(50)]
  else:
    return [ float ( (th.rand(1)) * (flow.hparams.T_max - horizon) ) for i in range(50)]

def generate_samples(flow, npoint, batch, split_times, horizon, long_range = True, n_steps = 25):
    if long_range == True:
      long_range = flow.hparams.long_range
    
    ## set the device
    device = batch.device
    
    ## mask for generated samples and true samples respectivley
    time = batch.time.to(device)
    mask = batch.mask.to(device)
    
    ## Batch size
    B = mask.shape[0]

    ## array for the trials ran
    results = defaultdict(lambda: defaultdict(list))
    
    for split_time in split_times:
      split_times_original_scale = split_time * th.ones(B).to(device)
      cond_mask, pred_mask, _ = flow.split_events(time, mask, split_times_original_scale)
      l = max( cond_mask.sum(-1).max(), 1 )
      cond_mask = cond_mask[:, :l+1]
      t = time[:, :l+1]

      if npoint is None:
        generated_mask =  pred_mask
      else:
        generated_mask = npoint.get_mask(t*cond_mask, cond_mask, split_times_original_scale)
        
      zs, generated_mask = flow.sample(generated_mask, t*cond_mask, cond_mask, split_times_original_scale, n_steps = n_steps)
      generated_points = zs[-1]
      ## get the generation
      generated_mask = generated_mask.cpu()
      ## true points
      true_points = time.cpu()
      true_mask = pred_mask.cpu()

      for samples_values, truth_values, row_mask1, row_mask2 in zip(generated_points, true_points, generated_mask, true_mask):      
            results[float(split_times_original_scale[0])]['True'].append( truth_values[row_mask2.bool()].numpy() ) 
            results[float(split_times_original_scale[0])]['Generated'].append( samples_values[row_mask1.bool()].numpy() ) 
            results[float(split_times_original_scale[0])]['Cond'].append( t.cpu()[cond_mask.cpu().bool()].numpy())
            results[float(split_times_original_scale[0])]['To'] = flow.hparams.T_max if long_range else float( split_times_original_scale[0] ) + horizon
  
    return results

def calc_forecast_w1_test(results, horizon):
    ## take the wasserstein distance from either the full sequence of the window
    w1 = []
    for k in results.keys():
      w1.append( forecast_wasserstein(results[k]['True'], results[k]['Generated'], k ,results[k]['To']))
    ## return the average of the W1 reportings
    return sum(w1)/len(w1)


def calc_forecast_w1(flow, batch, long_range = True, horizon = None):
    
    ## ONLY DO LONG RANGE FOR LONG RANGE MODELS
    if long_range == True:
      long_range = flow.hparams.long_range
    if horizon is None:
       horizon = flow.hparams.horizon  
    
    ## set the device
    device = batch.device
    ## mask for generated samples and true samples respectivley
    time = batch.time.to(device)
    mask = batch.mask.to(device)
    ## Batch size
    B = mask.shape[0]
    ## array for the trials ran
    w1 = []
    for i in range(NUM_TEST_STEPS):
      split_times_original_scale = horizon + (th.ones(B) * th.rand(1)).to(device) * (flow.hparams.T_max - 2*horizon)
      cond_mask, pred_mask, _ = flow.split_events(time, mask, split_times_original_scale)
      
      l = max( cond_mask.sum(-1).max(), 1 )
      cond_mask = cond_mask[:, :l+1]
      t = time[:, :l+1]
      
      zs, generated_mask = flow.sample(pred_mask, t*cond_mask, cond_mask, split_times_original_scale)
      generated_points = zs[-1]
      ## get the generation
      generated_mask = generated_mask.cpu()
      ## true points
      true_points = time.cpu()
      true_mask = pred_mask.cpu()
      ## calculate the MMD
      true_seq = []
      gen_seq = []

      for samples_values, truth_values, row_mask1, row_mask2 in zip(generated_points, true_points, generated_mask, true_mask):
          true_seq.append( truth_values[row_mask2.bool()].numpy() ) 
          gen_seq.append( samples_values[row_mask1.bool()].numpy() ) 

      ## take the wasserstein distance from either the full sequence of the window
      w1.append(
        forecast_wasserstein(true_seq, 
                            gen_seq,
                            float(split_times_original_scale[0]),
                            float(split_times_original_scale[0]) + flow.hparams.horizon)
      )
      #if long_range:
      #  w1[-1] /= (flow.hparams.T_max - float( split_times_original_scale[0]))
    
    ## return the average of the W1 reportings
    return sum(w1)/len(w1)

## calc forecast MAPE
def calc_forecast_mape(npoint, batch):
    ## set the device
    device = batch.device
    
    ## mask for generated samples and true samples respectivley
    time = batch.time.to(device)
    mask = batch.mask.to(device)
    
    ## batch size
    B = mask.shape[0]

    ## array for the trials ran
    mape = []

    for i in range(NUM_TEST_STEPS):
      ## split the points
      cond_mask, pred_mask, split_times = npoint.split_events(time, mask)
      gen_mask = npoint.get_mask(time*cond_mask, cond_mask, split_times)
      
      ## get the pred and generated sequence lengths
      pred_l = pred_mask.sum(-1).float().flatten().cpu().numpy()
      gen_l = gen_mask.sum(-1).float().flatten().cpu().numpy()
      
      ## calculate the mean absolute percentage error
      m = mean_absolute_percentage_error(pred_l, gen_l)
    
      mape.append(
        m
      )

    return sum(mape) / (len(mape)+1)

## calc forecast MAPE
def calc_forecast_crps(npoint, batch):
    ## set the device
    device = batch.device
    
    ## mask for generated samples and true samples respectivley
    time = batch.time.to(device)
    mask = batch.mask.to(device)
    
    ## batch size
    B = mask.shape[0]

    ## array for the trials ran
    crps_ = []

    with th.no_grad():
      for i in range(NUM_TEST_STEPS):
        ## split the points
        cond_mask, pred_mask, split_times = npoint.split_events(time, mask)
        logits = npoint.get_logits(time*cond_mask, cond_mask, split_times)
        
        n_points = pred_mask.sum(-1)

        B = cond_mask.shape[0]
        ## N points classifiers
        probs = torch.nn.functional.softmax(logits)
        probs_cumsum = probs.cumsum(-1)
        

        arange = repeat( torch.arange(probs.shape[-1], device = probs_cumsum.device), 'l -> b l', b = B)
        indicator = (arange >= n_points[:, None]).long()

        crps = ((probs_cumsum - indicator)**2).sum(-1)
        crps_ += [crps.cpu().mean().detach().numpy()]
      
    return sum(crps_) / (len(crps_)+1)
