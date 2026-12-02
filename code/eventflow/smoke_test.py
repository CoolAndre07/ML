"""Quick smoke test: train for one batch, save checkpoint, load and eval."""
import os
os.environ.pop("SLURM_NTASKS", None)
os.environ.pop("SLURM_JOB_NAME", None) 
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pathlib import Path

import torch as th
import pytorch_lightning as L
from lightning.pytorch import seed_everything
from pytorch_lightning import loggers

import point_processes.data as Data
from flows.conditional_flow import ConditionalFlowMatching, NPoint
from flows.prior import GAUSS_prior_sorted
from flows.interpolant import GaussianInterpolant
from nn.transformer import make_model

seed_everything(1)
th.backends.cudnn.deterministic = True
device = "cuda"
dataset = "taxi"

data = Data.DataModule(Path("./data"), dataset, batch_size=32, forecast=True, val_size=0.0)
data.prepare_data()
data.get_statistics()
horizon = data.forecast_horizon
for batch in data.train_dataloader():
    T_max = float(batch.tmax)
    break

print(f"Dataset: {dataset}, horizon={horizon}, T_max={T_max}, n_max={data.n_max}")

# --- Test 1: Conditional Flow ---
print("\n=== Test 1: Conditional Flow Training ===")
interpolant = GaussianInterpolant(std=1e-5).to(device)
prior = GAUSS_prior_sorted().to(device)
model, _ = make_model(dropout=0.1, n_max=0)
model = model.to(device)
flow = ConditionalFlowMatching(model, interpolant=interpolant, prior=prior,
    lr=5e-4, annealing="Cosine", epochs=2, horizon=horizon, T_max=T_max).to(device)

tb_logger = loggers.TensorBoardLogger("./models/smoke_test/cond_taxi")
trainer = L.Trainer(accelerator=device, devices=1, max_steps=5, logger=tb_logger,
                    enable_progress_bar=True, check_val_every_n_epoch=None, fast_dev_run=True)
trainer.fit(flow, datamodule=data)

ckpt_path = Path("./models/smoke_test/cond_taxi/flow.ckpt")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
trainer.save_checkpoint(str(ckpt_path))
print(f"Flow checkpoint saved: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

# --- Test 2: NPoint Training ---
print("\n=== Test 2: NPoint Training ===")
_, n_point = make_model(dropout=0.1, n_max=data.n_max, alpha=1000.0)
n_point = n_point.to(device)
npoint_flow = NPoint(n_point, lr=1e-3, annealing="Cosine", epochs=2,
    horizon=horizon, T_max=T_max).to(device)

tb_logger2 = loggers.TensorBoardLogger("./models/smoke_test/npt_taxi")
trainer2 = L.Trainer(accelerator=device, devices=1, max_steps=5, logger=tb_logger2,
                     enable_progress_bar=True, check_val_every_n_epoch=None, fast_dev_run=True)
trainer2.fit(npoint_flow, datamodule=data)

npt_path = Path("./models/smoke_test/npt_taxi/npoint.ckpt")
npt_path.parent.mkdir(parents=True, exist_ok=True)
trainer2.save_checkpoint(str(npt_path))
print(f"NPoint checkpoint saved: {npt_path} ({npt_path.stat().st_size / 1e6:.1f} MB)")

# --- Test 3: Load checkpoints and evaluate ---
print("\n=== Test 3: Load & Eval ===")
from eval_shortrange import load_model
from flows.eval import calc_forecast_w1, calc_forecast_mape

eval_data = Data.DataModule(Path("./data"), dataset, forecast=True, batch_size=16, use_whole_val_batch=False)
eval_data.prepare_data()
eval_data.get_statistics()

interpolant2 = GaussianInterpolant(std=0.0).to(device)
prior2 = GAUSS_prior_sorted().to(device)
loaded_flow, loaded_npoint = load_model(eval_data, dataset, str(npt_path), str(ckpt_path), interpolant2, horizon, prior2)

seed_everything(0)
for batch in eval_data.test_dataloader():
    batch = batch.to(device)
    w1 = calc_forecast_w1(loaded_flow, batch, long_range=False)
    mape = calc_forecast_mape(loaded_npoint, batch)
    print(f"W1={w1:.6f}, MAPE={mape:.2f}")
    break

print("\n*** ALL SMOKE TESTS PASSED ***")
