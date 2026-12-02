# Notebook cell 71
# EventFlow logs without batch_size; these subclasses make its custom batch compatible with Lightning.
from flows.conditional_flow import NPoint, ConditionalFlowMatching
from flows.eval import calc_forecast_mape
from flows.flow import normalize
from flows.prior import sort_masked
from point_processes.marked_losses import encode_stick_breaking_times

class BatchSafeNPoint(NPoint):
    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            loss = self.training_step(batch, batch_idx)
        mape = calc_forecast_mape(self, batch)
        self.log("val_loss", loss, batch_size=batch.batch_size)
        self.log("mape val", mape, batch_size=batch.batch_size)
        return loss

class BatchSafeConditionalFlowMatching(ConditionalFlowMatching):
    def training_step(self, batch, batch_idx):
        device = batch.device
        x1 = batch.time.to(device)
        mask = batch.mask.to(device)
        mask_cond, pred_mask, split_times = self.split_events(x1, mask)
        x_cond = normalize(x1, self.hparams.T_max) * mask_cond
        target_delta = (x1 - split_times[:, None]) * pred_mask
        split_times = normalize(split_times, self.hparams.T_max)
        sort_key = target_delta.masked_fill(~pred_mask, float("inf"))
        order = torch.argsort(sort_key, dim=1)
        target_delta = target_delta.gather(1, order)
        pred_mask = pred_mask.gather(1, order)
        pred_mask = pred_mask.bool()
        target_delta = target_delta.masked_fill(~pred_mask, 0)
        target_coordinates = encode_stick_breaking_times(target_delta, pred_mask, self.hparams.horizon).to(dtype=x1.dtype)
        x0 = self.prior.sample(pred_mask.float())
        batch_size = x0.shape[0]
        t = torch.rand(batch_size, device=device)
        xt, grad = self.interpolant(x0, target_coordinates, t)
        pred = self(xt * pred_mask, pred_mask, x_cond * mask_cond, mask_cond, t, split_times)
        loss = self.loss(grad * pred_mask, pred * pred_mask) / (pred_mask.sum() + 1e-9)
        self.log("train_loss", loss, batch_size=batch.batch_size)
        return loss

    def _compute_flow_loss(self, batch):
        device = batch.device
        x1 = batch.time.to(device)
        mask = batch.mask.to(device)
        mask_cond, pred_mask, split_times = self.split_events(x1, mask)
        x_cond = normalize(x1, self.hparams.T_max) * mask_cond
        target_delta = (x1 - split_times[:, None]) * pred_mask
        split_times = normalize(split_times, self.hparams.T_max)
        sort_key = target_delta.masked_fill(~pred_mask, float("inf"))
        order = torch.argsort(sort_key, dim=1)
        target_delta = target_delta.gather(1, order)
        pred_mask = pred_mask.gather(1, order).bool()
        target_delta = target_delta.masked_fill(~pred_mask, 0)
        target_coordinates = encode_stick_breaking_times(target_delta, pred_mask, self.hparams.horizon).to(dtype=x1.dtype)
        x0 = self.prior.sample(pred_mask.float())
        batch_size = x0.shape[0]
        t = torch.rand(batch_size, device=device)
        xt, grad = self.interpolant(x0, target_coordinates, t)
        pred = self(xt * pred_mask, pred_mask, x_cond * mask_cond, mask_cond, t, split_times)
        return self.loss(grad * pred_mask, pred * pred_mask) / (pred_mask.sum() + 1e-9)

    def training_step(self, batch, batch_idx):
        loss = self._compute_flow_loss(batch)
        self.log("train_loss", loss, batch_size=batch.batch_size)
        return loss

    def validation_step(self, batch, batch_idx):
        # Cheap validation objective. Forecast W1 is evaluated once on the held-out test set.
        with torch.no_grad():
            loss = self._compute_flow_loss(batch)
        self.log("val_flow_loss", loss, batch_size=batch.batch_size)
        return loss

# Fit the event-count predictor and a time-only EventFlow baseline on the same splits.
count_flow = BatchSafeNPoint(
    model=count_net, horizon=HORIZON, long_range=False,
    lr=1e-3, weight_decay=0.0, T_max=T_MAX, epochs=1000,
).to(device)
count_trainer = pl.Trainer(
    max_epochs=30, accelerator="gpu", devices=1,
    logger=CSVLogger(save_dir=str(run_dir), name="count_logs"),
    check_val_every_n_epoch=1, deterministic=True,
    enable_model_summary=False,
)
# Reuse a completed count model from an earlier interrupted/restarted notebook run when available.
previous_count_ckpts = sorted(
    base_dir.glob("marked_run_*/count_last.ckpt"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if previous_count_ckpts:
    count_ckpt = torch.load(previous_count_ckpts[0], map_location=device, weights_only=False)
    count_flow.load_state_dict(count_ckpt["state_dict"])
    print("Reused trained count predictor:", previous_count_ckpts[0])
else:
    count_flow.train()
    count_trainer.fit(count_flow, datamodule=dm_adapter)
    count_trainer.save_checkpoint(str(run_dir / "count_last.ckpt"))

# Fresh architecture; same dataset, horizon, optimizer settings, epoch budget, and split.
baseline_net, _ = make_model(d_model=128, d_ff=256, N=6, h=4, n_max=dm.n_max)
baseline_interpolant = GaussianInterpolant(std=1e-5).to(device)
baseline_prior = GAUSS_prior().to(device)
time_only_flow = BatchSafeConditionalFlowMatching(
    model=baseline_net, interpolant=baseline_interpolant,
    prior=baseline_prior, horizon=HORIZON, long_range=False,
    lr=1e-3, weight_decay=0.0, T_max=T_MAX, epochs=1000,
).to(device)
time_only_trainer = pl.Trainer(
    max_epochs=30, accelerator="gpu", devices=1,
    logger=CSVLogger(save_dir=str(run_dir), name="time_only_logs"),
    check_val_every_n_epoch=1, deterministic=True,
    enable_model_summary=False,
)
previous_time_ckpts = sorted(
    base_dir.glob("marked_run_*/time_only_gap_last.ckpt"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if previous_time_ckpts:
    time_ckpt = torch.load(previous_time_ckpts[0], map_location=device, weights_only=False)
    time_only_flow.load_state_dict(time_ckpt["state_dict"])
    print("Reused trained time-only baseline:", previous_time_ckpts[0])
else:
    time_only_flow.train()
    time_only_trainer.fit(time_only_flow, datamodule=dm_adapter)
    time_only_trainer.save_checkpoint(str(run_dir / "time_only_gap_last.ckpt"))

print("Count predictor and time-only baseline trained.")
