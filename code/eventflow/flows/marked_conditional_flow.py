
import torch
from flows.conditional_flow import ConditionalFlowMatching
from flows.flow import normalize
from point_processes.marked_losses import discrete_flow_matching_loss, encode_stick_breaking_times


class MarkedConditionalFlowMatching(ConditionalFlowMatching):

    def __init__(
        self,
        model,
        interpolant,
        prior,
        horizon,
        n_marks=22,
        mark_loss_weight=1.0,
        long_range=False,
        lr=1e-3,
        weight_decay=0.0,
        annealing=None,
        T_max=64.0,
        epochs=1000,
    ):
        super().__init__(
            model=model,
            interpolant=interpolant,
            prior=prior,
            horizon=horizon,
            long_range=long_range,
            lr=lr,
            weight_decay=weight_decay,
            annealing=annealing,
            T_max=T_max,
            epochs=epochs,
        )

        self.n_marks = n_marks
        self.mask_token = n_marks
        self.mark_loss_weight = mark_loss_weight
        self.save_hyperparameters(
            ignore=["model", "interpolant", "prior"]
        )

    def _compute_losses(self, batch):
        batch = batch.to(self.device)

        x1 = batch.time.float()
        marks = batch.marks.long()
        mask = batch.mask.bool()
        last_time = batch.last_time.float()

        B = mask.shape[0]
        h = self.hparams.horizon

        upper = torch.minimum(
            torch.full_like(
                last_time, self.hparams.T_max - 2 * h
            ),
            last_time - h,
        )
        upper = upper.clamp_min(h)

        split_times = h + torch.rand(
            B, device=self.device
        ) * (upper - h)

        mask_cond = (x1 <= split_times[:, None]) & mask

        if self.hparams.long_range:
            pred_mask = (x1 > split_times[:, None]) & mask
        else:
            pred_mask = (
                (x1 > split_times[:, None])
                & (x1 < split_times[:, None] + h)
                & mask
            )

        x_cond = normalize(x1, self.hparams.T_max) * mask_cond

        target_times = (x1 - split_times[:, None]) * pred_mask

        split_times_norm = normalize(
            split_times, self.hparams.T_max
        )

        sort_key = target_times.masked_fill(
            ~pred_mask, float("inf")
        )
        order = torch.argsort(sort_key, dim=1)

        target_times = target_times.gather(1, order)
        target_mask = pred_mask.gather(1, order)
        target_marks = marks.gather(1, order)

        target_times = target_times.masked_fill(~target_mask, 0)
        target_marks = target_marks.masked_fill(~target_mask, 0)
        target_coordinates = encode_stick_breaking_times(
            target_times, target_mask, self.hparams.horizon
        ).to(dtype=x1.dtype)

        # Gaussian prior
        x0 = self.prior.sample(target_mask.float())
        x0 = x0.to(self.device) * target_mask.float()

        t = torch.rand(B, device=self.device)
        xt, grad = self.interpolant(x0, target_coordinates, t)

        cond_mark_state = marks.masked_fill(~mask_cond, 0)

        # Absorbing MASK corruption
        noisy_marks = torch.full_like(
            target_marks, self.mask_token
        )

        visible = (
            torch.rand_like(target_marks.float()) < t[:, None]
        ) & target_mask

        noisy_marks[visible] = target_marks[visible]

        time_pred, mark_logits = self.model(
            xt * target_mask,
            target_mask,
            x_cond * mask_cond,
            mask_cond,
            t,
            split_times_norm,
            noisy_marks,
            cond_mark_state,
        )

        time_loss = self.loss(
            grad * target_mask,
            time_pred * target_mask,
        ) / (target_mask.sum() + 1e-9)

        mark_loss = discrete_flow_matching_loss(
            mark_logits,
            target_marks,
            target_mask,
            noisy_marks,
            t,
            mask_token=self.mask_token,
        )

        total_loss = (
            time_loss + self.mark_loss_weight * mark_loss
        )

        return total_loss, time_loss, mark_loss

    def training_step(self, batch, batch_idx):
        total, time_loss, mark_loss = self._compute_losses(batch)
        batch_size = batch.time.shape[0]

        self.log(
            "train_loss", total, batch_size=batch_size
        )
        self.log(
            "train_time_loss", time_loss, batch_size=batch_size
        )
        self.log(
            "train_mark_loss", mark_loss, batch_size=batch_size
        )

        return total

    def validation_step(self, batch, batch_idx):
        total, time_loss, mark_loss = self._compute_losses(batch)
        batch_size = batch.time.shape[0]

        self.log(
            "val_loss", total,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val_time_loss", time_loss,
            batch_size=batch_size,
        )
        self.log(
            "val_mark_loss", mark_loss,
            batch_size=batch_size,
        )

        return total
