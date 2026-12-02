import torch
from torch import nn

class MarkedPredictionPointDataModel(nn.Module):
    def __init__(self, base_model, n_marks=22):
        super().__init__()
        self.time_mlp = base_model.time_mlp
        self.pos_mlp = base_model.pos_mlp
        self.input_mlp1 = base_model.input_mlp1
        self.transformer = base_model.transformer
        self.final = base_model.final
        self.n_marks = n_marks
        self.mask_token = n_marks
        d_model = base_model.final.in_features
        self.mark_embedding = nn.Embedding(n_marks + 1, d_model)
        self.mark_head = nn.Linear(d_model, n_marks)

    def forward(self, x, mask, x_cond, cond_mask, t, h, mark_state, cond_mark_state, return_time_only=False):
        x_cond = torch.cat([x_cond, h[:, None]], dim=-1)
        cond_mark_state = torch.cat([
            cond_mark_state,
            torch.full_like(h[:, None], self.mask_token, dtype=torch.long)
        ], dim=-1)
        cond_mask = torch.cat([cond_mask, torch.ones_like(h[:, None])], dim=-1)
        t_emb = self.time_mlp(t)
        x_emb = self.input_mlp1(x)
        pos = mask.long().cumsum(-1).float() * mask
        pos_emb = self.pos_mlp(pos)
        mark_emb = self.mark_embedding(mark_state)
        # Keep the continuous time field independent of unknown future marks.
        # This makes p(times | history, event count) evaluable with a CNF likelihood.
        x_time = x_emb + t_emb[:, None, :] + pos_emb

        x_cond_emb = self.input_mlp1(x_cond)
        cond_pos = cond_mask.long().cumsum(-1).float() * cond_mask
        cond_pos_emb = self.pos_mlp(cond_pos)
        cond_mark_emb = self.mark_embedding(cond_mark_state)
        x_cond = x_cond_emb + cond_pos_emb + cond_mark_emb

        res_time = self.transformer(x_cond, x_time, cond_mask[:, None, :], mask[:, None, :])
        time_velocity = self.final(res_time).squeeze(-1)

        # Preserve the mark-aware transformer path for genuine multi-class datasets.
        # It affects mark logits only; the time velocity above never sees future marks.
        if self.n_marks == 1 or return_time_only:
            mark_features = res_time + mark_emb
        else:
            x_mark = x_time + mark_emb
            mark_features = self.transformer(
                x_cond, x_mark, cond_mask[:, None, :], mask[:, None, :]
            )
        mark_logits = self.mark_head(mark_features)
        return time_velocity, mark_logits
