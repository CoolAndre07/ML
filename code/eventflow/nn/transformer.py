# Transformer Components Implementation Adapted from Annotated Transformer:
# https://nlp.seas.harvard.edu/2018/04/03/attention.html
import math
import torch as th
from torch import nn
import copy
from nn.point_mlp import PositionalEmbedding, Linear

def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = th.matmul(query, key.transpose(-2, -1)) \
             / math.sqrt(d_k)
    if mask is not None:
        # small change here -- we use "1" for masked element
        scores = scores.masked_fill( (1- mask * 1.0) > 0, -1e9)
    p_attn = th.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return th.matmul(p_attn, value), p_attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_input, d_model, dropout=0.1, output_linear=False):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.d_v = self.d_k
        self.d_model = d_model
        self.output_linear = output_linear

        if output_linear:
            self.linears = nn.ModuleList([nn.Linear(d_input, d_model) for _ in range(3)] + [nn.Linear(d_model, d_model), ])
        else:
            self.linears = nn.ModuleList([nn.Linear(d_input, d_model) for _ in range(3)])
        #for i in range(len(self.linears)):
            #nn.init.xavier_uniform_(self.linears[i].weight)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask = None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        query, key, value = [
            l(x).view(nbatches, -1, self.n_head, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ]
        x, attn_weight = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous() \
            .view(nbatches, -1, self.n_head * self.d_k)

        if self.output_linear:
            return self.linears[-1](x)
        else:
            return x

class SublayerConnection(nn.Module):
    # used for residual connnection
    def __init__(self, d_model, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.w_2(self.dropout(self.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward=None, use_residual=False, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.use_residual = use_residual
        if use_residual:
            self.sublayer = nn.ModuleList([SublayerConnection(d_model, dropout) for _ in range(2)])
        self.d_model = d_model

    def forward(self, x, mask = None):
        if self.use_residual:
            x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
            if self.feed_forward is not None:
                return self.sublayer[1](x, self.feed_forward)
            else:
                return x
        else:
            return self.self_attn(x, x, x, mask)

class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(th.ones(features))
        self.b_2 = nn.Parameter(th.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
    
def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class Encoder(nn.Module):
    "Core encoder is a stack of N layers"

    def __init__(self, layer,
                N = 3):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, mask):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class DecoderLayer(nn.Module):
    "Decoder is made of self-attn, src-attn, and feed forward (defined below)"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        "Follow Figure 1 (right) for connections."
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    "Generic N layer decoder with masking."

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)

class EncoderDecoder(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many
    other models.
    """
    def __init__(self, encoder, decoder):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, src_mask, tgt_mask):
        "Take in and process masked src and target sequences."
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(src, src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(tgt, memory, src_mask, tgt_mask)
    
class PointDataModel(nn.Module):
    def __init__(self, transformer : nn.Module, emb_size: int = 256):
        super().__init__()
        self.time_mlp = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.pos_mlp = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.input_mlp1 = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.transformer = transformer
        self.final = nn.Linear(emb_size, 1, 1)

    def embed(self, x, mask, t):
        device = x.device

        x_emb = self.input_mlp1(x)
        t_emb = self.time_mlp(t)
        
        ## masked positional embeddings
        pos = (1.0 * mask).long().cumsum(-1).to(device).float()  * mask
        pos_emb = self.pos_mlp(pos.to(device))

        ## concatenate the embedings together ()
        x = x_emb + t_emb[:, None, :] + pos_emb

        ## feed into transformer
        x = self.transformer(x, mask[:, None, :])
        x = x * mask[:, :, None]

        return x
    
    def forward(self, x, mask, t):
        
        x = self.embed(x, mask, t)
        
        x=self.final(x).squeeze(-1)
        
        return x

class PredictionPointDataModel(nn.Module):
    def __init__(self, transformer : nn.Module, emb_size: int = 256):
        super().__init__()
        self.time_mlp = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.pos_mlp = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.input_mlp1 = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.transformer = transformer
        self.final = nn.Linear(emb_size, 1, 1)

    def forward(self, x, mask, x_cond, cond_mask, t, h):
        device = x.device
        
        ## concat the h
        x_cond = th.concat([x_cond, h[:, None]], axis = -1)
        cond_mask = th.concat([cond_mask, th.ones_like(h[:, None]).to(device)], axis = -1)
        
        ## t and h embed
        t_emb = self.time_mlp(t)
        ## X
        x_emb = self.input_mlp1(x)
        ## masked positional embeddings
        pos = (1.0 * mask).long().cumsum(-1).to(device).float()  * mask
        pos_emb = self.pos_mlp(pos.to(device))
        ## concatenate the embedings together
        x = x_emb + t_emb[:, None, :] + pos_emb

        ## X cond
        x_cond_emb = self.input_mlp1(x_cond)
        ## masked positional embeddings
        pos = (1.0 * cond_mask).long().cumsum(-1).to(device).float()  * cond_mask
        pos_emb = self.pos_mlp(pos.to(device))
        ## concatenate the embedings together
        x_cond = x_cond_emb +  pos_emb

        ## feed into transformer
        res = self.transformer(x_cond, x, cond_mask[:, None, :], mask[:, None, :])
        res=self.final(res).squeeze(-1)
        
        return res

class skip_connection(nn.Module):
    def __init__(self, embed_size):
        super(skip_connection, self).__init__()
        self.lin1 = nn.Linear(embed_size, embed_size)
        self.lin2 = nn.Linear(embed_size, embed_size)
        self.act = nn.ReLU()

    def forward(self, x):
        y = self.lin1(x)
        y = self.act(y)
        y = x + self.lin2(y)
        return y

class N_PointClassifier(nn.Module):
    def __init__(self, encoder,embed_dim , n_max = 1000, alpha = 1.0):
        super(N_PointClassifier, self).__init__()
        self.encoder = encoder
        self.n_max = n_max
        self.fin = nn.Sequential(skip_connection(embed_dim),
                                nn.Linear(embed_dim, n_max + 1))
        self.bceloss = nn.BCEWithLogitsLoss()
        self.alpha = alpha

    def point_logits(self, x_cond, cond_mask, h):
        B = x_cond.shape[0]
        device = x_cond.device

        x_cond = th.concat([x_cond, h[:, None]], axis = -1)
        cond_mask = th.concat([cond_mask, th.ones_like(h[:, None]).to(device)], axis = -1)

        ## push data through the encoder (time = 0)
        x_cond = self.encoder.embed(x_cond, cond_mask, th.zeros(B).to(device))
        ## mean aggregate the realizations conditioning information
        x_cond = x_cond.mean(-2)
        return self.fin(x_cond)
    
    def get_n_points(self, x_cond, cond_mask, h):
        device = x_cond.device        
        B = x_cond.shape[0]
        ## return the logits
        point_logits = self.point_logits(x_cond, cond_mask, h)
        argmax_indices = th.argmax(point_logits, dim=1)  # shape [B]
        # Create an index tensor for broadcasting comparison
        T = point_logits.shape[1]
        index_tensor = th.arange(T, device=point_logits.device).unsqueeze(0)  # shape [1, T]
        # Compare each position to the argmax — produce a mask that's 1 to the left of (and including) the argmax
        mask = (index_tensor <= argmax_indices.unsqueeze(1)).float()  # shape [B, T]
        return mask
    
    def loss(self, x_cond, cond_mask, h, n_points):
        device = x_cond.device
        ## return the logits
        logits = self.point_logits(x_cond, cond_mask, h)
        B , L = logits.shape
        ## N points classifiers
        n_points_target = th.nn.functional.one_hot(n_points, num_classes = self.n_max + 1).to(device)
        
        BCE_loss = self.bceloss(logits, n_points_target.float())
        probs = torch.nn.functional.softmax(logits)

        arange = repeat( torch.arange(L, device = logits.device), 'l -> b l', b = B)
        
        dists = (n_points[:, None] - arange)**2
        OT_Loss = (self.alpha/ (self.n_max ** 2)) * (dists * probs).mean() 
        
        return BCE_loss + OT_Loss
    

from torch.distributions import Poisson, Categorical, MixtureSameFamily, Normal
import torch
import torch.nn.functional as F
from einops import repeat
from torch.distributions import Distribution


import torch
from torch.distributions import Distribution, constraints

class PositiveDiscreteGaussian(Distribution):
    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
    }
    support = constraints.positive_integer
    has_enumerate_support = True

    def __init__(self, loc, scale, max_value=20, validate_args=None):
        self.loc = loc
        self.scale = scale
        self.max_value = max_value

        # Support values: shape [1, 1, max_value] for broadcasting
        support = torch.arange(1, max_value + 1, dtype=loc.dtype, device=loc.device)
        self._support = support.view(*([1] * loc.ndim), -1)  # e.g. [1,1,...,max_value]

        # Shape: [*, max_value], broadcasted against loc/scale
        normal = torch.distributions.Normal(loc.unsqueeze(-1), scale.unsqueeze(-1))
        probs = normal.log_prob(self._support).exp()

        # Normalize over last dimension (discrete support)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        self._probs = probs
        self._batch_shape = loc.shape
        super().__init__(batch_shape=self._batch_shape, validate_args=validate_args)

    def sample(self, sample_shape=torch.Size()):
        cat = torch.distributions.Categorical(probs=self._probs)
        idx = cat.sample(sample_shape)
        return self._support.squeeze(-1).expand_as(idx)[..., idx]

    def log_prob(self, value):
        value = value.to(dtype=self._support.dtype)
        value_clamped = torch.clamp(value, 1, self.max_value)
        idx = (value_clamped - 1).long()

        probs_flat = self._probs.view(-1, self.max_value)
        idx_flat = idx.view(-1)
        log_probs = torch.log(probs_flat[torch.arange(probs_flat.size(0)), idx_flat])
        return log_probs.view(value.shape)

    def enumerate_support(self):
        return self._support


class N_PointClassifierMixture(nn.Module):
    def __init__(self, encoder, embed_dim , n_max = 1000, mixture_components = 5):
        super(N_PointClassifierMixture, self).__init__()
        self.encoder = encoder
        self.mixture_components = mixture_components
        self.n_max = n_max
        self.fin = nn.Sequential(skip_connection(embed_dim),
                                nn.Linear(embed_dim, 3*mixture_components))
        
    def produce_mixture(self, x_cond, cond_mask, h):
        B = x_cond.shape[0]
        device = x_cond.device
        # Append h to conditioning input
        x_cond = torch.cat([x_cond, h[:, None]], dim=-1)
        cond_mask = torch.cat([cond_mask, torch.ones_like(h[:, None]).to(device)], dim=-1)
        # Encoder pass
        x_encoded = self.encoder.embed(x_cond, cond_mask, torch.zeros(B).to(device))
        # Mean aggregation
        x_encoded = x_encoded.mean(-2)  # shape: (B, embed_dim)
        # Predict mixture parameters
        parameters = self.fin(x_encoded)  # shape: (B, 2 * mixture_components)
        # Split into logits and rates
        # Split into logits, means, and stds
        logits, means, stds = torch.chunk(parameters, 3, dim=-1)

        # Enforce positivity for standard deviations
        stds = F.softplus(stds) + 1e-3  # ensure strictly positive

        # Construct the mixture distribution
        mixture_distribution = Categorical(logits=logits)
        component_distribution = PositiveDiscreteGaussian(loc=means, scale=stds, max_value = self.n_max)
        mixture = MixtureSameFamily(
            mixture_distribution=mixture_distribution,
            component_distribution=component_distribution
        )

        return mixture

    def get_n_points(self, x_cond, cond_mask, h):
        B = x_cond.shape[0]
        ## return the logits
        mixture = self.produce_mixture(x_cond, cond_mask, h)
        num_points = mixture.sample()
        print('mixture shape {num_points}')
        n_points = repeat( torch.arange(self.n_max), 'l -> b l', b=B).to(x_cond.device)
        n_point_mask = (n_points <= num_points[:, None]).long()
        return n_point_mask

    def loss(self, x_cond, cond_mask, h, n_points):
        device = x_cond.device        
        B = x_cond.shape[0]
        ## return the logits
        mixture = self.produce_mixture(x_cond, cond_mask, h)
        nll = -mixture.log_prob(n_points)  # shape: (B,)
        return nll.mean() 


def make_encoder_model(
    N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    "Helper: Construct a model from hyperparameters."
    c = copy.deepcopy
    attn = MultiHeadAttention(h, d_model, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    transformer_encoder = Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N)

    point_data_model = PointDataModel(transformer_encoder, d_model)

    return point_data_model

def make_model(
    N=6, d_model=512, d_ff=2048, h=8, dropout=0.1, n_max = 1000, alpha = 1.0
):
    "Helper: Construct a model from hyperparameters."
    c = copy.deepcopy
    attn = MultiHeadAttention(h, d_model, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    transformer = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
    )

    point_data_model = PredictionPointDataModel(transformer, d_model)

    classifier_preprocessor = PointDataModel(Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N // 2), d_model)
    classifier = N_PointClassifier(classifier_preprocessor, d_model, n_max = n_max, alpha = alpha)

    return point_data_model, classifier