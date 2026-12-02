import torch as th
from einops import repeat
from torch.nn import Sequential, Linear, ReLU
import torch.nn as nn

class SinusoidalEmbedding(nn.Module):
    def __init__(self, size: int, scale: float = 1.0):
        super().__init__()
        self.size = size
        self.scale = scale

    def forward(self, x: th.Tensor):
        x = x * self.scale
        half_size = self.size // 2
        emb = th.log(th.Tensor([10000.0]).to(x.device)) / (half_size - 1)
        emb = th.exp(-emb * th.arange(half_size).to(x.device))
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = th.cat((th.sin(emb), th.cos(emb)), dim=-1)
        return emb

    def __len__(self):
        return self.size

class PositionalEmbedding(nn.Module):
    def __init__(self, size: int,  **kwargs):
        super().__init__()
        self.layer = SinusoidalEmbedding(size, **kwargs)

    def forward(self, x: th.Tensor):
        return self.layer(x)

class LearnedEmbedding(nn.Module):
    def __init__(self, input_dim: int, emb_size: int):
        super().__init__()
        self.embedding = nn.Linear(input_dim, emb_size)

    def forward(self, x: th.Tensor):
        return self.embedding(x)


class Block(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.ff = nn.Linear(size, size)
        self.act = nn.GELU()

    def forward(self, x: th.Tensor):
        return x + self.act(self.ff(x))

class ConvBlock(nn.Module):
    def __init__(self, size: int, kernel_size : int, dilation : int):
        super().__init__()
        self.conv = nn.Conv1d(size, size, kernel_size, padding = 'same', dilation = dilation)
        self.act = nn.GELU()

    def forward(self, x: th.Tensor):
        return x + self.act(self.conv(x))

class MLP(nn.Module):
    def __init__(self, hidden_size: int = 64, hidden_layers: int = 3, emb_size: int = 128):
        super().__init__()

        self.time_mlp = nn.Sequential(
                        PositionalEmbedding(emb_size),
                        Linear(emb_size, emb_size)
                        )
        self.input_mlp1 = nn.Sequential(
                        PositionalEmbedding(emb_size, scale=25.0),
                        Linear(emb_size, emb_size)
                        )

        concat_size = emb_size
        
        layers = [nn.Linear(concat_size, hidden_size), nn.ReLU()]
        for _ in range(hidden_layers):
            layers.append(Block(hidden_size))
        layers.append(nn.Linear(hidden_size, 1))
        self.joint_mlp = nn.Sequential(*layers)

    def forward(self, x, t):
        x_emb = self.input_mlp1(x[:, 0])
        t_emb = self.time_mlp(t)
        ## concatenate the embedings together ()
        x = x_emb + t_emb[:, None, :]
        x = self.joint_mlp(x).squeeze()
        return x

class DilationBlock(nn.Module):
    def __init__(self, size: int, kernel_size = (7, 7, 7), dilations = (3, 5, 10)):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv1d(size, size, kernel, padding = 'same', dilation = dilation) for kernel, dilation in zip(kernel_size, dilations)])
        self.act = nn.GELU()
        self.out = nn.Conv1d(size, size, 3, padding = 'same')

    def forward(self, x: th.Tensor):
        temp = 0
        for c in self.conv:
            temp += c(x)
        x = x + self.act(temp)
        return x + self.act(self.out(x))

class CNN(nn.Module):
    def __init__(self, hidden_size: int = 128, num_blocks = 4,
                conv_features =[(5,3), (5,3), (3,1), (3,1)], emb_size: int = 256):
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
                        PositionalEmbedding(emb_size, scale=25.0),
                        Linear(emb_size, emb_size)
                        )

        concat_size = emb_size

        self.linear1 = nn.Sequential( nn.Linear(concat_size, hidden_size), nn.ReLU() )
        layers = []
        for i in range(num_blocks):
            layers.append(DilationBlock(hidden_size))
        for d in conv_features:
            layers.append(ConvBlock(hidden_size, d[0], d[1]))
        layers.append(nn.Conv1d(hidden_size, 1, 1))
        self.joint_mlp = nn.Sequential(*layers)

    def forward(self, x, t):
        device = x.device

        x = x[:,0]
        x_emb = self.input_mlp1(x)
        t_emb = self.time_mlp(t)
        
        ## masked positional embeddings
        pos = th.arange(x.shape[-1])[None, :].to(device)  * (x > 0.0)
        pos_emb = self.pos_mlp(pos.to(device))

        ## concatenate the embedings together ()
        x = x_emb + t_emb[:, None, :] + pos_emb
        
        x = self.linear1(x)
        x = repeat(x, 'b l c -> b c l')
        x = self.joint_mlp(x).squeeze()
        
        return x

## turn the CNN into an encoder
class ENCODER(CNN):

    def __init__(self, hidden_size, num_blocks,conv_features, emb_size):
        super().__init__(hidden_size, num_blocks,conv_features, emb_size)
        layers = layers[:-1]
        layers.append(nn.Conv1d(hidden_size, emb_size, 1))
        self.joint_mlp = nn.Sequential(*layers)

    def forward(self, x, t):
        device = x.device

        x = x[:,0]
        x_emb = self.input_mlp1(x)
        t_emb = self.time_mlp(t)
        
        ## masked positional embeddings
        pos = th.arange(x.shape[-1])[None, :].to(device)  * (x > 0.0)
        pos_emb = self.pos_mlp(pos.to(device))

        ## concatenate the embedings together ()
        x = x_emb + t_emb[:, None, :] + pos_emb
        
        x = self.linear1(x)
        x = repeat(x, 'b l c -> b c l')
        x = self.joint_mlp(x)
        
        return x