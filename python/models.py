"""AI-RAN Lab. LS pilot pairs to residual corrections for even and odd subcarriers."""
import math

import torch
from torch import nn

import numpy as np

from waveform import channels, noise

NPILOT = 72

PARAMETERS = {"cnn": 1634, "transformer": 1646}


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 2, 5, padding=2))

    def forward(self, z):
        return self.net(z.transpose(1, 2)).transpose(1, 2)


class ResidualTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        d = 12
        pos = torch.arange(NPILOT, dtype=torch.float32)[:, None]
        angles = pos * torch.exp(-math.log(10000.)*torch.arange(0, d, 2)/d)
        self.register_buffer("position", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
        self.embed = nn.Linear(2, d)
        self.layer = nn.TransformerEncoderLayer(
            d, 3, dim_feedforward=36, dropout=0., batch_first=True, norm_first=True)
        self.out = nn.Linear(d, 2)

    def forward(self, z):
        return self.out(self.layer(self.embed(z) + self.position))


def make_model(kind):
    net = {"cnn": ResidualCNN, "transformer": ResidualTransformer}[kind]()
    if sum(p.numel() for p in net.parameters()) != PARAMETERS[kind]:
        raise RuntimeError("unexpected parameter count")
    return net


def midpoint(z):
    """Odd positions between pilots. Replicate last pilot at band edge."""
    return torch.cat(((z[:, :-1]+z[:, 1:])*.5, z[:, -1:]), dim=1)


JOINT_PARAMETERS = {"cnn": 1796, "transformer": 1672}


def model(kind):
    net = make_model(kind)
    if kind == "cnn":
        net.net[-1] = nn.Conv1d(16, 4, 5, padding=2)
    else:
        net.out = nn.Linear(12, 4)
    if sum(p.numel() for p in net.parameters()) != JOINT_PARAMETERS[kind]:
        raise RuntimeError("unexpected number of parameters")
    return net


def export(net,family):
    weights=net.state_dict()
    result=[]
    def layer(prefix):
        w=weights[prefix+".weight"].numpy()
        b=weights[prefix+".bias"].numpy()
        result.extend([w.transpose(2,1,0) if w.ndim==3 else w.T,b])
    if family==1:
        for j in ("0","2","4"):
            layer("net."+j)
    else:
        layer("embed")
        result.append(weights["position"].numpy())
        layer("layer.norm1")
        result.extend([weights["layer.self_attn.in_proj_weight"].numpy().T,
                       weights["layer.self_attn.in_proj_bias"].numpy()])
        for key in ("layer.self_attn.out_proj","layer.norm2","layer.linear1","layer.linear2","out"):
            layer(key)
    return np.concatenate([a.ravel() for a in result]).astype("<f4")


def training_data(seed, count=512):
    """Independent noisy LS observations and complex channel residual targets."""
    rng = np.random.default_rng(seed)
    h = channels(rng, count)
    std = 10**(-rng.uniform(1., 8., (count, 1))/20) / np.sqrt(2)
    z = h[:, ::2] + (noise(rng, (count, 72))*std).astype('<c8')
    x = torch.view_as_real(torch.from_numpy(z))
    return x, torch.cat((torch.view_as_real(torch.from_numpy(h[:, ::2]))-x,
                         torch.view_as_real(torch.from_numpy(h[:, 1::2]))-midpoint(x)), dim=-1)


def train(kind, seed=733):
    torch.manual_seed(seed)
    net = model(kind)
    x, y = training_data(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    for _ in range(8):
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss = (net(x[idx])-y[idx]).square().sum(dim=-1).mean()/2
            loss.backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def predict(net, pilots):
    """Reference estimate including the interpolation shortcut."""
    z = torch.view_as_real(torch.from_numpy(pilots)).unsqueeze(0)
    h = net(z) + torch.cat((z, midpoint(z)), dim=-1)
    return torch.view_as_complex(h.reshape(144, 2).contiguous()).numpy()
