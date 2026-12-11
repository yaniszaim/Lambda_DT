"""Small sequence policies for the simulator (Transformer or history-MLP), and an imitation trainer."""
import math

import numpy as np
import torch
from torch import nn


class SeqPolicy(nn.Module):
    """Inputs: features (B, T, F) for the last T steps (zeros = padding) and a mask (B, T).
    head: 'simplex' (softmax over assets incl. cash, optional fixed cash), 'exposure' (sigmoid),
    or 'linear' (unconstrained positions)."""

    def __init__(self, n_in, n_out, arch='tf', context=8, hidden=64, layers=2, head='simplex',
                 fixed_cash=None, dropout=0.0):
        super().__init__()
        self.arch, self.context, self.head_kind, self.fixed_cash = arch, context, head, fixed_cash
        self.inp = nn.Linear(n_in, hidden)
        if arch == 'tf':
            self.pos = nn.Embedding(context, hidden)
            layer = nn.TransformerEncoderLayer(hidden, 4, 2*hidden, dropout, batch_first=True, norm_first=True)
            self.net = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            self.net = nn.Sequential(nn.Linear(hidden*context, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        n_head = n_out - (1 if (head == 'simplex' and fixed_cash is not None) else 0)
        self.out = nn.Linear(hidden, n_head)

    def forward(self, x, mask):
        h = self.inp(x)*mask[..., None]
        if self.arch == 'tf':
            h = h + self.pos(torch.arange(h.shape[1], device=h.device))[None]
            causal = torch.triu(torch.ones(h.shape[1], h.shape[1], dtype=torch.bool, device=h.device), 1)
            h = self.net(h, mask=causal)[:, -1]
        else:
            h = self.net(h.flatten(1))
        z = self.out(h)
        if self.head_kind == 'simplex':
            if self.fixed_cash is not None:
                w = (1-self.fixed_cash)*torch.softmax(z, -1)
                return torch.cat([w, torch.full_like(w[:, :1], self.fixed_cash)], -1)
            return torch.softmax(z, -1)
        if self.head_kind == 'exposure':
            return torch.sigmoid(z)
        return z


def window(seq, t, context):
    """seq: (N, L, F) array; returns the last `context` steps ending at t (inclusive) and a mask."""
    n, _, f = seq.shape
    out = np.zeros((n, context, f), np.float32)
    mask = np.zeros((n, context), np.float32)
    begin = max(0, t-context+1)
    k = t-begin+1
    out[:, context-k:] = seq[:, begin:t+1]
    mask[:, context-k:] = 1
    return out, mask


def train(model, sample, validate, updates=2000, lr=1e-3, weight_decay=1e-4, every=200, seed=0, clip=1.0):
    """sample(rng) -> (x, mask, target) tensors; validate() -> float loss. Best validation checkpoint kept."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, history = math.inf, None, []
    for step in range(updates+1):
        if step % every == 0 or step == updates:
            model.eval()
            with torch.no_grad():
                val = float(validate())
            history.append((step, val))
            if val < best:
                best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
            model.train()
        if step == updates:
            break
        for g in opt.param_groups:
            g['lr'] = lr*0.5*(1+math.cos(math.pi*step/updates))
        x, m, y = sample(rng)
        loss = ((model(x, m)-y)**2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    model.load_state_dict(best_state)
    model.eval()
    return dict(best_validation=best, history=history)
