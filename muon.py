"""Muon optimizer (Jordan et al., 2024), written from scratch.

SGD-momentum where each weight matrix's update is replaced by its nearest semi-orthogonal matrix
(computed with a Newton-Schulz iteration), so every direction in the update gets the same step size.
Used for the transformer's hidden matrices; embeddings and norm gains stay on AdamW.
"""
import torch


def orthogonalize(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315  # quintic coefficients tuned for fast convergence near 0
    X = G / (G.norm() + 1e-7)  # spectral norm <= Frobenius norm <= 1, inside the convergence region
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = orthogonalize(p.grad.lerp(buf, g["momentum"]), g["ns_steps"])  # Nesterov momentum
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"] * max(1, p.size(0) / p.size(1)) ** 0.5)
