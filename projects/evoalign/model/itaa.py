"""Instruction-guided alignment across CLIP hidden layers."""
import torch
from torch import nn


class ITAA(nn.Module):
    def __init__(self, vision_dim, text_dim, llm_dim, stage, layers):
        super().__init__()
        self.layers = layers

        def projector():
            return nn.Sequential(nn.Linear(vision_dim, vision_dim, bias=False),
                                 nn.ReLU(), nn.Linear(vision_dim, llm_dim, bias=False))

        def alignment():
            return nn.Linear(text_dim, vision_dim, bias=False)

        self.shared = nn.ModuleList(projector() for _ in layers)
        self.shared_query = alignment()
        self.shared.requires_grad_(stage == 0)
        self.shared_query.requires_grad_(stage == 0)
        self.experts = nn.ModuleList()
        self.queries = nn.ModuleList()
        for i in range(stage + 1):
            pool = nn.ModuleList(projector() for _ in layers)
            self.experts.append(pool.requires_grad_(i == stage))
            self.queries.append(alignment().requires_grad_(i == stage))

    def inherit_experts(self):
        for pool in (self.experts, self.queries):
            if len(pool) > 1:
                pool[-1].load_state_dict(pool[-2].state_dict())

    def forward(self, hidden, text, routes):
        query = self.shared_query(text)
        for i, weight in routes:
            query = query + self.queries[i](text) * weight

        keys = torch.stack([hidden[k][:, 0] for k in self.layers], dim=1)
        scores = torch.bmm(keys, query.unsqueeze(-1)) / query.size(-1) ** 0.5
        attention = scores.float().softmax(dim=1).to(keys)
        fused = 0
        for j, k in enumerate(self.layers):
            patches = hidden[k][:, 1:]
            value = self.shared[j](patches)
            for i, weight in routes:
                scale = weight.unsqueeze(-1) if torch.is_tensor(weight) else weight
                value = value + self.experts[i][j](patches) * scale
            fused = fused + value * attention[:, j:j+1]
        return fused
    
