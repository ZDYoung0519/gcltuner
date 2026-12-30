"""Stage-specific LoRA for the linear layers in LLaVA."""
from dataclasses import dataclass

import torch
from torch import nn

from ..utils import PeftType
from .lora import LoraConfig, LoraModel


@dataclass
class EvoAlignConfig(LoraConfig):
    expert_num: int = 6
    stage: int = 0

    def __post_init__(self):
        self.peft_type = PeftType.EVOALIGN
        if not 0 <= self.stage < self.expert_num:
            raise ValueError("Invalid expert stage")
        if self.r <= 0 or self.r % self.expert_num:
            raise ValueError("Total rank must be divisible by expert_num")
        if self.bias != "none":
            raise ValueError("EvoAlign requires frozen backbone biases")


class EvoAlignLinear(nn.Linear):
    def __init__(self, target, config, adapter):
        super().__init__(target.in_features, target.out_features, bias=target.bias is not None)
        self.adapter = adapter
        self.scale = config.lora_alpha / config.r
        self.dropout = nn.Dropout(config.lora_dropout)
        self.routes = [(config.stage, 1.0)]
        rank = config.r // config.expert_num
        # Allocate only seen experts. PEFT replaces the base weight afterwards.
        self.lora_A = nn.ModuleDict({adapter: nn.ModuleList()})
        self.lora_B = nn.ModuleDict({adapter: nn.ModuleList()})
        for _ in range(config.stage + 1):
            self.lora_A[adapter].append(nn.Linear(self.in_features, rank, bias=False))
            b = nn.Linear(rank, self.out_features, bias=False)
            nn.init.zeros_(b.weight)
            self.lora_B[adapter].append(b)

    def forward(self, x):
        out = super().forward(x)
        for i, weight in self.routes:
            a = self.lora_A[self.adapter][i]
            b = self.lora_B[self.adapter][i]
            delta = b(a(self.dropout(x.to(a.weight.dtype))))
            if torch.is_tensor(weight):
                weight = weight.to(delta).view(-1, *([1] * (delta.ndim - 1)))
                if weight.size(0) != delta.size(0):
                    weight = weight.repeat_interleave(delta.size(0) // weight.size(0), dim=0)
            out = out + (delta * self.scale * weight).to(out.dtype)
        return out


class EvoAlignModel(LoraModel):
    def _create_new_module(self, lora_config, adapter_name, target):
        if not isinstance(target, nn.Linear):
            raise TypeError("EvoAlign supports linear targets only")
        return EvoAlignLinear(target, lora_config, adapter_name)

    def add_adapter(self, adapter_name, config=None):
        super().add_adapter(adapter_name, config)
        self.expert_layers = [m for m in self.model.modules() if isinstance(m, EvoAlignLinear)]
        for m in self.expert_layers:
            for pool in (m.lora_A[adapter_name], m.lora_B[adapter_name]):
                for i, layer in enumerate(pool):
                    layer.requires_grad_(i == config.stage and not config.inference_mode)

    def set_routes(self, routes):
        for layer in self.expert_layers:
            layer.routes = routes

    def inherit_experts(self):
        for layer in self.expert_layers:
            for pool in (layer.lora_A[layer.adapter], layer.lora_B[layer.adapter]):
                if len(pool) > 1:
                    pool[-1].load_state_dict(pool[-2].state_dict())
