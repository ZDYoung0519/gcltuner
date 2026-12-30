from pathlib import Path

import torch
from torch import nn
from mmengine.dist import barrier, is_main_process

from gcltuner.model.llava import LLaVAModel
from xtuner.model.utils import prepare_inputs_labels_for_multimodal
from .itaa import ITAA
from projects.evoalign.tools.features import select_features


def instruction_outputs(encoder, tokenizer, texts, device):
    # The first token in causal CLIP cannot attend to the instruction.
    clean = [t.split("<image>")[-1].split(" ASSISTANT:")[0].strip() for t in texts]
    tokens = tokenizer(clean, padding=True, max_length=77, truncation=True,
                       return_tensors="pt").to(device)
    return encoder(**tokens)


def encode_instruction(encoder, tokenizer, texts, device):
    return instruction_outputs(encoder, tokenizer, texts, device).pooler_output


def routes_for(logits, temperature, top_k):
    if temperature <= 0 or top_k < 1:
        raise ValueError("Temperature and top_k must be positive")
    scores, ids = logits.float().topk(min(top_k, logits.size(1)), dim=1)
    probs = (scores / temperature).softmax(dim=1)
    weights = torch.zeros_like(logits, dtype=torch.float32).scatter_(1, ids, probs)
    active = weights.any(dim=0).nonzero().flatten().tolist()
    return [(i, weights[:, i:i+1].to(logits)) for i in active]


class EvoAlignLLaVAModel(LLaVAModel):
    def __init__(self, text_encoder, text_tokenizer, llm_lora, stage=0,
                 layers=(3, 8, 23), temperature_v=0.001, temperature_l=0.001,
                 top_k=3, router_path=None, previous_path=None,
                 feature_type="both", text_feature="pooled",
                 pretrained_pth=None, **kwargs):
        self.feature_type = feature_type
        self.text_feature = text_feature
        self.stage = stage
        lora = llm_lora.copy()
        lora["stage"] = stage
        super().__init__(llm_lora=lora, pretrained_pth=None, **kwargs)
        self.text_encoder = self._build_from_cfg_or_module(text_encoder).requires_grad_(False)
        self.text_tokenizer = self._build_from_cfg_or_module(text_tokenizer)
        v = self.visual_encoder.config.hidden_size
        t = self.text_encoder.config.hidden_size
        width = {"vision": v, "text": t, "both": v + t}[feature_type]
        self.router = nn.Linear(width, stage + 1, bias=False).requires_grad_(False)
        self.itaa = ITAA(v, t, self.llm.config.hidden_size, stage, layers)
        self.projector.requires_grad_(stage == 0)
        self.temperature_v = temperature_v
        self.temperature_l = temperature_l
        self.top_k = top_k
        self.router_path = router_path
        self.previous_path = previous_path
        self.order = []

        # Create and freeze all experts before the optimizer is built.
        if previous_path:
            self._restore(previous_path, stage - 1)
            self.llm.base_model.inherit_experts()
            self.itaa.inherit_experts()
        elif pretrained_pth and stage == 0:
            state = torch.load(pretrained_pth, map_location="cpu", weights_only=True)
            self.projector.load_state_dict({k.removeprefix("projector."): v
                                            for k, v in state.items() if k.startswith("projector.")})
        if router_path:
            router = torch.load(router_path, map_location="cpu", weights_only=True)
            self._check_features(router)
            order = router["order"]
            if len(order) != stage + 1 or order[:-1] != self.order:
                raise ValueError("Router and expert task orders differ")
            self.order = order
            self.router.load_state_dict(router["router"])

    def state_dict(self, *args, **kwargs):
        # The base LLaVA filter retains LoRA and the base projector only.
        state = super().state_dict(*args, **kwargs)
        for name in ("itaa", "router"):
            if name in self._modules:
                state.update(self._modules[name].state_dict(prefix=name + "."))
        return state

    def _adaptation(self):
        return {k: v.detach() for k, v in self.named_parameters()
                if k.startswith(("projector.", "itaa.")) or ".lora_" in k}

    def _check_features(self, state):
        if (state.get("feature_type", "both"), state.get("text_feature", "pooled")) != (
                self.feature_type, self.text_feature):
            raise ValueError("Router feature settings do not match checkpoint")

    def _restore(self, path, stage):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self._check_features(state)
        if state["stage"] != stage:
            raise ValueError(f"Expected stage {stage} in {path}")
        self.order = state["order"]
        if len(self.order) != stage + 1:
            raise ValueError("Invalid task history in checkpoint")
        expected = set(self._adaptation())
        if stage < self.stage:
            prefixes = ("itaa.experts.", "itaa.queries.")
            expected = {k for k in expected
                        if not k.startswith(tuple(f"{p}{self.stage}." for p in prefixes))
                        and f".default.{self.stage}." not in k}
        keys = set(state["weights"])
        if keys != expected:
            raise ValueError(f"Unexpected adaptation keys: {keys ^ expected}")
        self.load_state_dict(state["weights"], strict=False)
        if stage == self.stage:
            self.router.load_state_dict(state["router"])

    def load_checkpoint(self, ckpt_path):
        # The base constructor calls this with None before ITAA exists.
        if ckpt_path:
            self._restore(ckpt_path, self.stage)

    def before_task(self, runner):
        if not self.router_path or (self.stage and not self.previous_path):
            raise RuntimeError("Missing router or previous task state")
        self.log_trainable_parameters()

    def after_task(self, runner):
        # ZeRO-2 replicates model parameters. Include frozen experts explicitly.
        if is_main_process():
            out = Path(runner.work_dir) / "final.pth"
            state = dict(stage=self.stage, order=self.order, router=self.router.state_dict(),
                         feature_type=self.feature_type, text_feature=self.text_feature,
                         weights=self._adaptation())
            torch.save(state, out.with_suffix(".tmp"))
            out.with_suffix(".tmp").replace(out)
        barrier()

    def _prepare_data_for_llm(self, data, mode="loss"):
        pixels = data["pixel_values"].to(self.visual_encoder.dtype)
        with torch.no_grad():
            self.text_encoder.eval()
            self.visual_encoder.eval()
            vision = self.visual_encoder(pixels, output_hidden_states=True)
            encoded = instruction_outputs(self.text_encoder, self.text_tokenizer,
                                          data["text"], pixels.device)
            text = encoded.pooler_output
        if self.training:
            visual = language = [(self.stage, 1.0)]
        else:
            features = select_features(vision.last_hidden_state[:, 0],
                                       encoded.last_hidden_state[:, 0], text,
                                       self.feature_type, self.text_feature)
            logits = self.router(features.to(self.router.weight))
            visual = routes_for(logits, self.temperature_v, self.top_k)
            language = routes_for(logits, self.temperature_l, self.top_k)
        self.llm.base_model.set_routes(language)
        hidden = vision.hidden_states
        patches = hidden[self.visual_select_layer][:, 1:]
        # Reentrant checkpointing needs a grad-bearing input after frozen CLIP.
        if self.training and self.stage == 0 and self.projector.gradient_checkpointing:
            patches = patches.detach().requires_grad_(True)
        elif self.stage > 0:
            self.projector.eval()
        base = self.projector(patches)
        aligned = self.itaa(hidden, text, visual)
        inputs = dict(input_ids=data["input_ids"], pixel_values=base + aligned)
        if mode not in ("generate", "predict"):
            for key in ("position_ids", "attention_mask", "past_key_values", "labels"):
                inputs[key] = data.get(key)
        return prepare_inputs_labels_for_multimodal(llm=self.llm, **inputs)
