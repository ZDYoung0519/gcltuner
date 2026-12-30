"""Two CPU stages, with real tiny Llama and CLIP networks and no downloads."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import (BatchEncoding, CLIPTextConfig, CLIPTextModel,
                          CLIPVisionConfig, CLIPVisionModel, LlamaConfig, LlamaForCausalLM)
from peft import EvoAlignConfig
from gcltuner.engine.hooks import ContinualLearningHook
from projects.evoalign.model.llava import EvoAlignLLaVAModel, routes_for
from projects.evoalign.tools.train_router import fit, summarize


class Tokens(nn.Module):
    def forward(self, prompts, **kwargs):
        return BatchEncoding({"input_ids": torch.tensor([[1, 3+i, 2] for i in range(len(prompts))])})


def build(stage, path=None, previous=None):
    torch.manual_seed(10)
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2))
    dims = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                num_attention_heads=2)
    vision = CLIPVisionModel(CLIPVisionConfig(**dims, image_size=8, patch_size=4))
    text = CLIPTextModel(CLIPTextConfig(**dims, vocab_size=32))
    return EvoAlignLLaVAModel(
        llm=llm, visual_encoder=vision, text_encoder=text, text_tokenizer=Tokens(),
        llm_lora=dict(type=EvoAlignConfig, expert_num=2, r=4, lora_alpha=8,
                      task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]),
        stage=stage, layers=[1, 2], freeze_llm=True, freeze_visual_encoder=True,
        use_activation_checkpointing=True, router_path=path, previous_path=previous)


def test_stages():
    torch.manual_seed(42)
    settings = SimpleNamespace(epochs=2, clusters=2, batch_size=8, lr=0.01, weight_decay=0.)
    memory, previous, head = [], None, None
    ids = torch.tensor([[1, -200, 3, 5], [1, -200, 6, 8]])
    batch = dict(input_ids=ids, labels=ids.masked_fill(ids < 0, -100),
                 pixel_values=torch.randn(2, 3, 8, 8), text=["a", "b"])
    hook = ContinualLearningHook()
    with tempfile.TemporaryDirectory() as tmp:
        for stage in range(2):
            memory.append(summarize(torch.randn(12, 16) + stage, 2))
            head = fit(memory, head, settings, "cpu")
            router = Path(tmp) / "router.pth"
            torch.save(dict(router=head, order=[3, 0][:stage + 1]), router)
            model = build(stage, router, previous)
            runner = SimpleNamespace(model=model, work_dir=tmp)
            hook.before_train(runner)
            if stage:
                assert torch.equal(model.itaa.queries[0].weight, model.itaa.queries[1].weight)
                for k, v in old.items():
                    assert torch.equal(v, model._adaptation()[k]), k
                for layer in model.llm.base_model.expert_layers:
                    for pool in (layer.lora_A["default"], layer.lora_B["default"]):
                        assert torch.equal(pool[0].weight, pool[1].weight)
            optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
            loss = model(batch)["loss"]
            assert loss.isfinite()
            loss.backward()
            optim.step()
            for k, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, k
            if stage:
                for k, v in old.items():
                    assert torch.equal(v, model._adaptation()[k]), k
            assert set(model._adaptation()).issubset(model.state_dict())
            hook.after_train(runner)
            previous = Path(tmp) / "final.pth"
            old = torch.load(previous, weights_only=True)["weights"]
            restored = build(stage)
            restored.load_checkpoint(previous)
            with torch.no_grad():
                torch.testing.assert_close(restored.eval()(batch)["loss"], model.eval()(batch)["loss"])
    routes = routes_for(torch.eye(2), 0.1, 1)
    assert torch.equal(torch.cat([w for _, w in routes], 1), torch.eye(2))
    print("EVOALIGN_OK")


if __name__ == "__main__":
    test_stages()
