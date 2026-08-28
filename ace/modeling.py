"""Model-family detection, adapter target discovery, and MoE patches."""

import types
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from ace.data import is_target_linear_name

ATTN_QV_TARGETS = ("q_proj", "v_proj")

def is_llama_moe_model(model_name: str) -> bool:
    candidate = str(model_name or "").lower()
    return "llama-moe" in candidate or "llama_moe" in candidate


def is_moonlight_model(model_name: str) -> bool:
    return str(model_name or "") == "moonshotai/Moonlight-16B-A3B"


def is_kimi_model(model_name: str) -> bool:
    return str(model_name or "") == "moonshotai/Kimi-Linear-48B-A3B-Base"


def get_attn_implementation_for_model(model_name: str) -> str:
    if is_moonlight_model(model_name) or is_kimi_model(model_name) or is_llama_moe_model(model_name):
        return "eager"
    return "sdpa"


def load_tokenizer_for_model(model_name: str):
    kwargs = {"trust_remote_code": True}
    if is_llama_moe_model(model_name):
        kwargs["use_fast"] = False
    try:
        return AutoTokenizer.from_pretrained(model_name, **kwargs)
    except ValueError as exc:
        if "Converting from SentencePiece and Tiktoken failed" not in str(exc):
            raise
        kwargs["use_fast"] = False
        return AutoTokenizer.from_pretrained(model_name, **kwargs)


def _is_target_name(name: str, include_shared_expert: bool = False) -> bool:
    return is_target_linear_name(name, include_shared_expert=include_shared_expert)


def _is_llama_moe_fallback_target(name: str, mod: nn.Module) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    # LLaMA-MoE stores expert FFN weights as ParameterLists, so PEFT cannot
    # wrap them directly. Use attention projections and router gate networks.
    if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")):
        return True
    if ".mlp.gate." in name and "gate_network" in name:
        return True
    return False


def iter_target_linear_modules(
    model: nn.Module,
    include_shared_expert: bool = False,
    llama_moe_fallback: bool = False,
) -> Iterable[str]:
    # Return module "name" only: directly usable in LoRA target_modules
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _is_target_name(name, include_shared_expert=include_shared_expert):
            yield name
        elif llama_moe_fallback and _is_llama_moe_fallback_target(name, mod):
            yield name


def patch_moonlight_moe_training(model: nn.Module) -> None:
    def gate_forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32), None
        )
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        if self.topk_method == "noaux_tc":
            scores_for_choice = scores.view(bsz * seq_len, -1) + self.e_score_correction_bias.unsqueeze(0)
            group_scores = (
                scores_for_choice.view(bsz * seq_len, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
            )
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(bsz * seq_len, self.n_group, self.n_routed_experts // self.n_group)
                .reshape(bsz * seq_len, -1)
            )
            tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
            _, topk_idx = torch.topk(tmp_scores, k=self.top_k, dim=-1, sorted=False)
            topk_weight = scores.gather(1, topk_idx)
        else:
            raise NotImplementedError(
                f"insupportable TopK function for MoE gating: {self.topk_method}"
            )

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight

    def moe_forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weight.dtype)
        expert_mask = torch.nn.functional.one_hot(topk_idx, num_classes=len(self.experts)).permute(2, 0, 1)

        for expert_idx, expert in enumerate(self.experts):
            if expert is None:
                continue
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue
            expert_output = expert(hidden_states[token_indices])
            expert_weight = topk_weight[token_indices, weight_indices].unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, expert_output * expert_weight)

        y = final_hidden_states.type(hidden_states.dtype).view(*orig_shape)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y

    patched_gates = 0
    patched_moes = 0
    for module in model.modules():
        if module.__class__.__name__ == "MoEGate":
            module.forward = types.MethodType(gate_forward, module)
            patched_gates += 1
        elif module.__class__.__name__ == "DeepseekV3MoE":
            module.forward = types.MethodType(moe_forward, module)
            patched_moes += 1

    if patched_moes:
        print(f"[moonlight] patched MoE training forward: moes={patched_moes}, gates={patched_gates}")



def _is_attention_qv_name(name: str) -> bool:
    return any(name.endswith(f".{target}") or name == target for target in ATTN_QV_TARGETS)


def iter_attention_qv_linear_modules(model: nn.Module) -> Iterable[str]:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _is_attention_qv_name(name):
            yield name


