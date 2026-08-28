"""Checkpoint loading and grouped-adapter reconstruction for evaluation."""

import argparse
import ast
import csv
import glob
import os
import re
import time
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from ace.cka import discover_expert_proj_modules
from ace.data import patch_transformers_flash_attn_with_kernels

def _patch_dynamic_cache_legacy_api() -> None:
    try:
        from transformers.cache_utils import DynamicCache
    except Exception:
        return

    if not hasattr(DynamicCache, "get_seq_length"):
        return

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, new_seq_length=None, layer_idx=0: self.get_seq_length(layer_idx)


_patch_dynamic_cache_legacy_api()


def _is_moonlight_model(model_name: str) -> bool:
    return model_name == "moonshotai/Moonlight-16B-A3B"


def _is_kimi_model(model_name: str) -> bool:
    return model_name == "moonshotai/Kimi-Linear-48B-A3B-Base"


def _model_load_kwargs(model_name: str, **kwargs) -> Dict[str, Any]:
    if _is_moonlight_model(model_name):
        kwargs.setdefault("trust_remote_code", True)
        kwargs.setdefault("attn_implementation", "eager")
    if _is_kimi_model(model_name):
        patch_transformers_flash_attn_with_kernels()
        kwargs.setdefault("trust_remote_code", True)
        kwargs.setdefault("attn_implementation", "eager")
    return kwargs


def _generation_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    if _is_moonlight_model(args.model_name):
        return {"use_cache": False}
    return {}


def _get_base_layer(m: nn.Module) -> nn.Module:
    if hasattr(m, "base_layer"):
        return m.base_layer
    if hasattr(m, "get_base_layer"):
        return m.get_base_layer()
    return m


def _synchronize_for_timing() -> None:
    if not torch.cuda.is_available():
        return
    for device_idx in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device_idx)


def _call_with_inference_timing(fn: Callable[..., Any], *args, **kwargs) -> Tuple[Any, float]:
    _synchronize_for_timing()
    start = time.perf_counter()
    output = fn(*args, **kwargs)
    _synchronize_for_timing()
    return output, time.perf_counter() - start

def _resolve_cuda_device(gpu_id: int) -> str:
    if not torch.cuda.is_available():
        return "cpu"

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        visible_ids = [part.strip() for part in visible.split(",") if part.strip()]
        gpu_id_str = str(gpu_id)
        if gpu_id_str in visible_ids:
            return f"cuda:{visible_ids.index(gpu_id_str)}"
        if 0 <= gpu_id < torch.cuda.device_count():
            return f"cuda:{gpu_id}"
        return "cuda:0"

    return f"cuda:{gpu_id}"


def _cluster_lora_sum_vectorized(
    x: torch.Tensor,
    peers: List[nn.Module],
    adapter_name: str,
    shared_dropout: Optional[nn.Module],
) -> torch.Tensor:
    if not peers:
        raise ValueError("peers is empty")

    x2 = shared_dropout(x) if shared_dropout is not None else x
    A_ws = []
    B_ws = []

    first_A = peers[0].lora_A[adapter_name].weight
    if x2.dtype != first_A.dtype:
        x2 = x2.to(first_A.dtype)

    for p in peers:
        if (not hasattr(p, "lora_A")) or (adapter_name not in p.lora_A):
            continue
        if (not hasattr(p, "lora_B")) or (adapter_name not in p.lora_B):
            continue

        A = p.lora_A[adapter_name].weight
        B = p.lora_B[adapter_name].weight
        if hasattr(p, "scaling") and adapter_name in p.scaling:
            s = p.scaling[adapter_name]
            if isinstance(s, torch.Tensor):
                s = s.to(B.dtype)
            else:
                s = torch.tensor(float(s), device=B.device, dtype=B.dtype)
        else:
            s = torch.tensor(1.0, device=B.device, dtype=B.dtype)

        A_ws.append(A)
        B_ws.append(B * s)

    if len(A_ws) == 0:
        return torch.zeros(
            x.shape[:-1] + (peers[0].lora_B[adapter_name].weight.shape[0],),
            device=x.device,
            dtype=x.dtype,
        )

    A_cat = torch.cat(A_ws, dim=0)
    B_cat = torch.cat(B_ws, dim=1)
    z = F.linear(x2, A_cat)
    y = F.linear(z, B_cat)

    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


def patch_forward_sum_cluster_lora_vectorized(
    m: nn.Module,
    adapter_name: str = "base_lora",
    shared_dropout_p: float = 0.0,
):
    base = _get_base_layer(m)
    shared_dropout = nn.Dropout(p=float(shared_dropout_p)) if shared_dropout_p > 0.0 else None

    def new_forward(self, x, *args, **kwargs):
        out = base(x)
        peers = getattr(self, "_cluster_peers", None)
        if not peers:
            return out
        lora_sum = _cluster_lora_sum_vectorized(
            x=x,
            peers=peers,
            adapter_name=adapter_name,
            shared_dropout=shared_dropout,
        )
        return out + lora_sum

    m.forward = types.MethodType(new_forward, m)


class PackedClusterLoRA(nn.Module):
    def __init__(self, A_cat: torch.Tensor, B_cat: torch.Tensor):
        super().__init__()
        self.register_buffer("A_cat", A_cat, persistent=False)
        self.register_buffer("B_cat", B_cat, persistent=False)


def _get_lora_scale(mod: nn.Module, adapter_name: str, ref_dtype: torch.dtype, ref_device: torch.device):
    if hasattr(mod, "scaling") and adapter_name in getattr(mod, "scaling", {}):
        s = mod.scaling[adapter_name]
        if isinstance(s, torch.Tensor):
            return s.to(device=ref_device, dtype=ref_dtype)
        return float(s)
    return 1.0


@torch.no_grad()
def _pack_cluster_lora_from_modules(
    cluster_mods: List[nn.Module],
    adapter_name: str = "base_lora",
) -> Optional[PackedClusterLoRA]:
    A_ws: List[torch.Tensor] = []
    B_ws: List[torch.Tensor] = []

    for mod in cluster_mods:
        if (not hasattr(mod, "lora_A")) or (adapter_name not in mod.lora_A):
            continue
        if (not hasattr(mod, "lora_B")) or (adapter_name not in mod.lora_B):
            continue

        A = mod.lora_A[adapter_name].weight.detach()
        B = mod.lora_B[adapter_name].weight.detach()
        scale = _get_lora_scale(mod, adapter_name, B.dtype, B.device)
        if isinstance(scale, torch.Tensor):
            B = B * scale.to(device=B.device, dtype=B.dtype)
        else:
            B = B * float(scale)

        A_ws.append(A)
        B_ws.append(B)

    if len(A_ws) == 0:
        return None

    A_cat = torch.cat(A_ws, dim=0).contiguous()
    B_cat = torch.cat(B_ws, dim=1).contiguous()
    return PackedClusterLoRA(A_cat=A_cat, B_cat=B_cat)


def _base_linear_forward(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    base = _get_base_layer(mod)
    x2 = x
    if x2.dtype != base.weight.dtype:
        x2 = x2.to(base.weight.dtype)
    y = F.linear(x2, base.weight, getattr(base, "bias", None))
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


def _packed_cluster_lora_forward(x: torch.Tensor, packed: PackedClusterLoRA) -> torch.Tensor:
    x2 = x
    if x2.dtype != packed.A_cat.dtype:
        x2 = x2.to(packed.A_cat.dtype)
    y = F.linear(F.linear(x2, packed.A_cat), packed.B_cat)
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


def _set_non_persistent_buffer(module: nn.Module, name: str, tensor: torch.Tensor):
    if name in module._buffers:
        module._buffers[name] = tensor
    else:
        module.register_buffer(name, tensor, persistent=False)


def _get_cluster_delta_slice(
    *,
    cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    entry_cluster_ids: torch.Tensor,
    cluster_id: int,
    packed_modules: nn.ModuleList,
    hidden_states: torch.Tensor,
    flat_token_indices: torch.Tensor,
    expert_entry_indices: torch.Tensor,
) -> torch.Tensor:
    if cluster_id not in cache:
        cluster_entry_indices = torch.nonzero(entry_cluster_ids == int(cluster_id), as_tuple=False).flatten()
        x_c = hidden_states.index_select(0, flat_token_indices.index_select(0, cluster_entry_indices))
        delta_c = _packed_cluster_lora_forward(x_c, packed_modules[cluster_id])
        cache[cluster_id] = (cluster_entry_indices, delta_c)

    cluster_entry_indices, delta_c = cache[cluster_id]
    local_positions = torch.searchsorted(cluster_entry_indices, expert_entry_indices)
    return delta_c.index_select(0, local_positions)


def _patch_olmoe_moe_forward_for_cluster_sum(block: nn.Module):
    if getattr(block, "_cluster_sum_forward_patched", False):
        return

    def new_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate(hidden_states)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        n_tokens = hidden_states.shape[0]
        top_k = int(self.top_k)
        flat_token_indices = (
            torch.arange(n_tokens, device=hidden_states.device).unsqueeze(1).expand(n_tokens, top_k).reshape(-1)
        )
        flat_experts = selected_experts.reshape(-1)
        flat_routing = routing_weights.reshape(-1)

        gate_map = getattr(self, "_cluster_gate_map", None)
        up_map = getattr(self, "_cluster_up_map", None)
        gate_packed = getattr(self, "_cluster_gate_packed", None)
        up_packed = getattr(self, "_cluster_up_packed", None)

        gate_entry_cluster_ids = None
        if isinstance(gate_map, torch.Tensor) and gate_packed is not None and len(gate_packed) > 0:
            gate_entry_cluster_ids = gate_map.index_select(0, flat_experts)
        up_entry_cluster_ids = None
        if isinstance(up_map, torch.Tensor) and up_packed is not None and len(up_packed) > 0:
            up_entry_cluster_ids = up_map.index_select(0, flat_experts)

        gate_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        up_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        for expert_idx in range(self.num_experts):
            expert_entry_indices = torch.nonzero(flat_experts == int(expert_idx), as_tuple=False).flatten()
            if expert_entry_indices.numel() == 0:
                continue

            top_x = flat_token_indices.index_select(0, expert_entry_indices)
            current_state = hidden_states.index_select(0, top_x)
            current_routing = flat_routing.index_select(0, expert_entry_indices).unsqueeze(-1)
            expert_layer = self.experts[expert_idx]

            gate_cluster_id = int(gate_map[expert_idx].item()) if isinstance(gate_map, torch.Tensor) else -1
            use_gate_cluster = (
                gate_cluster_id >= 0
                and gate_entry_cluster_ids is not None
                and gate_packed is not None
                and gate_cluster_id < len(gate_packed)
            )
            up_cluster_id = int(up_map[expert_idx].item()) if isinstance(up_map, torch.Tensor) else -1
            use_up_cluster = (
                up_cluster_id >= 0
                and up_entry_cluster_ids is not None
                and up_packed is not None
                and up_cluster_id < len(up_packed)
            )

            if not use_gate_cluster and not use_up_cluster:
                current_hidden_states = expert_layer(current_state)
            else:
                if use_gate_cluster:
                    gate_hidden = _base_linear_forward(expert_layer.gate_proj, current_state)
                    gate_hidden.add_(
                        _get_cluster_delta_slice(
                            cache=gate_cache,
                            entry_cluster_ids=gate_entry_cluster_ids,
                            cluster_id=gate_cluster_id,
                            packed_modules=gate_packed,
                            hidden_states=hidden_states,
                            flat_token_indices=flat_token_indices,
                            expert_entry_indices=expert_entry_indices,
                        )
                    )
                else:
                    gate_hidden = expert_layer.gate_proj(current_state)

                if use_up_cluster:
                    up_hidden = _base_linear_forward(expert_layer.up_proj, current_state)
                    up_hidden.add_(
                        _get_cluster_delta_slice(
                            cache=up_cache,
                            entry_cluster_ids=up_entry_cluster_ids,
                            cluster_id=up_cluster_id,
                            packed_modules=up_packed,
                            hidden_states=hidden_states,
                            flat_token_indices=flat_token_indices,
                            expert_entry_indices=expert_entry_indices,
                        )
                    )
                else:
                    up_hidden = expert_layer.up_proj(current_state)

                inter_hidden = expert_layer.act_fn(gate_hidden)
                inter_hidden.mul_(up_hidden)
                current_hidden_states = expert_layer.down_proj(inter_hidden)

            current_hidden_states.mul_(current_routing)
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        # Qwen2-MoE has an additional shared expert branch.
        # Keep this path to preserve the original block behavior after patching.
        if hasattr(self, "shared_expert") and hasattr(self, "shared_expert_gate"):
            shared_expert_output = self.shared_expert(hidden_states)
            shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
            final_hidden_states = final_hidden_states + shared_expert_output.to(final_hidden_states.dtype)

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits

    block.forward = types.MethodType(new_forward, block)
    setattr(block, "_cluster_sum_forward_patched", True)


def _discover_olmoe_moe_blocks(model: nn.Module) -> Dict[int, nn.Module]:
    blocks: Dict[int, nn.Module] = {}
    pat = re.compile(r"layers\.(\d+)\.mlp$")
    for name, mod in model.named_modules():
        m = pat.search(name)
        if m is None:
            continue
        if not (hasattr(mod, "experts") and hasattr(mod, "gate") and hasattr(mod, "top_k")):
            continue
        blocks[int(m.group(1))] = mod
    return blocks


def _install_cluster_sum_runtime(
    model: nn.Module,
    sum_clusters_by_layer: Dict[int, Dict[str, List[Dict[str, Any]]]],
) -> int:
    patched_blocks = 0
    moe_blocks = _discover_olmoe_moe_blocks(model)

    for layer, by_kind in sorted(sum_clusters_by_layer.items(), key=lambda kv: kv[0]):
        block = moe_blocks.get(int(layer), None)
        if block is None:
            continue

        num_experts = int(getattr(block, "num_experts", len(getattr(block, "experts", []))))
        gate_map = torch.full((num_experts,), -1, dtype=torch.long, device=block.gate.weight.device)
        up_map = torch.full((num_experts,), -1, dtype=torch.long, device=block.gate.weight.device)

        gate_clusters = by_kind.get("gate_proj", [])
        up_clusters = by_kind.get("up_proj", [])

        gate_packed = nn.ModuleList()
        for cid, info in enumerate(gate_clusters):
            gate_packed.append(info["packed"])
            for e in info["experts"]:
                if 0 <= int(e) < num_experts:
                    gate_map[int(e)] = int(cid)

        up_packed = nn.ModuleList()
        for cid, info in enumerate(up_clusters):
            up_packed.append(info["packed"])
            for e in info["experts"]:
                if 0 <= int(e) < num_experts:
                    up_map[int(e)] = int(cid)

        block._cluster_gate_packed = gate_packed
        block._cluster_up_packed = up_packed
        _set_non_persistent_buffer(block, "_cluster_gate_map", gate_map)
        _set_non_persistent_buffer(block, "_cluster_up_map", up_map)
        _patch_olmoe_moe_forward_for_cluster_sum(block)
        patched_blocks += 1

    return patched_blocks


def _parse_cluster_field(cluster_text: str) -> List[int]:
    try:
        parsed = ast.literal_eval(cluster_text)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    out = []
    for v in parsed:
        try:
            out.append(int(v))
        except Exception:
            continue
    return out


def _default_merge_actions_csv(checkpoint_path: str) -> str:
    """
    Pick merge_actions_step*.csv automatically from sibling cka_merge directory.

    Priority:
    1) largest merge step <= checkpoint step (if checkpoint-XXX is parseable)
    2) otherwise latest (largest) merge step
    Fallback keeps previous legacy path (step100) for backward compatibility.
    """
    cka_merge_dir = os.path.abspath(os.path.join(checkpoint_path, "../cka_merge"))
    pattern = os.path.join(cka_merge_dir, "merge_actions_step*.csv")
    candidates = glob.glob(pattern)

    step_to_path: List[Tuple[int, str]] = []
    for p in candidates:
        m = re.search(r"merge_actions_step(\d+)\.csv$", os.path.basename(p))
        if m:
            step_to_path.append((int(m.group(1)), p))

    if not step_to_path:
        return os.path.join(checkpoint_path, "../cka_merge", "merge_actions_step100.csv")

    step_to_path.sort(key=lambda x: x[0])

    ckpt_name = os.path.basename(os.path.normpath(checkpoint_path))
    m_ckpt = re.search(r"checkpoint-(\d+)", ckpt_name)
    if m_ckpt:
        ckpt_step = int(m_ckpt.group(1))
        valid = [x for x in step_to_path if x[0] <= ckpt_step]
        if valid:
            return valid[-1][1]

    return step_to_path[-1][1]


@torch.no_grad()
def apply_cluster_sum_from_merge_actions(
    model: nn.Module,
    checkpoint_path: str,
    adapter_name: str = "base_lora",
    merge_actions_csv: Optional[str] = None,
) -> Tuple[int, int]:
    csv_path = merge_actions_csv or _default_merge_actions_csv(checkpoint_path)
    if not os.path.isfile(csv_path):
        print(f"[cluster-sum] merge actions csv not found: {csv_path}")
        return 0, 0

    proj_modules, _ = discover_expert_proj_modules(model)
    if not proj_modules:
        print("[cluster-sum] no expert projection modules found")
        return 0, 0

    applied_actions = 0
    packed_clusters = 0
    sum_clusters_by_layer: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            action = str(row.get("action", "")).strip()
            if action and action != "sum":
                continue

            try:
                layer = int(row.get("layer", -1))
            except Exception:
                continue
            kind = str(row.get("kind", "")).strip()
            if not kind:
                continue

            cluster = _parse_cluster_field(str(row.get("cluster", "")))
            if len(cluster) < 2:
                continue

            cluster_mods = []
            actual_experts = []
            for expert in cluster:
                key = (layer, expert, kind)
                if key not in proj_modules:
                    continue
                cluster_mods.append(proj_modules[key])
                actual_experts.append(int(expert))
            if len(cluster_mods) < 2:
                continue

            packed = _pack_cluster_lora_from_modules(
                cluster_mods=cluster_mods,
                adapter_name=adapter_name,
            )
            if packed is None:
                continue
            sum_clusters_by_layer.setdefault(int(layer), {}).setdefault(str(kind), []).append(
                {
                    "experts": actual_experts,
                    "packed": packed,
                }
            )
            packed_clusters += 1
            applied_actions += 1

    patched_blocks = _install_cluster_sum_runtime(
        model=model,
        sum_clusters_by_layer=sum_clusters_by_layer,
    )

    print(
        f"[cluster-sum] applied actions={applied_actions}, "
        f"packed_clusters={packed_clusters}, patched_blocks={patched_blocks} from {csv_path}"
    )
    return applied_actions, patched_blocks


