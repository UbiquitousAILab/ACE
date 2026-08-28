"""Grouped adapter execution and optimizer-state migration for ACE."""

import os
import re
import types
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer

def _get_base_layer(m: nn.Module) -> nn.Module:
    # PEFT LoRA linear wrappers typically expose base_layer or get_base_layer()
    if hasattr(m, "base_layer"):
        return m.base_layer
    if hasattr(m, "get_base_layer"):
        return m.get_base_layer()
    return m


@torch.no_grad()
def _set_cluster_peers(m: nn.Module, peers: List[nn.Module]):
    # store peers (including self) on module
    setattr(m, "_cluster_peers", peers)


def _cluster_lora_sum_vectorized(
    x: torch.Tensor,
    peers: List[nn.Module],
    adapter_name: str,
    shared_dropout: Optional[nn.Module],
) -> torch.Tensor:
    """
    Computes sum_i (B_i(A_i(drop(x))) * scaling_i) in a vectorized way.

    - A_i.weight: (r, din)  (since A_i is nn.Linear(din -> r))
    - B_i.weight: (dout, r) (since B_i is nn.Linear(r -> dout))
    Build:
      A_cat = cat([A_i], dim=0) -> (n*r, din)
      B_cat = cat([scaling_i * B_i], dim=1) -> (dout, n*r)
    Then:
      z = linear(drop(x), A_cat) -> (..., n*r)
      y = linear(z, B_cat) -> (..., dout)
    """
    if not peers:
        # return zeros with dout inferred later by caller; caller should handle empty peers
        raise ValueError("peers is empty")

    x2 = shared_dropout(x) if shared_dropout is not None else x

    A_ws = []
    B_ws = []
    for p in peers:
        if (not hasattr(p, "lora_A")) or (adapter_name not in p.lora_A):
            continue
        if (not hasattr(p, "lora_B")) or (adapter_name not in p.lora_B):
            continue

        A = p.lora_A[adapter_name].weight  # (r, din)
        B = p.lora_B[adapter_name].weight  # (dout, r)

        if hasattr(p, "scaling") and adapter_name in p.scaling:
            s = p.scaling[adapter_name]
            if isinstance(s, torch.Tensor):
                s = s.to(B.dtype)
            else:
                s = float(s)
        else:
            s = 1.0

        A_ws.append(A)
        B_ws.append(B * s)

    if len(A_ws) == 0:
        return torch.zeros(
            x.shape[:-1] + (peers[0].lora_B[adapter_name].weight.shape[0],),
            device=x.device,
            dtype=x.dtype,
        )

    A_cat = torch.cat(A_ws, dim=0)  # (n*r, din)
    B_cat = torch.cat(B_ws, dim=1)  # (dout, n*r)

    if x2.dtype != A_cat.dtype:
        x2 = x2.to(A_cat.dtype)

    if A_cat.numel() == 0 or B_cat.numel() == 0:
        # no valid lora peers
        return torch.zeros(
            x.shape[:-1] + (peers[0].lora_B[adapter_name].weight.shape[0],),
            device=x.device,
            dtype=x.dtype,
        )

    # F.linear does: x @ W^T
    z = F.linear(x2, A_cat)  # (..., n*r)
    y = F.linear(z, B_cat)   # (..., dout)

    # Return in x dtype (match base output dtype)
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


def patch_forward_sum_cluster_lora_vectorized(
    m: nn.Module,
    adapter_name: str = "base_lora",
    shared_dropout_p: float = 0.0,
    use_peer_scaling: bool = True,  # currently always uses peer scaling if present
):
    """
    Patch a PEFT LoRA-wrapped Linear module so that:
      out = base(x) + SUM_{p in cluster_peers} LoRA_p(x)

    Requirements:
      - m._cluster_peers exists (list of peer modules), typically same (layer, kind)
      - Each peer has lora_A/lora_B for adapter_name
    """
    base = _get_base_layer(m)

    # create a *single* dropout module for this patched module
    shared_dropout = None
    if shared_dropout_p and shared_dropout_p > 0.0:
        shared_dropout = nn.Dropout(p=float(shared_dropout_p))

    def new_forward(self, x, *args, **kwargs):
        # 1) base output
        out = base(x)

        # 2) cluster LoRA sum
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


def _single_lora_delta_from_module(
    x: torch.Tensor,
    src: nn.Module,
    adapter_name: str,
    shared_dropout: Optional[nn.Module],
) -> Optional[torch.Tensor]:
    if (not hasattr(src, "lora_A")) or (adapter_name not in src.lora_A):
        return None
    if (not hasattr(src, "lora_B")) or (adapter_name not in src.lora_B):
        return None

    x2 = shared_dropout(x) if shared_dropout is not None else x

    A = src.lora_A[adapter_name].weight
    B = src.lora_B[adapter_name].weight
    if x2.dtype != A.dtype:
        x2 = x2.to(A.dtype)

    y = F.linear(F.linear(x2, A), B)
    if hasattr(src, "scaling") and adapter_name in src.scaling:
        s = src.scaling[adapter_name]
        if isinstance(s, torch.Tensor):
            y = y * s.to(device=y.device, dtype=y.dtype)
        else:
            y = y * float(s)

    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


def patch_forward_rep_cluster_lora(
    m: nn.Module,
    adapter_name: str = "base_lora",
    shared_dropout_p: float = 0.0,
):
    """
    Patch a PEFT LoRA-wrapped Linear module so that:
      out = base(x) + LoRA_rep(x)
    where rep is stored in m._cluster_rep.
    """
    base = _get_base_layer(m)
    shared_dropout = None
    if shared_dropout_p and shared_dropout_p > 0.0:
        shared_dropout = nn.Dropout(p=float(shared_dropout_p))

    def new_forward(self, x, *args, **kwargs):
        out = base(x)
        rep = getattr(self, "_cluster_rep", None)
        if rep is None:
            return out
        delta = _single_lora_delta_from_module(
            x=x,
            src=rep,
            adapter_name=adapter_name,
            shared_dropout=shared_dropout,
        )
        if delta is None:
            return out
        return out + delta

    m.forward = types.MethodType(new_forward, m)


class PackedClusterLoRA(nn.Module):
    def __init__(
        self,
        total_rank: int,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.A_cat = nn.Parameter(torch.empty((total_rank, in_features), dtype=dtype, device=device))
        self.B_cat = nn.Parameter(torch.empty((out_features, total_rank), dtype=dtype, device=device))
        # Per-rank scaling for LoRA sum semantics without reparameterizing B.
        self.register_buffer("scale_vec", torch.ones((total_rank,), dtype=dtype, device=device), persistent=False)


def _set_non_persistent_buffer(module: nn.Module, name: str, tensor: torch.Tensor):
    if name in module._buffers:
        module._buffers[name] = tensor
    else:
        module.register_buffer(name, tensor, persistent=False)


def _get_lora_scale(mod: nn.Module, adapter_name: str, ref_dtype: torch.dtype, ref_device: torch.device):
    if hasattr(mod, "scaling") and adapter_name in getattr(mod, "scaling", {}):
        s = mod.scaling[adapter_name]
        if isinstance(s, torch.Tensor):
            return s.to(device=ref_device, dtype=ref_dtype)
        return float(s)
    return 1.0


@torch.no_grad()
def _pack_cluster_lora_params(
    cluster_mods: List[nn.Module],
    adapter_name: str = "base_lora",
) -> Tuple[Optional[PackedClusterLoRA], List[nn.Parameter], Optional[Dict[str, Any]]]:
    entries: List[Tuple[torch.Tensor, torch.Tensor, Any]] = []
    removed_params: List[nn.Parameter] = []

    for mod in cluster_mods:
        if (not hasattr(mod, "lora_A")) or (adapter_name not in mod.lora_A):
            continue
        if (not hasattr(mod, "lora_B")) or (adapter_name not in mod.lora_B):
            continue
        A = mod.lora_A[adapter_name].weight
        B = mod.lora_B[adapter_name].weight
        entries.append((A, B, _get_lora_scale(mod, adapter_name, B.dtype, B.device)))
        removed_params.extend([A, B])

    if not entries:
        return None, [], None

    total_rank = int(sum(int(A.shape[0]) for A, _, _ in entries))
    in_features = int(entries[0][0].shape[1])
    out_features = int(entries[0][1].shape[0])
    dtype = entries[0][0].dtype
    device = entries[0][0].device

    packed = PackedClusterLoRA(
        total_rank=total_rank,
        in_features=in_features,
        out_features=out_features,
        dtype=dtype,
        device=device,
    )

    a_parts: List[Dict[str, Any]] = []
    b_parts: List[Dict[str, Any]] = []
    start = 0
    for A, B, scale in entries:
        r = int(A.shape[0])
        end = start + r
        packed.A_cat[start:end].copy_(A)
        packed.B_cat[:, start:end].copy_(B)
        if isinstance(scale, torch.Tensor):
            if scale.numel() != 1:
                raise ValueError("LoRA scaling tensor must be scalar")
            s_val = float(scale.detach().item())
        else:
            s_val = float(scale)
        packed.scale_vec[start:end].fill_(s_val)
        a_parts.append(
            {
                "old": A,
                "start": int(start),
                "end": int(end),
            }
        )
        b_parts.append(
            {
                "old": B,
                "start": int(start),
                "end": int(end),
                "scale": scale,
            }
        )
        start = end

    for p in removed_params:
        p.requires_grad_(False)

    transfer_spec = {
        "new_A": packed.A_cat,
        "new_B": packed.B_cat,
        "A_parts": a_parts,
        "B_parts": b_parts,
    }
    return packed, removed_params, transfer_spec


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
    z = F.linear(x2, packed.A_cat)
    scale_vec = getattr(packed, "scale_vec", None)
    if scale_vec is not None:
        if scale_vec.dtype == z.dtype:
            z.mul_(scale_vec)
        else:
            z.mul_(scale_vec.to(device=z.device, dtype=z.dtype))
    y = F.linear(z, packed.B_cat)
    if y.dtype != x.dtype:
        y = y.to(x.dtype)
    return y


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

            gate_cluster_id = -1
            if gate_map is not None:
                gate_cluster_id = int(gate_map[expert_idx].item())
            use_gate_cluster = (
                gate_cluster_id >= 0
                and gate_entry_cluster_ids is not None
                and gate_packed is not None
                and gate_cluster_id < len(gate_packed)
            )

            up_cluster_id = -1
            if up_map is not None:
                up_cluster_id = int(up_map[expert_idx].item())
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


def _expert_proj(expert_layer: nn.Module, kind: str) -> nn.Module:
    aliases = {
        "gate_proj": ("gate_proj", "w1"),
        "up_proj": ("up_proj", "w3"),
        "down_proj": ("down_proj", "w2"),
    }
    for attr in aliases.get(kind, (kind,)):
        if hasattr(expert_layer, attr):
            return getattr(expert_layer, attr)
    raise AttributeError(f"{expert_layer.__class__.__name__} has no projection for kind={kind}")


def _expert_mlp_with_optional_cluster_delta(
    *,
    expert_layer: nn.Module,
    current_state: torch.Tensor,
    hidden_states: torch.Tensor,
    flat_token_indices: torch.Tensor,
    expert_entry_indices: torch.Tensor,
    gate_map: Optional[torch.Tensor],
    up_map: Optional[torch.Tensor],
    gate_packed: Optional[nn.ModuleList],
    up_packed: Optional[nn.ModuleList],
    gate_entry_cluster_ids: Optional[torch.Tensor],
    up_entry_cluster_ids: Optional[torch.Tensor],
    gate_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    up_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    expert_idx: int,
) -> torch.Tensor:
    gate_cluster_id = -1
    if gate_map is not None:
        gate_cluster_id = int(gate_map[expert_idx].item())
    use_gate_cluster = (
        gate_cluster_id >= 0
        and gate_entry_cluster_ids is not None
        and gate_packed is not None
        and gate_cluster_id < len(gate_packed)
    )

    up_cluster_id = -1
    if up_map is not None:
        up_cluster_id = int(up_map[expert_idx].item())
    use_up_cluster = (
        up_cluster_id >= 0
        and up_entry_cluster_ids is not None
        and up_packed is not None
        and up_cluster_id < len(up_packed)
    )

    if not use_gate_cluster and not use_up_cluster:
        return expert_layer(current_state)

    gate_proj = _expert_proj(expert_layer, "gate_proj")
    up_proj = _expert_proj(expert_layer, "up_proj")
    down_proj = _expert_proj(expert_layer, "down_proj")

    if use_gate_cluster:
        gate_hidden = _base_linear_forward(gate_proj, current_state)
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
        gate_hidden = gate_proj(current_state)

    if use_up_cluster:
        up_hidden = _base_linear_forward(up_proj, current_state)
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
        up_hidden = up_proj(current_state)

    inter_hidden = expert_layer.act_fn(gate_hidden)
    inter_hidden.mul_(up_hidden)
    return down_proj(inter_hidden)


def _patch_selected_expert_moe_forward_for_cluster_sum(block: nn.Module):
    if getattr(block, "_cluster_sum_forward_patched", False):
        return

    def new_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weight.dtype)
        n_tokens = hidden_states.shape[0]
        top_k = int(topk_idx.shape[-1])
        flat_token_indices = (
            torch.arange(n_tokens, device=hidden_states.device).unsqueeze(1).expand(n_tokens, top_k).reshape(-1)
        )
        flat_experts = topk_idx.reshape(-1)
        flat_routing = topk_weight.reshape(-1)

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

        for expert_idx, expert_layer in enumerate(self.experts):
            if expert_layer is None:
                continue
            expert_entry_indices = torch.nonzero(flat_experts == int(expert_idx), as_tuple=False).flatten()
            if expert_entry_indices.numel() == 0:
                continue

            top_x = flat_token_indices.index_select(0, expert_entry_indices)
            current_state = hidden_states.index_select(0, top_x)
            current_routing = flat_routing.index_select(0, expert_entry_indices).unsqueeze(-1)

            current_hidden_states = _expert_mlp_with_optional_cluster_delta(
                expert_layer=expert_layer,
                current_state=current_state,
                hidden_states=hidden_states,
                flat_token_indices=flat_token_indices,
                expert_entry_indices=expert_entry_indices,
                gate_map=gate_map,
                up_map=up_map,
                gate_packed=gate_packed,
                up_packed=up_packed,
                gate_entry_cluster_ids=gate_entry_cluster_ids,
                up_entry_cluster_ids=up_entry_cluster_ids,
                gate_cache=gate_cache,
                up_cache=up_cache,
                expert_idx=int(expert_idx),
            )
            current_hidden_states.mul_(current_routing)
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(final_hidden_states.dtype))

        y = final_hidden_states.type(hidden_states.dtype).view(*orig_shape)
        if hasattr(self, "shared_experts") and getattr(self.config, "n_shared_experts", None) is not None:
            y = y + self.shared_experts(identity)
        if hasattr(self, "shared_experts") and getattr(self.config, "num_shared_experts", None) is not None:
            y = y + self.shared_experts(identity)
        return y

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


def _discover_cluster_sum_moe_blocks(model: nn.Module) -> Dict[int, Tuple[nn.Module, str]]:
    blocks: Dict[int, Tuple[nn.Module, str]] = {}
    pat = re.compile(r"layers\.(\d+)\.(mlp|block_sparse_moe)$")
    for name, mod in model.named_modules():
        m = pat.search(name)
        if m is None:
            continue
        cls_name = mod.__class__.__name__
        if cls_name in {"DeepseekV3MoE", "KimiSparseMoeBlock"}:
            blocks[int(m.group(1))] = (mod, "selected")
        elif hasattr(mod, "experts") and hasattr(mod, "gate") and hasattr(mod, "top_k"):
            blocks[int(m.group(1))] = (mod, "olmoe")
    return blocks


def _install_cluster_sum_runtime(
    model: nn.Module,
    sum_clusters_by_layer: Dict[int, Dict[str, List[Dict[str, Any]]]],
):
    moe_blocks = _discover_cluster_sum_moe_blocks(model)
    for layer, by_kind in sorted(sum_clusters_by_layer.items(), key=lambda kv: kv[0]):
        block_info = moe_blocks.get(int(layer), None)
        if block_info is None:
            print(f"[merge][warn] no MoE block found for layer={layer}; skip packed sum patch")
            continue
        block, block_kind = block_info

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
        if block_kind == "olmoe":
            _patch_olmoe_moe_forward_for_cluster_sum(block)
        else:
            _patch_selected_expert_moe_forward_for_cluster_sum(block)


