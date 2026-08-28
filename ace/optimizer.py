"""Optimizer-state migration and checkpoint synchronization after ACE merging."""

import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from transformers import Trainer

def _state_step_to_float(v: Any) -> Optional[float]:
    if isinstance(v, torch.Tensor):
        if v.numel() != 1:
            return None
        return float(v.detach().item())
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _restore_step_type(step_value: float, template: Any) -> Any:
    if isinstance(template, torch.Tensor):
        return torch.tensor(step_value, device=template.device, dtype=template.dtype)
    if isinstance(template, int):
        return int(step_value)
    if isinstance(template, float):
        return float(step_value)
    return step_value


def _transform_b_state_tensor(t: torch.Tensor, key: str, scale: Any) -> torch.Tensor:
    # No B reparameterization: keep optimizer states as-is.
    return t


def _build_packed_state_tensor_chunks(
    *,
    opt,
    parts: List[Dict[str, Any]],
    key: str,
    cat_dim: int,
    is_b: bool,
) -> Optional[torch.Tensor]:
    chunks: List[torch.Tensor] = []
    any_tensor_state = False

    for part in parts:
        old_p = part["old"]
        old_state = opt.state.get(old_p, {})
        val = old_state.get(key, None)
        if torch.is_tensor(val) and tuple(val.shape) == tuple(old_p.shape):
            chunk = val.detach()
            any_tensor_state = True
        elif key in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
            chunk = torch.zeros_like(old_p, device=old_p.device, dtype=old_p.dtype)
        else:
            return None

        if is_b:
            chunk = _transform_b_state_tensor(chunk, key, part.get("scale", 1.0))
        chunks.append(chunk)

    if not chunks:
        return None
    if not any_tensor_state and key not in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
        return None
    return torch.cat(chunks, dim=cat_dim)


def _transfer_one_packed_state(
    *,
    opt,
    new_param: nn.Parameter,
    parts: List[Dict[str, Any]],
    cat_dim: int,
    is_b: bool,
) -> bool:
    key_set = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq", "step"}
    for part in parts:
        st = opt.state.get(part["old"], None)
        if isinstance(st, dict):
            key_set.update(st.keys())

    new_state: Dict[str, Any] = {}

    step_vals: List[float] = []
    step_templates: List[Any] = []
    for part in parts:
        st = opt.state.get(part["old"], None)
        if not isinstance(st, dict) or "step" not in st:
            continue
        sv = _state_step_to_float(st["step"])
        if sv is None:
            continue
        step_vals.append(sv)
        step_templates.append(st["step"])
    if step_vals:
        step_max = max(step_vals)
        tmpl = step_templates[0]
        new_state["step"] = _restore_step_type(step_max, tmpl)

    for key in sorted(key_set):
        if key == "step":
            continue
        packed_tensor = _build_packed_state_tensor_chunks(
            opt=opt,
            parts=parts,
            key=key,
            cat_dim=cat_dim,
            is_b=is_b,
        )
        if packed_tensor is not None:
            if packed_tensor.device != new_param.device:
                packed_tensor = packed_tensor.to(new_param.device)
            new_state[key] = packed_tensor
            continue

        for part in parts:
            st = opt.state.get(part["old"], None)
            if not isinstance(st, dict) or key not in st:
                continue
            v = st[key]
            new_state[key] = v.detach().clone() if torch.is_tensor(v) else v
            break

    if not new_state:
        return False

    opt.state[new_param] = new_state
    return True


def _transfer_optimizer_state_to_packed(opt, transfer_specs: List[Dict[str, Any]]) -> int:
    moved = 0
    for spec in transfer_specs:
        a_ok = _transfer_one_packed_state(
            opt=opt,
            new_param=spec["new_A"],
            parts=spec["A_parts"],
            cat_dim=0,
            is_b=False,
        )
        b_ok = _transfer_one_packed_state(
            opt=opt,
            new_param=spec["new_B"],
            parts=spec["B_parts"],
            cat_dim=1,
            is_b=True,
        )
        moved += int(a_ok) + int(b_ok)
    return moved


@torch.no_grad()
def _sync_packed_lora_to_peer_params(model: nn.Module) -> int:
    """
    Copy packed cluster LoRA params back into original peer LoRA tensors so that
    PEFT checkpoint save includes post-merge updates.
    """
    transfer_specs = getattr(model, "_cluster_state_transfers", None)
    if not transfer_specs:
        return 0

    copied = 0
    for spec in transfer_specs:
        new_A = spec.get("new_A", None)
        new_B = spec.get("new_B", None)
        if new_A is None or new_B is None:
            continue

        for part in spec.get("A_parts", []):
            old = part.get("old", None)
            if not isinstance(old, torch.Tensor):
                continue
            s = int(part["start"])
            e = int(part["end"])
            src = new_A[s:e]
            if src.device != old.device or src.dtype != old.dtype:
                src = src.to(device=old.device, dtype=old.dtype)
            old.copy_(src)
            copied += 1

        for part in spec.get("B_parts", []):
            old = part.get("old", None)
            if not isinstance(old, torch.Tensor):
                continue
            s = int(part["start"])
            e = int(part["end"])
            src = new_B[:, s:e]
            if src.device != old.device or src.dtype != old.dtype:
                src = src.to(device=old.device, dtype=old.dtype)
            old.copy_(src)
            copied += 1

    return copied


def _patch_trainer_save_model_for_packed_lora(trainer: Trainer):
    if getattr(trainer, "_cluster_save_model_patched", False):
        return

    orig_save_model = trainer.save_model

    def _save_model_with_sync(*args, **kwargs):
        copied = _sync_packed_lora_to_peer_params(trainer.model)
        if copied > 0:
            print(f"[merge][save] synced {copied} packed LoRA tensors into peer LoRA params before save")
        return orig_save_model(*args, **kwargs)

    trainer.save_model = _save_model_with_sync
    setattr(trainer, "_cluster_save_model_patched", True)


def _refresh_optimizer_for_packed_lora(trainer: Trainer):
    model = trainer.model
    remove_params = getattr(model, "_cluster_remove_lora_params", None)
    add_params = getattr(model, "_cluster_add_packed_params", None)
    transfer_specs = getattr(model, "_cluster_state_transfers", None)
    if not remove_params and not add_params and not transfer_specs:
        return

    opt = trainer.optimizer
    if opt is None:
        print("[merge][warn] optimizer is None; packed LoRA params were not injected")
        return

    remove_id_set = {id(p) for p in (remove_params or [])}
    add_params = [p for p in (add_params or []) if p.requires_grad]

    existing_ids = set()
    for group in opt.param_groups:
        kept = []
        for p in group["params"]:
            if id(p) in remove_id_set:
                continue
            kept.append(p)
            existing_ids.add(id(p))
        group["params"] = kept

    if len(opt.param_groups) == 0:
        opt.param_groups.append({"params": []})

    target_group = opt.param_groups[0]
    added = 0
    for p in add_params:
        pid = id(p)
        if pid in existing_ids:
            continue
        target_group["params"].append(p)
        existing_ids.add(pid)
        added += 1

    transferred = 0
    if transfer_specs:
        transferred = _transfer_optimizer_state_to_packed(opt=opt, transfer_specs=transfer_specs)

    for p in (remove_params or []):
        if p in opt.state:
            opt.state.pop(p, None)

    print(
        f"[merge][optim] removed={len(remove_id_set)} old LoRA params, "
        f"added={added} packed LoRA params, transferred_states={transferred}"
    )
    _patch_trainer_save_model_for_packed_lora(trainer)


def _safe_save_checkpoint(tr: Trainer, tokenizer, run_dir: str, name: str):
    out_dir = os.path.join(run_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    tr.save_model(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    try:
        tr.state.save_to_json(os.path.join(out_dir, "trainer_state.json"))
    except Exception:
        pass
    print(f"[checkpoint] Saved: {out_dir}")


