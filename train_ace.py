"""Train ACE adapters for a mixture-of-experts language model.

See ``scripts/train_ace.sh`` for a reproducible example command.
"""

from ace.cka import (
    ActivationStore, discover_expert_proj_modules, register_moe_input_hooks,
    project_lora_only, pairwise_cka_from_shared_outputs,
)
from ace.clustering import louvain_clustering
from ace.data import (
    align_model_token_ids_with_tokenizer, get_dataset_converter,
    load_hf_dataset_train, patch_kimi_moe_training,
    patch_transformers_flash_attn_with_kernels,
)
from ace.modeling import (
    iter_attention_qv_linear_modules, iter_target_linear_modules,
    patch_moonlight_moe_training,
)
from ace.optimizer import _refresh_optimizer_for_packed_lora, _safe_save_checkpoint
from ace.runtime import (
    _install_cluster_sum_runtime, _pack_cluster_lora_params,
    patch_forward_rep_cluster_lora,
)
from ace.training import (
    _print_prompt_preview, build_efficiency_report,
    build_train_dataset_from_samples, print_efficiency_report,
    save_efficiency_report, trainer_tokenizer_kwargs,
)


import argparse
import json
import os
import random
import datetime
import math
import time
import re
import inspect
from typing import Any, Dict, List, Tuple, Iterable, Optional
from tqdm.auto import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from transformers.trainer_callback import TrainerCallback
from peft import LoraConfig, get_peft_model


import types
# import torch
# import torch.nn as nn
import torch.nn.functional as F

import wandb

os.environ["TOKENIZERS_PARALLELISM"] = "false"
SHARED_EXPERT_PREFIX = "shared_expert."
TIME = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# CKA utilities (reused from analysis script)
# Historical CKA interface (
#     ActivationStore,
#     discover_expert_proj_modules,
#     register_moe_input_hooks,
#     project_expert_outputs_on_shared_input,
#     pairwise_cka_from_shared_outputs,
# )



class CappedActivationStore(ActivationStore):
    """
    Optional cap on the number of captured MoE input tokens per layer.
    Capturing in bf16 reduces CKA staging overhead, then we upcast to fp32 for CKA.
    """

    def __init__(self, max_tokens_per_layer: int = 0, capture_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.max_tokens_per_layer = int(max_tokens_per_layer)
        self.capture_dtype = capture_dtype
        self._n_tokens_by_layer: Dict[int, int] = {}

    def add_moe_in(self, layer: int, x: torch.Tensor):
        if x.dim() != 3:
            return
        B, S, H = x.shape
        flat = x.reshape(B * S, H)
        if self.current_attn_mask is not None:
            am = self.current_attn_mask
            if am.device != flat.device:
                am = am.to(flat.device, non_blocking=True)
            am = am.reshape(B * S).bool()
            flat = flat[am]
        if flat.numel() == 0:
            return

        if self.max_tokens_per_layer > 0:
            cur = int(self._n_tokens_by_layer.get(layer, 0))
            remain = self.max_tokens_per_layer - cur
            if remain <= 0:
                return
            if flat.shape[0] > remain:
                flat = flat[:remain]
            self._n_tokens_by_layer[layer] = cur + int(flat.shape[0])

        flat = flat.detach()
        if self.capture_dtype is not None and flat.dtype != self.capture_dtype:
            flat = flat.to(dtype=self.capture_dtype)
        self.moe_in.setdefault(layer, []).append(flat)

    def all_layers_full(self, layers: List[int]) -> bool:
        if self.max_tokens_per_layer <= 0:
            return False
        for layer in layers:
            if int(self._n_tokens_by_layer.get(int(layer), 0)) < self.max_tokens_per_layer:
                return False
        return True

    def get_moe_in_layer(self) -> Dict[int, torch.Tensor]:
        out = super().get_moe_in_layer()
        for layer, x in out.items():
            if x.dtype != torch.float32:
                out[layer] = x.float()
        return out


@torch.no_grad()
def initialize_lora_same(model: nn.Module, adapter_name: str = "base_lora") -> int:
    """
    Force identical LoRA initialization for all modules that share the same shape.
    - lora_A: copy the first encountered tensor per (out_features, in_features)
    - lora_B: copy the first encountered tensor per (out_features, in_features)
    """
    template_a: Dict[Tuple[int, int], torch.Tensor] = {}
    template_b: Dict[Tuple[int, int], torch.Tensor] = {}
    touched = 0

    for mod in model.modules():
        if not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
            continue
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue

        lora_a = mod.lora_A[adapter_name]
        lora_b = mod.lora_B[adapter_name]

        key_a = (lora_a.weight.shape[0], lora_a.weight.shape[1])
        key_b = (lora_b.weight.shape[0], lora_b.weight.shape[1])

        if key_a not in template_a:
            template_a[key_a] = lora_a.weight.detach().clone()
        else:
            lora_a.weight.copy_(template_a[key_a])

        if key_b not in template_b:
            template_b[key_b] = lora_b.weight.detach().clone()
        else:
            lora_b.weight.copy_(template_b[key_b])

        touched += 1

    return touched



@torch.no_grad()
def reinitialize_lora_random(
    mod: nn.Module,
    adapter_name: str = "base_lora",
    b_std: float = 0.01,
):
    """Randomly re-initialize LoRA(A,B) weights for a single LoRA-wrapped Linear module.

    Notes:
      - LoRA_A: Kaiming-uniform (fan_in)
      - LoRA_B: small Gaussian N(0, b_std)
    """
    if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
        return False
    if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
        return False

    lora_a = mod.lora_A[adapter_name]
    lora_b = mod.lora_B[adapter_name]

    nn.init.kaiming_uniform_(lora_a.weight, a=math.sqrt(5))
    nn.init.zeros_(lora_b.weight)

    if getattr(lora_a, "bias", None) is not None:
        nn.init.zeros_(lora_a.bias)
    if getattr(lora_b, "bias", None) is not None:
        nn.init.zeros_(lora_b.bias)
    return True

@torch.no_grad()
def compute_cka_and_merge(
    model: nn.Module,
    tokenizer,
    dataset,
    device: torch.device,
    out_dir: str,
    merge_gamma: float,
    louvain_mode: str,
    louvain_baseline: Optional[float],
    louvain_top_k: int,
    louvain_symmetrize_mode: str,
    louvain_max_iter: int,
    louvain_max_levels: int,
    merge_kinds: List[str],
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    merge_step: int,
    cka_token_budget,
    cluster_reset_mode: str = "keep",
    adapter_name: str = "base_lora",
    cka_batch_size: int = 1,
    cka_min_tokens: int = 128,
    cka_chunk_tokens: int = 8192,
    cka_max_tokens_per_layer: int = 0,
    cka_loader_workers: int = 2,
    cluster_forward_mode: str = "sum",
    max_sum_cluster_size: int = 0,
    merge_cluster_mode: str = "louvain",
):
    """
    Layer-wise / kind-wise CKA merge (NO averaging across layers):

    1) Build shared MoE inputs X per layer using forward_pre_hook.
    2) For each (layer, kind), compute pairwise linear CKA across experts on the SAME shared X.
    3) For each (layer, kind), run Louvain modularity clustering on the CKA matrix.
    4) For each cluster, pick representative expert by ||LoRA_B||_F at that SAME (layer, kind).
    5) Apply merge policy PER (layer, kind):
       - mna  : reset-only merge-and-acquire (representative keeps LoRA; others reset)
       - none : compute + log only
    """
    os.makedirs(out_dir, exist_ok=True)

    t_total0 = time.perf_counter()

    # Discover expert proj modules (only gate/up as defined in cka.py NAME_RE)
    proj_modules, moe_prefix_by_layer = discover_expert_proj_modules(model)
    if not proj_modules:
        print("[merge][cka] No expert proj modules discovered. Skipping.")
        return None

    experts_all = sorted({expert for (_, expert, _) in proj_modules.keys()})
    print(
        f"[merge][cka] discovered experts: {len(experts_all)} "
        f"(max_id={max(experts_all) if experts_all else 'NA'})"
    )

    # Register hooks to capture MoE inputs
    store = CappedActivationStore(max_tokens_per_layer=int(cka_max_tokens_per_layer))
    hooks = register_moe_input_hooks(model, store, moe_prefix_by_layer)

    # Sample batches from dataset (TensorDataset: input_ids, labels)
    from torch.utils.data import DataLoader

    def cka_collate(batch):
        input_ids = torch.stack([x[0] for x in batch])
        attention_mask = (input_ids != tokenizer.pad_token_id).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    g_cka = torch.Generator()
    g_cka.manual_seed(0) 
    cka_workers = max(0, int(cka_loader_workers))
    loader = DataLoader(
        dataset,
        batch_size=cka_batch_size,
        shuffle=False,
        collate_fn=cka_collate,
        generator=g_cka,
        num_workers=cka_workers,
        pin_memory=bool(device.type == "cuda"),
        persistent_workers=bool(cka_workers > 0),
    )

    model.eval()
    capture_layers = [int(x) for x in moe_prefix_by_layer.keys()]

    token_budget = int(cka_token_budget)
    tokens_seen = 0

    for i, batch in enumerate(loader):
        # Stop after reaching the token budget.
        if tokens_seen >= token_budget:
            break

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        if device.type == "cuda":
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
        else:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

        store.current_attn_mask = attention_mask

        # Count valid tokens, excluding padding.
        tokens_seen += int(attention_mask.sum().item())

        with torch.no_grad():
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

        # Also stop when the optional per-layer token cap is reached.
        if store.all_layers_full(capture_layers):
            print(
                f"[merge][cka] reached cka_max_tokens_per_layer={cka_max_tokens_per_layer}; "
                f"stop capture at batch={i + 1}"
            )
            break

    X_by_layer = store.get_moe_in_layer()
    target = int(cka_token_budget)
    for layer in list(X_by_layer.keys()):
        if X_by_layer[layer].shape[0] > target:
            X_by_layer[layer] = X_by_layer[layer][:target]

    for h in hooks:
        h.remove()
    store.current_attn_mask = None

    if not X_by_layer:
        print("[merge][cka] No MoE inputs captured. Skipping.")
        return None

    layers = sorted(X_by_layer.keys())
    print(
        f"[merge][cka] captured MoE inputs for {len(layers)} layers"
    )

    # ---- Compute per-(layer,kind) CKA matrices ----
    t_cka0 = time.perf_counter()

    per_layer_kind = {}  # (layer, kind) -> (exp_list, cka_matrix_np, n_tokens_used)
    for layer in tqdm(layers, desc="CKA: layers", leave=True):
        X = X_by_layer[layer]
        if X.shape[0] < cka_min_tokens:
            continue

        X_dev = X.detach()
        if X_dev.dtype != torch.float32:
            X_dev = X_dev.float()

        for kind in tqdm(merge_kinds,desc=f"CKA: layer {layer}",leave=False):
            shared_out = {}
            for e in tqdm(experts_all, desc=f"experts L{layer} {kind}", leave=False):
                proj = proj_modules.get((layer, e, kind), None)
                if proj is None:
                    continue
                Y = project_lora_only(
                    proj_mod=proj,
                    X=X_dev,
                    chunk_tokens=cka_chunk_tokens,
                )
                if Y.numel() == 0:
                    continue
                shared_out[e] = Y

            if len(shared_out) < 2:
                continue

            exp_list, m_mat, n_tokens = pairwise_cka_from_shared_outputs(
                shared_out,
                min_tokens=cka_min_tokens,
            )
            if int(n_tokens) < cka_min_tokens:
                continue
            m_np = m_mat.detach().cpu().numpy()

            per_layer_kind[(layer, kind)] = (exp_list, m_np, int(n_tokens))

            # Save raw per-layer-kind CKA matrix for inspection
            csv_name = f"cka_layer{layer:02d}_{kind}_step{merge_step}.csv"
            np.savetxt(os.path.join(out_dir, csv_name), m_np, delimiter=",")

    t_cka1 = time.perf_counter()

    # ---- Apply merges PER (layer, kind), based ONLY on that matrix ----
    t_merge0 = time.perf_counter()

    requested_mode = str(cluster_forward_mode).lower()
    if requested_mode not in {"sum", "rep"}:
        print(f"[merge][warn] unknown cluster_forward_mode={cluster_forward_mode}; fallback to 'sum'")
        requested_mode = "sum"

    sum_clusters_by_layer: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    removed_lora_params: List[nn.Parameter] = []
    added_packed_params: List[nn.Parameter] = []
    state_transfer_specs: List[Dict[str, Any]] = []
    per_layer_kind_louvain: Dict[str, Dict[str, Any]] = {}

    actions = []
    for (layer, kind), (exp_list, m_np, n_tokens) in sorted(per_layer_kind.items(), key=lambda x: (x[0][0], x[0][1])):
        n_local = len(exp_list)
        if n_local < 2:
            continue

        m_for_merge = np.asarray(m_np, dtype=np.float64)
        m_for_merge = 0.5 * (m_for_merge + m_for_merge.T)
        np.fill_diagonal(m_for_merge, 0.0)

        top_k_opt: Optional[int]
        if int(louvain_top_k) <= 0:
            top_k_opt = None
        else:
            top_k_opt = int(louvain_top_k)

        if str(merge_cluster_mode).lower() == "full_expert":
            local_groups = [list(range(n_local))]
            q_local = float("nan")
            louvain_info = {"baseline_used": 0.0}
        else:
            local_groups, q_local, louvain_info = louvain_clustering(
                S=m_for_merge,
                gamma=float(merge_gamma),
                mode=str(louvain_mode),
                baseline=louvain_baseline,
                top_k=top_k_opt,
                symmetrize_mode=str(louvain_symmetrize_mode),
                tol=1e-10,
                max_iter=int(louvain_max_iter),
                max_levels=int(louvain_max_levels),
                seed=0,
            )
        per_layer_kind_louvain[f"{int(layer)}::{str(kind)}"] = {
            "Q": float(q_local),
            "num_clusters_raw": int(len(local_groups)),
            "baseline_used": float(louvain_info.get("baseline_used", 0.0)),
        }

        clusters = []
        for g in local_groups:
            cl = sorted(int(exp_list[int(idx)]) for idx in g)
            if len(cl) >= 2:
                clusters.append(cl)
        clusters.sort(key=lambda x: (len(x), x[0]), reverse=True)

        if not clusters:
            continue

        # Representative selection: LoRA_B Fro norm (per (layer, kind))
        importance = {e: 0.0 for e in set(sum(clusters, []))}
        for e in list(importance.keys()):
            mod = proj_modules.get((layer, e, kind), None)
            if mod is None:
                continue
            if hasattr(mod, "lora_B") and adapter_name in getattr(mod, "lora_B", {}):
                w = mod.lora_B[adapter_name].weight.detach().float()
                importance[e] = float(torch.norm(w, p="fro").item())

        exp_to_local = {int(e): int(i) for i, e in enumerate(exp_list)}
        for cl in clusters:
            # rep = max(cl, key=lambda e: (importance.get(e, 0.0), -e))
            # cka_anchor: choose expert with largest summed intra-cluster CKA.
            rep_scores: Dict[int, float] = {}
            for e in cl:
                i = exp_to_local.get(int(e), None)
                if i is None:
                    rep_scores[int(e)] = float("-inf")
                    continue
                score = 0.0
                for other in cl:
                    if int(other) == int(e):
                        continue
                    j = exp_to_local.get(int(other), None)
                    if j is None:
                        continue
                    score += float(m_for_merge[i, j])
                rep_scores[int(e)] = score
            if all(not np.isfinite(v) for v in rep_scores.values()):
                rep = int(min(cl))
            else:
                rep = max(cl, key=lambda e: (rep_scores.get(int(e), float("-inf")), -int(e)))
            cluster_mods = [
                proj_modules[(layer, e, kind)]
                for e in cl
                if (layer, e, kind) in proj_modules
            ]
            if not cluster_mods:
                continue

            if str(cluster_reset_mode).lower() == "rand_non_anchor":
                if len(cl) < 2:
                    continue
                for e in cl:
                    if int(e) == int(rep):
                        continue
                    mm_reset = proj_modules.get((layer, e, kind), None)
                    if mm_reset is None:
                        continue
                    _ok = reinitialize_lora_random(mm_reset, adapter_name=adapter_name)
                    if not _ok:
                        print(f"[merge][warn] failed to re-init LoRA for (layer={layer}, expert={e}, kind={kind})")


            apply_mode = requested_mode
            if apply_mode == "sum" and int(max_sum_cluster_size) > 0 and len(cl) > int(max_sum_cluster_size):
                apply_mode = "rep"

            if apply_mode == "rep":
                rep_mod = proj_modules.get((layer, rep, kind), None)
                if rep_mod is None:
                    continue
                for mm in cluster_mods:
                    mm._cluster_rep = rep_mod
                    mm._cluster_peers = None
                    patch_forward_rep_cluster_lora(
                        mm,
                        adapter_name=adapter_name,
                        shared_dropout_p=0.0,
                    )
            else:
                packed, removed, transfer_spec = _pack_cluster_lora_params(
                    cluster_mods=cluster_mods,
                    adapter_name=adapter_name,
                )
                if packed is None:
                    continue
                sum_clusters_by_layer.setdefault(int(layer), {}).setdefault(str(kind), []).append(
                    {
                        "experts": [int(e) for e in cl],
                        "packed": packed,
                    }
                )
                removed_lora_params.extend(removed)
                added_packed_params.extend([packed.A_cat, packed.B_cat])
                if transfer_spec is not None:
                    state_transfer_specs.append(transfer_spec)

            actions.append(
                {
                    "action": str(apply_mode),
                    "layer": int(layer),
                    "kind": str(kind),
                    "cluster": [int(e) for e in cl],
                    "rep": int(rep),
                    "n_tokens": int(n_tokens),
                }
            )

    if sum_clusters_by_layer:
        _install_cluster_sum_runtime(model=model, sum_clusters_by_layer=sum_clusters_by_layer)

    # Keep optimizer refresh metadata on model for callback-time rebinding.
    dedup_removed: Dict[int, nn.Parameter] = {}
    for p in removed_lora_params:
        dedup_removed[id(p)] = p
    dedup_added: Dict[int, nn.Parameter] = {}
    for p in added_packed_params:
        dedup_added[id(p)] = p

    setattr(model, "_cluster_remove_lora_params", list(dedup_removed.values()))
    setattr(model, "_cluster_add_packed_params", list(dedup_added.values()))
    setattr(model, "_cluster_state_transfers", state_transfer_specs)

    t_merge1 = time.perf_counter()
    t_total1 = time.perf_counter()

    log = {
        "merge_step": int(merge_step),
        "merge_gamma": float(merge_gamma),
        "merge_cluster_mode": str(merge_cluster_mode),
        "louvain_mode": str(louvain_mode),
        "louvain_baseline": None if louvain_baseline is None else float(louvain_baseline),
        "louvain_top_k": int(louvain_top_k),
        "louvain_symmetrize_mode": str(louvain_symmetrize_mode),
        "louvain_max_iter": int(louvain_max_iter),
        "louvain_max_levels": int(louvain_max_levels),
        "merge_kinds": list(merge_kinds),
        "timings_sec": {
            "cka": float(t_cka1 - t_cka0),
            "merge_apply": float(t_merge1 - t_merge0),
            "total": float(t_total1 - t_total0),
        },
        "per_layer_kind": {
            f"{k[0]}::{k[1]}": {"experts": v[0], "n_tokens": v[2]}
            for k, v in per_layer_kind.items()
        },
        "per_layer_kind_louvain": per_layer_kind_louvain,
        "actions": actions,
    }

    with open(os.path.join(out_dir, f"merge_decisions_step{merge_step}.json"), "w") as f:
        json.dump(log, f, indent=None, separators=(",", ":"), ensure_ascii=False)

    csv_path = os.path.join(out_dir, f"merge_actions_step{merge_step}.csv")
    with open(csv_path, "w") as f:
        f.write("action,layer,kind,rep,cluster,n_tokens\n")
        for a in actions:
            f.write(
                f"{a.get('action')},{a.get('layer')},{a.get('kind')},{a.get('rep')},"
                f"\"{a.get('cluster')}\",{a.get('n_tokens','')}\n"
            )

    print(f"[merge] gamma={merge_gamma} kinds={merge_kinds} actions={len(actions)}")
    print(
        f"[merge][timing] cka={t_cka1 - t_cka0:.2f}s "
        f"merge_apply={t_merge1 - t_merge0:.2f}s total={t_total1 - t_total0:.2f}s"
    )
    return log


class CKAMergeCallback(TrainerCallback):
    """
    Fix: do NOT rely on kwargs['trainer'] (often not provided).
    Instead, inject the Trainer instance via set_trainer().
    """

    def __init__(self, args, run_dir, tokenizer, train_dataset, device):
        self.done = False
        self.args = args
        self.run_dir = run_dir
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.device = device
        self.trainer = None

    def set_trainer(self, trainer: Trainer):
        self.trainer = trainer

    def on_step_end(self, args_ta, state, control, **kwargs):
        if self.done:
            return control
        if state.global_step != int(self.args.merge_step):
            return control

        tr = self.trainer
        if tr is None:
            print("[merge][warn] trainer is None; did you forget callback.set_trainer(trainer)?")
            return control

        if hasattr(tr, "is_world_process_zero") and not tr.is_world_process_zero():
            return control

        self.done = True
        print(f"[merge] Trigger at global_step={state.global_step}")

        pre_name = f"checkpoint-{state.global_step:03d}-premerge"
        _safe_save_checkpoint(tr, self.tokenizer, self.run_dir, pre_name)

        merge_out_dir = os.path.join(self.run_dir, "cka_merge")
        os.makedirs(merge_out_dir, exist_ok=True)
        merge_kinds = [k.strip() for k in str(self.args.merge_kinds).split(",") if k.strip()]

        t0 = time.perf_counter()
        print("[MNA] Starting CKA computation + mna...")
        _ = compute_cka_and_merge(
            model=tr.model,
            tokenizer=self.tokenizer,
            dataset=self.train_dataset,
            device=self.device,
            out_dir=merge_out_dir,
            merge_gamma=float(self.args.merge_gamma),
            louvain_mode=str(self.args.louvain_mode),
            louvain_baseline=self.args.louvain_baseline,
            louvain_top_k=int(self.args.louvain_top_k),
            louvain_symmetrize_mode=str(self.args.louvain_symmetrize_mode),
            louvain_max_iter=int(self.args.louvain_max_iter),
            louvain_max_levels=int(self.args.louvain_max_levels),
            merge_kinds=merge_kinds,
            lora_r=int(self.args.lora_r),
            lora_alpha=int(self.args.lora_alpha),
            lora_dropout=float(self.args.lora_dropout),
            merge_step=int(self.args.merge_step),
            cka_token_budget=(self.args.cka_token_budget),
            cluster_reset_mode=str(self.args.cluster_reset_mode),
            adapter_name="base_lora",
            cka_batch_size=int(self.args.cka_batch_size),
            cka_min_tokens=int(self.args.cka_min_tokens),
            cka_chunk_tokens=int(self.args.cka_chunk_tokens),
            cka_max_tokens_per_layer=int(self.args.cka_max_tokens_per_layer),
            cka_loader_workers=int(self.args.cka_loader_workers),
            cluster_forward_mode=str(self.args.cluster_forward_mode),
            max_sum_cluster_size=int(self.args.max_sum_cluster_size),
            merge_cluster_mode=str(self.args.merge_cluster_mode),
        )
        _refresh_optimizer_for_packed_lora(tr)
        t1 = time.perf_counter()
        print(f"[merge] Finished CKA+merge in {t1 - t0:.2f}s")

        post_name = f"checkpoint-{state.global_step:03d}-postmerge"
        _safe_save_checkpoint(tr, self.tokenizer, self.run_dir, post_name)

        return control


def main():
    parser = argparse.ArgumentParser()

    # data / model
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--train_dataset", type=str, required=True, help="HF dataset name or local jsonl")
    parser.add_argument("--dataset_subset", type=str, default=None)
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--train_config", type=str, required=True)  # yaml

    # lora
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--include_shared_expert_lora",
        action="store_true",
        help=(
            "Also apply LoRA to shared_expert.(gate/up/down)_proj modules (e.g., Qwen MoE). "
            "Shared expert LoRA is trained, but MnA clustering/merge remains expert-only."
        ),
    )
    parser.add_argument(
        "--include_attention_qv_lora",
        action="store_true",
        help="Also train LoRA on attention q_proj/v_proj modules; MnA clustering remains expert-only.",
    )
    parser.add_argument(
        "--attention_qv_lora_r",
        type=int,
        default=None,
        help="Optional rank for q_proj/v_proj LoRA when --include_attention_qv_lora is set. Defaults to --lora_r.",
    )
    parser.add_argument(
        "--init_same",
        action="store_true",
        help="If set, force identical LoRA initialization across modules with same shape.",
    )

    # lora-merge (CKA-driven)
    parser.add_argument("--merge_step", type=int, default=100, help="Global step at which to compute CKA and perform merge.")
    parser.add_argument(
        "--merge_gamma",
        type=float,
        default=1.0,
        help="Louvain modularity resolution gamma.",
    )
    parser.add_argument(
        "--louvain_mode",
        type=str,
        default="option_a",
        choices=["option_a", "option_b"],
        help="Preprocessing mode for Louvain: option_a=max(0,S-b), option_b=max(0,S).",
    )
    parser.add_argument(
        "--louvain_baseline",
        type=float,
        default=None,
        help="Optional baseline b for option_a. If None, median(off-diagonal S) is used.",
    )
    parser.add_argument(
        "--louvain_top_k",
        type=int,
        default=0,
        help="Optional top-k sparsification before Louvain. <=0 disables.",
    )
    parser.add_argument(
        "--louvain_symmetrize_mode",
        type=str,
        default="max",
        choices=["max", "sum"],
        help="How to symmetrize after top-k sparsification.",
    )
    parser.add_argument("--louvain_max_iter", type=int, default=10)
    parser.add_argument("--louvain_max_levels", type=int, default=20)
    parser.add_argument(
        "--cluster_reset_mode",
        type=str,
        default="keep",
        choices=["keep", "rand_non_anchor"],
        help=(
            "What to do to LoRA params at merge_step for experts inside each CKA cluster. "
            "'keep' keeps current LoRA params (default). "
            "'rand_non_anchor' keeps the anchor expert (largest ||B||_F) and re-initializes all other "
            "experts' LoRA(A,B) randomly."
        ),
    )
    parser.add_argument("--merge_kinds", type=str, default="gate_proj,up_proj", help="Comma-separated kinds to use for CKA/importance.")
    parser.add_argument(
        "--merge_cluster_mode",
        type=str,
        default="louvain",
        choices=["louvain", "full_expert"],
        help="'louvain' clusters experts by CKA; 'full_expert' merges all experts in each layer/kind into one cluster.",
    )
    parser.add_argument(
        "--cluster_forward_mode",
        type=str,
        default="sum",
        choices=["sum", "rep"],
        help=(
            "How merged cluster LoRA is used during training after merge. "
            "'sum' = sum LoRA from all experts in cluster (higher quality, slower for large clusters). "
            "'rep' = use representative LoRA only (faster, cluster-size-insensitive)."
        ),
    )
    parser.add_argument(
        "--max_sum_cluster_size",
        type=int,
        default=0,
        help=(
            "If > 0 and cluster size exceeds this threshold, automatically fallback from "
            "cluster_forward_mode='sum' to 'rep' for that cluster."
        ),
    )

    # parser.add_argument("--cka_num_batches", type=int, default=20)
    parser.add_argument("--cka_batch_size", type=int, default=1)
    parser.add_argument("--cka_min_tokens", type=int, default=128)
    parser.add_argument("--cka_chunk_tokens", type=int, default=8192)
    parser.add_argument(
        "--cka_max_tokens_per_layer",
        type=int,
        default=0,
        help="Optional cap on captured MoE input tokens per layer for CKA. 0 disables cap.",
    )
    parser.add_argument(
        "--cka_loader_workers",
        type=int,
        default=2,
        help="DataLoader workers used only for CKA input capture.",
    )

    # train runtime
    parser.add_argument("--output_dir", type=str, default="results/topa_lora")
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default=None,
        help="Checkpoint dir name or full checkpoint path to resume from.",
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--report_to",
        choices=["none", "wandb"],
        default="none",
        help="Experiment tracker. The default keeps reproduction runs fully local.",
    )

    parser.add_argument(
        "--cka_token_budget",
        type=int,
        default=10000,
        help="Collect MoE input activations until this many valid tokens (sum of attention_mask).",
    )
    
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    import yaml

    config = yaml.safe_load(open(args.train_config))

    seed = args.seed if args.seed is not None else int(config.get("seed", 0))

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


    # Pin the SDPA backend to math-only mode when available.
    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception as e:
        print(f"[determinism][warn] SDPA backend control failed: {e}")

    if args.report_to == "wandb":
        wandb.init(
            project="ace-" + args.train_dataset,
            config={**vars(args), **config},
            name=TIME,
        )
    dataset_name = args.train_dataset.split("/")[-1]
    seed_str = f"seed{seed}"
    gamma_tag = f"g{args.merge_gamma}".replace(".", "p")

    if args.output_name:
        run_name = f"{args.output_name}_{dataset_name}_{seed_str}_{gamma_tag}_{TIME}"
    else:
        run_name = f"{dataset_name}_{seed_str}_{gamma_tag}_{TIME}"

    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    resume_checkpoint_path = None
    if args.resume_checkpoint is not None:
        requested_checkpoint = args.resume_checkpoint
        if (
            not os.path.isabs(requested_checkpoint)
            and not os.path.isdir(requested_checkpoint)
        ):
            requested_checkpoint = os.path.join(run_dir, requested_checkpoint)
        resume_checkpoint_path = os.path.normpath(requested_checkpoint)
        if not os.path.isdir(resume_checkpoint_path):
            raise ValueError(f"Requested checkpoint not found: {args.resume_checkpoint}")
        print(f"[resume] run_dir={run_dir}")
        print(f"[resume] Using checkpoint: {resume_checkpoint_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1) data load
    if args.train_dataset.endswith(".jsonl") or os.path.exists(f"datasets/train/{args.train_dataset}.jsonl"):
        file_path = args.train_dataset if args.train_dataset.endswith(".jsonl") else f"datasets/train/{args.train_dataset}.jsonl"
        raw = [json.loads(line) for line in open(file_path).readlines()]
        samples = raw
    else:
        ds = load_hf_dataset_train(args.train_dataset, args.dataset_subset, args.dataset_split)
        converter = get_dataset_converter(args.train_dataset.split("/")[-1])
        samples = [converter(ex) for ex in ds]

    _print_prompt_preview(samples=samples, tokenizer=tokenizer)

    seq_length = int(config["seq_length"])
    random_concat_ratio = float(config.get("random_concat_ratio", 0.0))
    pack_sequences = bool(config.get("pack_sequences", True))
    print(f"pack_sequences: {pack_sequences}")

    # 2) model load + apply LoRA to all expert proj modules
    if args.base_model_path == "moonshotai/Kimi-Linear-48B-A3B-Base":
        patch_transformers_flash_attn_with_kernels()
    if args.base_model_path in {"moonshotai/Moonlight-16B-A3B", "moonshotai/Kimi-Linear-48B-A3B-Base"}:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            device_map=None,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
            trust_remote_code=True,
        ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            device_map=None,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)

    model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = False
    align_model_token_ids_with_tokenizer(model, tokenizer)
    if args.base_model_path == "moonshotai/Moonlight-16B-A3B":
        patch_moonlight_moe_training(model)
    if args.base_model_path == "moonshotai/Kimi-Linear-48B-A3B-Base":
        patch_kimi_moe_training(model)

    expert_modules = list(iter_target_linear_modules(model, include_shared_expert=bool(args.include_shared_expert_lora)))
    if not expert_modules:
        raise RuntimeError("No target_modules found from iter_target_linear_modules(model).")

    qv_modules = []
    rank_pattern = {}
    if args.include_attention_qv_lora:
        qv_modules = list(iter_attention_qv_linear_modules(model))
        if not qv_modules:
            raise RuntimeError("No q/v target_modules found from iter_attention_qv_linear_modules(model).")
        qv_rank = int(args.attention_qv_lora_r if args.attention_qv_lora_r is not None else args.lora_r)
        rank_pattern = {name: qv_rank for name in qv_modules}

    top_modules = expert_modules + [name for name in qv_modules if name not in set(expert_modules)]

    print(f"[all_modules] Selected expert proj modules for MnA: {len(expert_modules)}; expert_lora_r={args.lora_r}")
    if args.include_shared_expert_lora:
        n_shared = sum(1 for n in expert_modules if SHARED_EXPERT_PREFIX in n)
        print(f"[all_modules] Included shared expert proj modules: {n_shared}")
    if qv_modules:
        print(f"[qv_modules] Included attention q/v LoRA modules: {len(qv_modules)}; qv_lora_r={rank_pattern[qv_modules[0]]}")
    print(f"[all_modules] Total LoRA target modules: {len(top_modules)}")
    print("  (showing first 20)")
    for m in top_modules[:20]:
        print("  ", m)

    # 3) train dataset
    train_ds = build_train_dataset_from_samples(
        samples=samples,
        tokenizer=tokenizer,
        seq_length=seq_length,
        random_concat_ratio=random_concat_ratio,
        pack_sequences=pack_sequences,
    )

    n = len(train_ds)
    n_train = int(n * 0.98)
    n_val = n - n_train

    g = torch.Generator()
    g.manual_seed(seed)
    train_dataset, eval_dataset = torch.utils.data.random_split(train_ds, [n_train, n_val], generator=g)
    
    print(f"num_train_dataset: {len(train_dataset)}")

    lconf = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=top_modules,
        rank_pattern=rank_pattern,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lconf, adapter_name="base_lora")

    if args.init_same:
        n_lora = initialize_lora_same(model, adapter_name="base_lora")
        print(f"[init_same] Applied shared LoRA initialization to {n_lora} modules")
    else:
        print("[init_same] Skipped shared LoRA initialization")

    model.print_trainable_parameters()

    def data_collator(batch):
        input_ids = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        return {"input_ids": input_ids, "labels": labels}

    training_args = TrainingArguments(
        output_dir=run_dir,
        num_train_epochs=config["num_train_epochs"],
        # max_steps=config["steps"],
        per_device_train_batch_size=config["per_device_batch_size"],
        per_device_eval_batch_size=config["per_device_batch_size"],
        warmup_steps=int(config.get("warmup_steps", 0)),
        warmup_ratio=float(config.get("warmup_ratio", 0.0)),
        weight_decay=config["weight_decay"],
        logging_dir=f"{run_dir}/logs",
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        metric_for_best_model="eval_loss",
        # save_strategy="epoch",
        save_strategy="steps",
        eval_strategy="steps",
        # eval_strategy="epoch",
        eval_steps=config["eval_steps"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        load_best_model_at_end=True,
        greater_is_better=False,
        bf16=True,
        seed=seed,
        dataloader_num_workers=0,
        report_to=args.report_to,
        lr_scheduler_type="constant",
        save_total_limit=15,
        learning_rate=config["learning_rate"],
        optim=config["optim"],
        adam_beta1=config["adam_beta1"],
        adam_beta2=config["adam_beta2"],
        gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if config["gradient_checkpointing"] else {},
    )

    # Callback (must be created before Trainer, then inject Trainer)
    cka_cb = CKAMergeCallback(
        args=args,
        run_dir=run_dir,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        device=device,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        **trainer_tokenizer_kwargs(tokenizer),
        callbacks=[cka_cb],
    )
    cka_cb.set_trainer(trainer)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    train_start_time = time.perf_counter()
    if resume_checkpoint_path is not None:
        train_result = trainer.train(resume_from_checkpoint=resume_checkpoint_path)
    else:
        train_result = trainer.train()
    train_end_time = time.perf_counter()

    wallclock_sec = train_end_time - train_start_time
    efficiency_metrics = build_efficiency_report(
        trainer=trainer,
        train_result=train_result,
        wallclock_sec=wallclock_sec,
        seq_length=seq_length,
        config=config,
    )

    print_efficiency_report(efficiency_metrics)
    save_efficiency_report(efficiency_metrics, run_dir)
    if wandb.run is not None:
        wandb.log(efficiency_metrics)

    # # Save initial checkpoint-000
    # checkpoint0_dir = os.path.join(run_dir, "checkpoint-000")
    # os.makedirs(checkpoint0_dir, exist_ok=True)
    # trainer.save_model(checkpoint0_dir)
    # tokenizer.save_pretrained(checkpoint0_dir)
    # trainer.state.save_to_json(os.path.join(checkpoint0_dir, "trainer_state.json"))
    # print(f"[checkpoint] Saved initial checkpoint to: {checkpoint0_dir}")

    # trainer.train()

    final_dir = os.path.join(run_dir, "final_checkpoint")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Done.")


if __name__ == "__main__":
    main()
