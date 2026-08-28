"""Linear CKA utilities used by ACE to compare expert LoRA updates."""

import os
import re
import glob
import argparse

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from ace.data import load_hf_dataset_test, get_dataset_converter

import pandas as pd
import matplotlib.pyplot as plt


NAME_RE = re.compile(r"layers\.(\d+).*experts\.(\d+)\.(gate_proj|up_proj|w1|w3)$")
KIND_ALIASES = {
    "w1": "gate_proj",
    "w3": "up_proj",
}


class TextDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx]}


def collate_fn(batch, tokenizer, seq_len):
    texts = [ex.get("text", "") for ex in batch]
    if not texts:
        texts = ["hi"]
    toks = tokenizer(
        texts,
        truncation=True,
        max_length=seq_len,
        padding="max_length",
        return_tensors="pt",
    )
    return {"input_ids": toks["input_ids"], "attention_mask": toks["attention_mask"]}


def linear_cka(Yi: torch.Tensor, Yj: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    Yi = Yi - Yi.mean(dim=0, keepdim=True)
    Yj = Yj - Yj.mean(dim=0, keepdim=True)
    a = Yi.T @ Yj
    b = Yi.T @ Yi
    c = Yj.T @ Yj
    num = (a * a).sum()
    den = torch.sqrt((b * b).sum() * (c * c).sum()).clamp_min(eps)
    return num / den


class ActivationStore:
    def __init__(self):
        self.current_attn_mask = None
        self.moe_in = {}

    def add_moe_in(self, layer, x):
        if x.dim() != 3:
            return
        B, S, H = x.shape
        flat = x.reshape(B * S, H)
        if self.current_attn_mask is not None:
            am = self.current_attn_mask.reshape(B * S).bool()
            flat = flat[am]
        if flat.numel() == 0:
            return
        flat = flat.detach().to(dtype=torch.float32)
        self.moe_in.setdefault(layer, []).append(flat)

    def get_moe_in_layer(self):
        out = {}
        for layer, chunks in self.moe_in.items():
            out[layer] = torch.cat(chunks, 0)
        return out


def discover_runs(runs_dir, run_glob):
    runs = [p for p in glob.glob(os.path.join(runs_dir, run_glob)) if os.path.isdir(p)]
    runs.sort()
    return runs


def discover_checkpoints(run_dir):
    cands = []
    cands += glob.glob(os.path.join(run_dir, "checkpoint-*"))
    final_dir = os.path.join(run_dir, "final_checkpoint")
    if os.path.isdir(final_dir):
        cands.append(final_dir)

    def keyfn(p):
        base = os.path.basename(p)
        m = re.search(r"checkpoint-(\d+)", base)
        if m:
            return (0, int(m.group(1)))
        if base == "final_checkpoint":
            return (1, 10**18)
        return (2, base)

    return sorted(list(set(cands)), key=keyfn)


def save_hist(values, title, out_path, bins=50):
    plt.figure()
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel("CKA")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_matrix_csv(experts, M, out_path):
    df = pd.DataFrame(M, index=experts, columns=experts)
    df.to_csv(out_path, index=True)


def save_pairs_csv(layer, kind, experts, M, n_tokens, ckpt_name, out_path):
    rows = []
    for i, ei in enumerate(experts):
        for j, ej in enumerate(experts):
            if j <= i:
                continue
            v = M[i, j]
            if not np.isfinite(v):
                continue
            rows.append((ckpt_name, layer, kind, ei, ej, int(n_tokens), float(v)))
    df = pd.DataFrame(
        rows,
        columns=["checkpoint", "layer", "kind", "expert_i", "expert_j", "n_tokens", "cka"],
    )
    df.to_csv(out_path, index=False)


def save_heatmap(experts, M, title, out_path):
    plt.figure(figsize=(6, 5))
    im = plt.imshow(M, vmin=0.0, vmax=1.0, cmap="viridis")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(experts)), experts, rotation=90)
    plt.yticks(range(len(experts)), experts)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def discover_expert_proj_modules(model):
    proj_modules = {}
    moe_prefix_by_layer = {}
    for name, mod in model.named_modules():
        m = NAME_RE.search(name)
        if not m:
            continue
        layer = int(m.group(1))
        expert = int(m.group(2))
        raw_kind = m.group(3)
        kind = KIND_ALIASES.get(raw_kind, raw_kind)
        proj_modules[(layer, expert, kind)] = mod
        prefix = re.sub(rf"\.experts\.{expert}\.(gate_proj|up_proj|w1|w3)$", "", name)
        moe_prefix_by_layer.setdefault(layer, prefix)
    return proj_modules, moe_prefix_by_layer


def register_moe_input_hooks(model, store, moe_prefix_by_layer):
    name_to_module = dict(model.named_modules())
    hooks = []
    for layer, prefix in moe_prefix_by_layer.items():
        moe_mod = name_to_module.get(prefix, None)
        if moe_mod is None:
            continue

        def make_prehook(l):
            def fn(mod, inp):
                if not inp:
                    return
                store.add_moe_in(l, inp[0])
            return fn

        hooks.append(moe_mod.register_forward_pre_hook(make_prehook(layer)))
    return hooks


@torch.no_grad()
def project_lora_only(proj_mod, X, chunk_tokens=2048):
    Ys = []
    lora_A = proj_mod.lora_A
    lora_B = proj_mod.lora_B
    scaling = proj_mod.scaling
    active = "base_lora"
    if active not in lora_A:
        raise KeyError(f"'base_lora' not found. available adapters: {list(lora_A.keys())}")
    A = lora_A[active]
    B = lora_B[active]
    scale = scaling[active]

    for s in range(0, X.shape[0], chunk_tokens):
        x = X[s:s + chunk_tokens].to(A.weight.dtype)
        y = B(A(x)) * scale
        Ys.append(y.float())
    return torch.cat(Ys, 0) if Ys else torch.empty((0, 0), device=X.device, dtype=torch.float32)


def pairwise_cka_from_shared_outputs(expert_to_Y, min_tokens):
    experts = sorted(expert_to_Y.keys())
    E = len(experts)
    lengths = [int(expert_to_Y[e].shape[0]) for e in experts]
    n = int(min(lengths)) if lengths else 0
    if n < min_tokens:
        return experts, None, n

    dev = expert_to_Y[experts[0]].device
    M = torch.full((E, E), float("nan"), device=dev, dtype=torch.float32)

    for i, ei in enumerate(experts):
        Yi = expert_to_Y[ei][:n].to(dtype=torch.float32)
        for j in range(i, E):
            ej = experts[j]
            Yj = expert_to_Y[ej][:n].to(dtype=torch.float32)
            v = linear_cka(Yi, Yj)
            M[i, j] = v
            M[j, i] = v
    return experts, M, n

def messages_to_text(messages):
    chunks = []
    for msg in messages:
        role = msg.get("role", "")
        content = str(msg.get("content", "")).strip()

        if role == "user":
            chunks.append(f"User: {content}\n\n")
        elif role == "assistant":
            chunks.append(f"Assistant: {content}")
    return "".join(chunks).strip()


def build_texts_from_loader(dataset_name, split, max_examples):
    ds = load_hf_dataset_test(dataset_name, split=split)

    if max_examples > 0:
        ds = ds.select(range(min(len(ds), max_examples)))

    converter = get_dataset_converter(dataset_name)

    texts = []
    for ex in ds:
        converted = converter(ex)

        if isinstance(converted, dict) and "messages" in converted:
            messages = converted["messages"]
        elif isinstance(ex, dict) and "messages" in ex:
            messages = ex["messages"]
        else:
            continue

        text = messages_to_text(messages)
        if text:
            texts.append(text)

    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, required=True)
    ap.add_argument("--runs_dir", type=str, required=True)
    ap.add_argument("--run_glob", type=str, default="*")

    ap.add_argument("--dataset", type=str, default="commonsense")
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--max_examples", type=int, default=512)

    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=2048)
    # ap.add_argument("--num_batches", type=int, default=20)
    ap.add_argument("--token_budget", type=int, default=200000, help="Stop activation capture after this many valid tokens (sum of attention_mask).")
    ap.add_argument("--min_tokens", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_dir", type=str, default="cka_outputs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk_tokens", type=int, default=2048)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    texts = build_texts_from_loader(
        dataset_name=args.dataset,
        split=args.split,
        max_examples=args.max_examples,
    )
    ds = TextDataset(texts)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tok, args.seq_len),
    )

    runs = discover_runs(args.runs_dir, args.run_glob)
    if not runs:
        raise RuntimeError(f"No runs found under {args.runs_dir} with glob={args.run_glob}")

    for run_dir in runs:
        run_name = os.path.basename(run_dir.rstrip("/"))
        ckpts = discover_checkpoints(run_dir)
        if not ckpts:
            continue

        run_out = os.path.join(args.out_dir, run_name)
        os.makedirs(run_out, exist_ok=True)

        for ckpt_dir in ckpts:
            ckpt_name = os.path.basename(ckpt_dir.rstrip("/"))

            dtype = torch.bfloat16 if (args.device.startswith("cuda") and torch.cuda.is_available()) else torch.float32
            base = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=None,
                attn_implementation="sdpa",
            )
            adapter_dir = os.path.join(ckpt_dir, "base_lora")

            if not os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
                print(f"[skip] no adapter_config.json in {adapter_dir}")
                del base
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
            model.to(args.device)
            model.eval()

            proj_modules, moe_prefix_by_layer = discover_expert_proj_modules(model)

            store = ActivationStore()
            moe_hooks = register_moe_input_hooks(model, store, moe_prefix_by_layer)
            if not moe_hooks:
                del model, base
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            # it = iter(dl)
            # with torch.no_grad():
            #     for _ in range(args.num_batches):
            #         try:
            #             batch = next(it)
            #         except StopIteration:
            #             break
            #         batch = {k: v.to(args.device) for k, v in batch.items()}
            #         store.current_attn_mask = batch.get("attention_mask", None)
            #         _ = model(**batch)

            it = iter(dl)
            token_budget = int(getattr(args, "token_budget", 200000))
            tokens_seen = 0

            with torch.no_grad():
                while tokens_seen < token_budget:
                    try:
                        batch = next(it)
                    except StopIteration:
                        break

                    batch = {k: v.to(args.device) for k, v in batch.items()}
                    attn_mask = batch.get("attention_mask", None)
                    store.current_attn_mask = attn_mask

                    # Count valid tokens, excluding padding.
                    if attn_mask is not None:
                        tokens_seen += int(attn_mask.sum().item())
                    else:
                        tokens_seen += int(batch["input_ids"].numel())

                    _ = model(**batch)

            print(f"[CKA] captured valid tokens: {tokens_seen}")

            store.current_attn_mask = None
            for h in moe_hooks:
                h.remove()

            X_by_layer = store.get_moe_in_layer()
            target = args.token_budget
            for layer in list(X_by_layer.keys()):
                if X_by_layer[layer].shape[0] > target:
                    X_by_layer[layer] = X_by_layer[layer][:target]

            for kind in ["gate_proj", "up_proj"]:
                kind_dir = os.path.join(run_out, f"{ckpt_name}_expert_cka_{kind}_sharedX_loraonly")
                os.makedirs(kind_dir, exist_ok=True)

                all_offdiag = []
                for layer, X in sorted(X_by_layer.items()):
                    expert_to_proj = {}
                    for (l, e, k), mod in proj_modules.items():
                        if l == layer and k == kind:
                            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling"):
                                expert_to_proj[e] = mod

                    if len(expert_to_proj) < 2:
                        continue

                    expert_to_Y = {}
                    for e, proj in sorted(expert_to_proj.items()):
                        Y = project_lora_only(proj, X, chunk_tokens=args.chunk_tokens)
                        expert_to_Y[e] = Y

                    experts, M, n_tokens = pairwise_cka_from_shared_outputs(expert_to_Y, min_tokens=args.min_tokens)
                    if M is None or len(experts) < 2:
                        continue

                    M_cpu = M.detach().float().cpu().numpy()

                    mat_csv = os.path.join(kind_dir, f"layer_{layer:03d}_matrix.csv")
                    save_matrix_csv(experts, M.cpu().numpy(), mat_csv)

                    heatmap_png = os.path.join(kind_dir, f"layer_{layer:03d}_heatmap.png")
                    save_heatmap(experts, M_cpu, f"{run_name} | {ckpt_name} | {kind} | layer {layer}", heatmap_png)

                    pairs_csv = os.path.join(kind_dir, f"layer_{layer:03d}_pairs.csv")
                    save_pairs_csv(layer, kind, experts, M_cpu, n_tokens, ckpt_name, pairs_csv)

                    vals = []
                    for i in range(len(experts)):
                        for j in range(i + 1, len(experts)):
                            v = M_cpu[i, j]
                            if np.isfinite(v):
                                vals.append(float(v))
                    if vals:
                        all_offdiag.extend(vals)
                        save_hist(
                            vals,
                            f"{run_name} | {ckpt_name} | {kind} | layer {layer} | expert-pairs (sharedX) loraonly",
                            os.path.join(kind_dir, f"layer_{layer:03d}_hist.png"),
                            bins=40,
                        )

                if all_offdiag:
                    save_hist(
                        all_offdiag,
                        f"{run_name} | {ckpt_name} | {kind} | all layers | expert-pairs (sharedX) loraonly",
                        os.path.join(kind_dir, f"all_layers_hist.png"),
                        bins=50,
                    )

            del model, base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
