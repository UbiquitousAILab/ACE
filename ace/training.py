"""Shared dataset construction and training-run reporting."""

import inspect
import json
import os
from typing import List

import torch
from torch.utils.data import TensorDataset
from tqdm.auto import tqdm
from transformers import Trainer

from ace.data import (
    encode_without_added_special_tokens,
    get_examples_from_buffer_pad,
    get_formatted_input_and_target,
    get_formatted_question,
)

def trainer_tokenizer_kwargs(tokenizer):
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}

def build_train_dataset_from_samples(
    samples: List[dict],
    tokenizer,
    seq_length: int,
    random_concat_ratio: float,
    pack_sequences: bool = True,
):
    buffer = []
    for inst in samples:
        if "messages" not in inst:
            continue
        input_ids, target_ids = get_formatted_input_and_target(inst["messages"], tokenizer, -100)
        buffer.append((input_ids, target_ids))

    if pack_sequences:
        concated = get_examples_from_buffer_pad(buffer, seq_length, tokenizer, random_concat_ratio)
        ds = TensorDataset(concated["input_ids"], concated["labels"])
        return ds

    input_rows = []
    label_rows = []
    for input_ids, target_ids in buffer:
        if len(input_ids) > seq_length:
            input_ids = input_ids[-seq_length:]
            target_ids = target_ids[-seq_length:]
        pad_len = seq_length - len(input_ids)
        input_rows.append(input_ids + [tokenizer.pad_token_id] * pad_len)
        label_rows.append(target_ids + [-100] * pad_len)
    return TensorDataset(
        torch.tensor(input_rows, dtype=torch.long),
        torch.tensor(label_rows, dtype=torch.long),
    )


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def estimate_param_memory_gb(model):
    total_bytes = 0
    trainable_bytes = 0
    for p in model.parameters():
        nbytes = p.numel() * p.element_size()
        total_bytes += nbytes
        if p.requires_grad:
            trainable_bytes += nbytes
    return total_bytes / (1024 ** 3), trainable_bytes / (1024 ** 3)


def get_num_steps_from_trainer(trainer):
    if trainer.state is not None and trainer.state.global_step is not None:
        return int(trainer.state.global_step)
    return 0


def build_efficiency_report(trainer, train_result, wallclock_sec, seq_length, config):
    total_params, trainable_params = count_parameters(trainer.model)
    total_param_mem_gb, trainable_param_mem_gb = estimate_param_memory_gb(trainer.model)

    global_steps = get_num_steps_from_trainer(trainer)
    grad_accum = int(getattr(trainer.args, "gradient_accumulation_steps", 1))
    per_device_bs = int(getattr(trainer.args, "per_device_train_batch_size", 1))
    world_size = int(getattr(trainer.args, "world_size", 1) or 1)

    tokens_per_optimizer_step = seq_length * per_device_bs * grad_accum * world_size
    total_tokens_processed = global_steps * tokens_per_optimizer_step

    time_per_step_sec = wallclock_sec / global_steps if global_steps > 0 else float("nan")
    steps_per_sec = global_steps / wallclock_sec if wallclock_sec > 0 else float("nan")
    tokens_per_sec = total_tokens_processed / wallclock_sec if wallclock_sec > 0 else float("nan")

    peak_allocated_gb = 0.0
    peak_reserved_gb = 0.0
    max_memory_allocated_gb = 0.0
    max_memory_reserved_gb = 0.0

    if torch.cuda.is_available():
        device_idx = torch.cuda.current_device()
        peak_allocated_gb = torch.cuda.max_memory_allocated(device_idx) / (1024 ** 3)
        peak_reserved_gb = torch.cuda.max_memory_reserved(device_idx) / (1024 ** 3)
        max_memory_allocated_gb = peak_allocated_gb
        max_memory_reserved_gb = peak_reserved_gb

    metrics = {
        "train_runtime_sec_wallclock": float(wallclock_sec),
        "train_runtime_min_wallclock": float(wallclock_sec / 60.0),
        "train_runtime_hr_wallclock": float(wallclock_sec / 3600.0),
        "global_steps": int(global_steps),
        "time_per_step_sec": float(time_per_step_sec),
        "steps_per_sec": float(steps_per_sec),
        "tokens_per_optimizer_step": int(tokens_per_optimizer_step),
        "total_tokens_processed_est": int(total_tokens_processed),
        "tokens_per_sec_est": float(tokens_per_sec),
        "peak_gpu_mem_allocated_gb": float(peak_allocated_gb),
        "peak_gpu_mem_reserved_gb": float(peak_reserved_gb),
        "max_memory_allocated_gb": float(max_memory_allocated_gb),
        "max_memory_reserved_gb": float(max_memory_reserved_gb),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_ratio": float(trainable_params / total_params if total_params > 0 else 0.0),
        "total_param_memory_gb_est": float(total_param_mem_gb),
        "trainable_param_memory_gb_est": float(trainable_param_mem_gb),
        "seq_length": int(seq_length),
        "per_device_train_batch_size": int(per_device_bs),
        "gradient_accumulation_steps": int(grad_accum),
        "world_size": int(world_size),
    }

    if train_result is not None and hasattr(train_result, "metrics") and isinstance(train_result.metrics, dict):
        for k, v in train_result.metrics.items():
            if isinstance(v, (int, float)):
                metrics[f"hf_{k}"] = v

    return metrics


def print_efficiency_report(metrics):
    print("\n" + "=" * 80)
    print("[Efficiency Report]")
    print(f"Wall-clock time        : {metrics['train_runtime_sec_wallclock']:.2f} sec "
          f"({metrics['train_runtime_min_wallclock']:.2f} min, "
          f"{metrics['train_runtime_hr_wallclock']:.4f} hr)")
    print(f"Global steps           : {metrics['global_steps']}")
    print(f"Time / step            : {metrics['time_per_step_sec']:.6f} sec")
    print(f"Steps / sec            : {metrics['steps_per_sec']:.6f}")
    print(f"Tokens / step (est)    : {metrics['tokens_per_optimizer_step']}")
    print(f"Total tokens (est)     : {metrics['total_tokens_processed_est']}")
    print(f"Tokens / sec (est)     : {metrics['tokens_per_sec_est']:.2f}")
    print(f"Peak mem allocated     : {metrics['peak_gpu_mem_allocated_gb']:.3f} GB")
    print(f"Peak mem reserved      : {metrics['peak_gpu_mem_reserved_gb']:.3f} GB")
    print(f"Total params           : {metrics['total_params']:,}")
    print(f"Trainable params       : {metrics['trainable_params']:,}")
    print(f"Trainable ratio        : {metrics['trainable_ratio']:.6f}")
    print(f"Total param mem (est)  : {metrics['total_param_memory_gb_est']:.3f} GB")
    print(f"Trainable param mem    : {metrics['trainable_param_memory_gb_est']:.3f} GB")
    print("=" * 80 + "\n")


def save_efficiency_report(metrics, run_dir):
    path = os.path.join(run_dir, "efficiency_metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[efficiency] saved metrics to: {path}")

def _print_prompt_preview(samples: List[dict], tokenizer, max_chars: int = 600):
    if not samples:
        print("[prompt-check] No samples found. Skip preview.")
        return

    sample = next((x for x in samples if isinstance(x, dict) and "messages" in x and x["messages"]), None)
    if sample is None:
        print("[prompt-check] No sample with 'messages' found. Skip preview.")
        return

    messages = sample["messages"]
    user_text = ""
    if isinstance(messages, (list, tuple)):
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                user_text = str(m.get("content", ""))
                break
        if not user_text and len(messages) > 0:
            m0 = messages[0]
            user_text = str(m0.get("content", "")) if isinstance(m0, dict) else str(m0)
    else:
        user_text = str(messages)

    formatted_prompt = get_formatted_question(user_text, tokenizer=tokenizer)

    def _trim(text: str) -> str:
        t = text.replace("\r\n", "\n")
        return t if len(t) <= max_chars else t[:max_chars] + "\n... [truncated]"

    token_len = len(encode_without_added_special_tokens(tokenizer, formatted_prompt))
    print("[prompt-check] ===== Prompt preview before training =====")
    print(f"[prompt-check] formatted_prompt_tokens={token_len}")
    print("[prompt-check] raw_user_text:")
    print(_trim(user_text))
    print("[prompt-check] formatted_prompt:")
    print(_trim(formatted_prompt))
    print("[prompt-check] =========================================")


