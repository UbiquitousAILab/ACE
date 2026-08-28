from ace.evaluation_runtime import (
    _call_with_inference_timing, _generation_kwargs, _is_moonlight_model,
    _model_load_kwargs, _resolve_cuda_device,
    apply_cluster_sum_from_merge_actions,
)
from ace.metrics import (
    _get_gold_value, check_humaneval_code, check_mbpp_code,
    estimate_pass_at_k, extract_answer, extract_fenced_code,
    get_metric_function,
)

import os
import re
import glob
import json
import argparse
import random
import csv
import ast
import types
from typing import Any, Dict, Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from rouge_score import rouge_scorer
import evaluate
from ace.data import get_dataset_converter, load_hf_dataset_test, set_seed, get_formatted_question, get_formatted_answer, align_model_token_ids_with_tokenizer, patch_transformers_flash_attn_with_kernels

import signal
from contextlib import contextmanager
import contextlib
import io
import math
import time
import subprocess
import sys

import re


def run_evaluation(args: argparse.Namespace):
    set_seed(args.seed)
    device = _resolve_cuda_device(args.gpu_id)

    dataset = load_hf_dataset_test(args.dataset)
    converter = get_dataset_converter(args.dataset)
    ds = dataset.map(converter, load_from_cache_file=False, desc="rebuild cache without 'List'")
    original_num_samples = len(ds)
    if 0 < args.sample_num < len(ds):
        idxs = random.sample(range(len(ds)), args.sample_num)
        ds = ds.select(idxs)

    shard_start_idx = max(0, int(args.start_idx))
    shard_end_idx = len(ds) if int(args.end_idx) < 0 else min(int(args.end_idx), len(ds))
    if shard_start_idx > 0 or shard_end_idx < len(ds):
        if shard_start_idx >= shard_end_idx:
            raise ValueError(f"Invalid shard range: start_idx={shard_start_idx}, end_idx={shard_end_idx}, len={len(ds)}")
        ds = ds.select(range(shard_start_idx, shard_end_idx))

    print(f"Start eval | base: {args.model_name} | ckpt: {args.checkpoint_path} | dataset: {args.dataset}")
    if shard_start_idx > 0 or shard_end_idx < original_num_samples:
        print(f"Shard range: [{shard_start_idx}, {shard_end_idx}) / {original_num_samples}")
    # if not os.path.exists(args.checkpoint_path):
    #     raise ValueError("checkpoint_path is required and must exist.")
    missing_keys_list = []
    unexpected_keys_list = []
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    if args.checkpoint_path is not None:

        peft = os.path.join(args.checkpoint_path, "base_lora")
        fft = os.path.join(args.checkpoint_path, "model.safetensors.index.json")
        safe = os.path.join(args.checkpoint_path, "model.safetensors")

        if os.path.exists(peft) and os.path.isdir(peft):
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                **_model_load_kwargs(
                    args.model_name,
                    torch_dtype=torch.bfloat16,
                    local_files_only=False,
                    trust_remote_code=True,
                ),
            ).to(device)
            from peft import PeftModel
            base_adapter_name = "base_lora"
            all_subdirs = [d for d in os.listdir(args.checkpoint_path) if os.path.isdir(os.path.join(args.checkpoint_path, d))]
            growth_adapters = sorted([d for d in all_subdirs if d != base_adapter_name])
            
            active_adapters = [base_adapter_name] + growth_adapters

            base_adapter_path = os.path.join(args.checkpoint_path, base_adapter_name)
            print(f"Loading base PeftModel from: {base_adapter_path}")
            model = PeftModel.from_pretrained(model, base_adapter_path, adapter_name=base_adapter_name).to(device)
            
            if growth_adapters:
                print("Loading additional growth adapters...")
                for adapter_name in growth_adapters:
                    adapter_path = os.path.join(args.checkpoint_path, adapter_name)
                    model.load_adapter(adapter_path, adapter_name=adapter_name)
                    print(f"  - Loaded: {adapter_name}")
            if active_adapters:
                model.base_model.set_adapter(active_adapters)
            else:
                model.base_model.set_adapter("default")  
            apply_cluster_sum_from_merge_actions(
                model=model,
                checkpoint_path=args.checkpoint_path,
                adapter_name=base_adapter_name,
                merge_actions_csv=args.merge_actions_csv,
            )

        elif os.path.exists(safe):
            from safetensors.torch import load_file
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                **_model_load_kwargs(
                    args.model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                ),
            )
            sd = load_file(safe)
            sd_prefixed = {k[len("module."):]: v if k.startswith("module.") else v for k, v in sd.items()}
            sd_corrected = {}
            corrected_count = 0
            for key, value in sd_prefixed.items():
                if key.startswith("ayers."):
                    corrected_key = "model.layers." + key[len("ayers."):]
                    sd_corrected[corrected_key] = value
                    corrected_count += 1
                else:
                    sd_corrected[key] = value

            if corrected_count > 0:
                print(f"[ESFT] Corrected {corrected_count} keys from 'ayers.' to 'model.layers.'.")
            else:
                print("[ESFT] Warning: No keys with 'ayers.' prefix found to correct.")
            missing, unexpected = model.load_state_dict(sd_corrected, strict=False)
            missing_keys_list = missing
            unexpected_keys_list = unexpected

            print(f"[ESFT] Loaded expert weights from {safe}")
            print(f"  missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")

            loaded_experts = set()
            for k in sd_corrected.keys():
                if "experts" in k and "mlp" in k:
                    parts = k.split(".")
                    try:
                        layer_idx = int(parts[2])
                        expert_idx = int(parts[5])
                        loaded_experts.add((layer_idx, expert_idx))
                    except Exception:
                        print(f"[ESFT] Warning: Unable to parse expert key: {k}")

            if loaded_experts:
                print("[ESFT] Loaded Keys:")
                for key in list(sd_corrected.keys()):
                    print(f"  - {key}")
            else:
                print("[ESFT] Warning: No expert weights found in safetensors!")
        elif os.path.exists(fft):
            model = AutoModelForCausalLM.from_pretrained(
                args.checkpoint_path,
                **_model_load_kwargs(
                    args.model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                ),
            )    
        else:
            raise ValueError(f"Invalid checkpoint path: {args.checkpoint_path}")
    else:
        args.checkpoint_path = f"results/checkpoints_{args.dataset}/default_model"
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            **_model_load_kwargs(args.model_name),
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
              
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    align_model_token_ids_with_tokenizer(model, tokenizer)

    if _is_moonlight_model(args.model_name):
        model.config.use_cache = False
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = False

    model.eval()

    print("Total samples:", len(ds))
    metric_fn = get_metric_function(args.dataset)

    correct = 0
    samples = []
    total_samples_generated = 0
    total_samples_passed = 0
    total_inference_time_sec = 0.0
    total_inference_batches = 0
    total_inference_examples = 0
    
    k = 10
    batch_size = args.batch_size

    if args.dataset in ["mbpp", "humaneval"]:
        desc = f"Evaluating {args.dataset} (pass@{k} with batch_size={args.batch_size})"
        for i in tqdm(range(0, len(ds), batch_size), desc=desc):
            batch = ds[i : i + batch_size]
            
            if args.dataset == "mbpp":
                prompts = [
                    get_formatted_question(messages[0]["content"], model_name=args.model_name)
                    for messages in batch["messages"]
                ]
                tests = batch['test_list']
            elif args.dataset == "humaneval":
                prompts = [
                    get_formatted_question(messages[0]["content"], model_name=args.model_name)
                    for messages in batch["messages"]
                ]
                tests = batch['test']

            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(device)

            with torch.no_grad():
                out, batch_inference_time_sec = _call_with_inference_timing(
                    model.generate,
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id,
                    num_return_sequences=k,
                    **_generation_kwargs(args),
                )
            total_inference_time_sec += batch_inference_time_sec
            total_inference_batches += 1
            total_inference_examples += len(prompts)
            
            input_len = inputs["input_ids"].shape[1]
            gen_tokens = out[:, input_len:]
            
            num_prompts_in_batch = len(prompts)
            
            reshaped_tokens = gen_tokens.view(num_prompts_in_batch, k, -1)

            for problem_idx, problem_outputs in enumerate(reshaped_tokens):
                test_data = tests[problem_idx]
                
                generated_texts = tokenizer.batch_decode(problem_outputs, skip_special_tokens=True)
                generated_codes = [extract_fenced_code(x) for x in generated_texts]

                num_passing_samples = 0
                is_correct = False
                passed_flags = []

                for code in generated_codes:
                    passed = False
                    if args.dataset == "mbpp":
                        passed = check_mbpp_code(code, test_data)
                    elif args.dataset == "humaneval":
                        passed = check_humaneval_code(batch['prompt'][problem_idx], code, batch['test'][problem_idx], batch['entry_point'][problem_idx]) 
                    
                    passed_flags.append(passed)
                    if passed:
                        num_passing_samples += 1
                
                is_correct = num_passing_samples > 0
                if is_correct:
                    correct += 1
                
                total_samples_passed += num_passing_samples
                total_samples_generated += k

                log_entry = {
                    "prompt": prompts[problem_idx],
                    "is_correct": is_correct,
                    "num_passing_samples": num_passing_samples,
                    "all_generated_codes": generated_codes,
                }
                
                if args.dataset == "mbpp":
                    log_entry["gold_code_example"] = batch['messages'][problem_idx][1]['content']
                    log_entry["test_list"] = test_data
                    log_entry["successful_code_example"] = next((c for c, passed in zip(generated_codes, passed_flags) if passed), "")
                elif args.dataset == "humaneval":
                    log_entry["gold_code_example"] = batch['canonical_solution'][problem_idx]
                    log_entry["test"] = batch['test'][problem_idx]
                    log_entry["successful_code_example"] = next((c for c, passed in zip(generated_codes, passed_flags) if passed), "")
                
                samples.append(log_entry)
    else:
        for start in tqdm(range(0, len(ds), args.batch_size), desc=f"Evaluating {args.dataset}"):
            batch = ds[start : start + args.batch_size]
            prompts: List[str] = []
            for msgs in batch["messages"]:
                if isinstance(msgs, (list, tuple)) and len(msgs) > 0:
                    m0 = msgs[0]
                    input_text = m0.get("content", "") if isinstance(m0, dict) else str(m0)
                else:
                    input_text = str(msgs)
                # prompt = f"User: {input_text}\n\nAssistant:"
                prompt = get_formatted_question(input_text, model_name=args.model_name)
                prompts.append(prompt)
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(device)

            with torch.no_grad():
                out, batch_inference_time_sec = _call_with_inference_timing(
                    model.generate,
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=False,
                    **_generation_kwargs(args),
                )
            total_inference_time_sec += batch_inference_time_sec
            total_inference_batches += 1
            total_inference_examples += len(prompts)

            input_len = inputs["input_ids"].shape[1]
            gen = out[:, input_len:]
            preds = tokenizer.batch_decode(gen, skip_special_tokens=True)

            for i, pred in enumerate(preds):
                ex = {k: batch[k][i] for k in batch.keys()}

                m = ex.get("messages", [])
                if isinstance(m, (list, tuple)) and len(m) > 1:
                    gentry = m[1]
                    gold_text = gentry.get("content", "") if isinstance(gentry, dict) else str(gentry)
                else:
                    gold_text = _get_gold_value(ex)
                def safe_extract(ds_name, text, fallback=""):
                    try:
                        return extract_answer(ds_name, text)
                    except NotImplementedError:
                        print(f"Warning: extract_answer not implemented for dataset '{ds_name}'. Using raw text.")
                        return text or fallback

                pred_norm = safe_extract(args.dataset, pred or "", fallback="")
                gold_norm = safe_extract(args.dataset, gold_text or "", fallback="")

                if args.dataset == "prefeval":
                    samples.append({
                        "prompt": prompts[i],
                        "pref_generation": "response_to_pref",
                        "output": pred,
                    })
                elif args.dataset in ("aeslc", "xsum", "EdinburghNLP/xsum"):
                    scores = metric_fn(pred, gold_text, ex)
                    samples.append({
                        "prompt": prompts[i],
                        "output": pred,
                        "gold": gold_text,
                        **scores
                    })
                    correct+=scores["rougeL"]#.fmeasure
                else:
                    if pred_norm and gold_norm:
                        ok = (pred_norm == gold_norm)
                    else:
                        ok = bool(metric_fn(pred, gold_text, ex))
                    if ok:
                        correct += 1
                    samples.append({
                        "prompt": prompts[i],
                        "output": pred,
                        "prediction": pred_norm if pred_norm else (pred or "").strip(),
                        "gold": gold_norm if gold_norm else (gold_text or ""),
                        "is_correct": bool(ok),
                    })

    if args.dataset in ["mbpp", "humaneval"]:
        problem_accuracy = (correct / len(ds) * 100) if len(ds) > 0 else 0.0
        sample_accuracy = (total_samples_passed / total_samples_generated * 100) if total_samples_generated > 0 else 0.0
    
    else:
        accuracy = (correct / len(ds) * 100) if len(ds) > 0 else 0.0

    avg_inference_time_per_batch_sec = (
        total_inference_time_sec / total_inference_batches if total_inference_batches > 0 else 0.0
    )
    avg_inference_time_per_example_sec = (
        total_inference_time_sec / total_inference_examples if total_inference_examples > 0 else 0.0
    )
    inference_stats = {
        "total_sec": round(total_inference_time_sec, 6),
        "avg_per_batch_sec": round(avg_inference_time_per_batch_sec, 6),
        "avg_per_example_sec": round(avg_inference_time_per_example_sec, 6),
        "num_inference_batches": total_inference_batches,
        "num_inference_examples": total_inference_examples,
    }
    if total_samples_generated > 0:
        inference_stats["avg_per_generated_sample_sec"] = round(
            total_inference_time_sec / total_samples_generated,
            6,
        )

    if args.dataset in ["mbpp", "humaneval"]:
        result = {
            "base_model": args.model_name,
            "checkpoint_path": args.checkpoint_path,
            "dataset": args.dataset,
            "num_problems": len(ds),
            "problem_accuracy(pass_at_10)": f"{problem_accuracy:.2f}%",
            "sample_accuracy": f"{sample_accuracy:.2f}%",
            "correct_problems": correct,
            "total_problems": len(ds),
            "total_samples_generated": total_samples_generated,
            "total_samples_passed": total_samples_passed,
            "inference_time": inference_stats,
            "samples": samples
        }
        print(f"Problem Accuracy: {problem_accuracy:.2f}%")
        print(f"Sample Accuracy: {sample_accuracy:.2f}%")
    else:
        if args.dataset in ("aeslc", "xsum", "EdinburghNLP/xsum"):
            rouge_keys = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
            rouge = {
                key: (sum(float(sample.get(key, 0.0)) for sample in samples) / len(samples) if samples else 0.0)
                for key in rouge_keys
            }
            rouge_percent = {key: value * 100.0 for key, value in rouge.items()}
            result = {
                "base_model": args.model_name,
                "checkpoint_path": args.checkpoint_path,
                "dataset": args.dataset,
                "metric": "rouge",
                "score_name": "rougeL",
                "accuracy": f"{rouge_percent['rougeL']:.2f}%",
                "rouge": rouge,
                "rouge_percent": rouge_percent,
                "rougeL_sum": correct,
                "total": len(ds),
                "missing_keys_count": len(missing_keys_list),
                "unexpected_keys_count": len(unexpected_keys_list),
                "unexpected_keys": unexpected_keys_list,
                "inference_time": inference_stats,
                "samples": samples
            }
            print(
                "ROUGE: "
                + ", ".join(f"{key}={rouge_percent[key]:.2f}" for key in rouge_keys)
            )
        else:
            result = {
                "base_model": args.model_name,
                "checkpoint_path": args.checkpoint_path,
                "dataset": args.dataset,
                "accuracy": f"{accuracy:.2f}%",
                "correct": correct,
                "total": len(ds),
                "missing_keys_count": len(missing_keys_list),
                "unexpected_keys_count": len(unexpected_keys_list),
                "unexpected_keys": unexpected_keys_list,
                "inference_time": inference_stats,
                "samples": samples
            }
            print(f"Accuracy: {accuracy}%")
    print(f"Total inference time: {total_inference_time_sec:.4f}s")
    print(f"Average inference time per batch: {avg_inference_time_per_batch_sec:.4f}s")
    print(f"Average inference time per example: {avg_inference_time_per_example_sec:.4f}s")
    if total_samples_generated > 0:
        print(f"Average inference time per generated sample: {total_inference_time_sec / total_samples_generated:.4f}s")
        

    result["sample_num"] = args.sample_num
    result["shard_start_idx"] = shard_start_idx
    result["shard_end_idx"] = shard_end_idx
    result["source_num_problems"] = original_num_samples

    out_dir = args.checkpoint_path if args.checkpoint_path and os.path.isdir(args.checkpoint_path) else os.getcwd()
    os.makedirs(args.checkpoint_path, exist_ok=True)
    sample_suffix = f"_sample{args.sample_num}" if args.sample_num > 0 else ""
    output_suffix = args.output_suffix or ""
    out_file = os.path.join(args.checkpoint_path, f"results_{args.dataset}{sample_suffix}{output_suffix}_time7.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Done. Results saved to", out_file)
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, help="base model (e.g. allenai/OLMoE-1B-7B-0125)")
    parser.add_argument("--dataset", type=str, required=True, help="dataset name")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="checkpoint dir or weights file (optional)")
    parser.add_argument("--sample_num", type=int, default=-1)
    parser.add_argument("--start_idx", type=int, default=0, help="inclusive dataset shard start index after optional sampling")
    parser.add_argument("--end_idx", type=int, default=-1, help="exclusive dataset shard end index after optional sampling; -1 means end")
    parser.add_argument("--output_suffix", type=str, default="", help="suffix inserted before _time7.json for shard outputs")
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument(
        "--merge_actions_csv",
        type=str,
        default=None,
        help=(
            "Explicit path to merge_actions csv. "
            "If omitted, auto-selects merge_actions_step*.csv from checkpoint_path/../cka_merge."
        ),
    )
    args = parser.parse_args()

    run_evaluation(args)
