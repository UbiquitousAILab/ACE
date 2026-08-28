"""Train standard PEFT baselines on MoE language models.

See ``scripts/train_baseline.sh`` for a reproducible example.
"""

from ace.data import (
    align_model_token_ids_with_tokenizer, get_dataset_converter,
    load_hf_dataset_train, patch_kimi_moe_training,
    patch_transformers_flash_attn_with_kernels,
)
from ace.modeling import (
    get_attn_implementation_for_model, is_kimi_model, is_llama_moe_model,
    is_moonlight_model, iter_target_linear_modules, load_tokenizer_for_model,
    patch_moonlight_moe_training,
)
from ace.training import (
    _print_prompt_preview, build_efficiency_report,
    build_train_dataset_from_samples, print_efficiency_report,
    save_efficiency_report, trainer_tokenizer_kwargs,
)


import sys, os

import argparse
import json
import random
import datetime
import inspect
from typing import List, Iterable
from tqdm.auto import tqdm
import time

import numpy as np
import math
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, AdaLoraConfig

import types
import torch.nn.functional as F
from typing import Optional

import wandb

os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJ_TARGETS = ("up_proj", "gate_proj", "down_proj")
EXPERTS_PREFIX = "experts."
SHARED_EXPERT_PREFIX = "shared_expert."
TIME = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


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
        help="Also apply LoRA to shared_expert.(gate/up/down)_proj modules (e.g., Qwen MoE).",
    )
    parser.add_argument("--use_adalora", action="store_true")
    parser.add_argument("--use_dora", action="store_true")
    parser.add_argument("--use_pissa", action="store_true")

    # AdaLoRA
    parser.add_argument("--adalora_init_r", type=int, default=None, help="Initial rank for AdaLoRA. Common: 12/16. Default: 2x lora_r.")
    parser.add_argument("--adalora_target_r", type=int, default=None, help="Target/final rank for AdaLoRA. Common: lora_r or smaller (e.g., 4/8). Default: lora_r.")
    parser.add_argument("--adalora_tinit_ratio", type=float, default=0.1, help="tinit as ratio of max_steps. Common: 0.05~0.1")
    parser.add_argument("--adalora_tfinal_ratio", type=float, default=1.0, help="tfinal as ratio of max_steps. Common: 0.8~1.0")
    parser.add_argument("--adalora_deltaT", type=int, default=10, help="Interval of rank allocation updates. Common: 10/20/50")
    parser.add_argument("--adalora_beta1", type=float, default=0.85)
    parser.add_argument("--adalora_beta2", type=float, default=0.85)
    parser.add_argument("--adalora_orth_reg_weight", type=float, default=0.5)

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

    wandb_name = (
        f"{TIME}_dora" if args.use_dora else
        f"{TIME}_adalora" if args.use_adalora else
        f"{TIME}_pissa" if args.use_pissa else
        f"{TIME}_lora"
    )

    if args.report_to == "wandb":
        wandb.init(
            project="ace-baseline-" + args.train_dataset,
            config={**vars(args), **config},
            name=wandb_name,
        )
    dataset_name = args.train_dataset.split("/")[-1]
    seed_str = f"seed{seed}"

    if args.output_name:
        run_name = f"{args.output_name}_{dataset_name}_{seed_str}_{TIME}"
    else:
        run_name = f"{dataset_name}_{seed_str}_{TIME}"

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

    tokenizer = load_tokenizer_for_model(args.base_model_path)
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
    if is_kimi_model(args.base_model_path):
        patch_transformers_flash_attn_with_kernels()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        device_map=None,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation=get_attn_implementation_for_model(args.base_model_path),
        trust_remote_code=True,
    ).to(device)

    model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = False
    align_model_token_ids_with_tokenizer(model, tokenizer)
    if is_moonlight_model(args.base_model_path):
        patch_moonlight_moe_training(model)
    if is_kimi_model(args.base_model_path):
        patch_kimi_moe_training(model)

    llama_moe_fallback = is_llama_moe_model(args.base_model_path)
    top_modules = list(
        iter_target_linear_modules(
            model,
            include_shared_expert=bool(args.include_shared_expert_lora),
            llama_moe_fallback=llama_moe_fallback,
        )
    )
    if not top_modules:
        raise RuntimeError("No target_modules found from iter_target_linear_modules(model).")

    if llama_moe_fallback:
        print(
            "[llama-moe] Expert FFN weights are ParameterLists; "
            "using attention projections and router gate Linear modules as LoRA targets."
        )
    print(f"[all_modules] Selected ALL expert proj modules: {len(top_modules)}")
    if args.include_shared_expert_lora:
        n_shared = sum(1 for n in top_modules if SHARED_EXPERT_PREFIX in n)
        print(f"[all_modules] Included shared expert proj modules: {n_shared}")
    print("  (showing first 20)")
    for m in top_modules[:20]:
        print("  ", m)

    selected_baselines = [
        name for name, enabled in (
            ("--use_adalora", args.use_adalora),
            ("--use_dora", args.use_dora),
            ("--use_pissa", args.use_pissa),
        )
        if enabled
    ]
    if len(selected_baselines) > 1:
        raise ValueError(f"Choose only one baseline: {', '.join(selected_baselines)}")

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

    steps_per_epoch = math.ceil(
        len(train_dataset) / (
            config["per_device_batch_size"]
            * config["gradient_accumulation_steps"]
        )
    )

    total_steps = int(steps_per_epoch * config["num_train_epochs"])

    tinit  = int(args.adalora_tinit_ratio  * total_steps)
    tfinal = int(args.adalora_tfinal_ratio * total_steps)
    if args.use_adalora:
        lconf = AdaLoraConfig(
            r=args.lora_r,  # Base rank used internally by PEFT.
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=top_modules,
            bias="none",
            task_type="CAUSAL_LM",

            # AdaLoRA-specific
            init_r=args.adalora_init_r,
            target_r=args.adalora_target_r,
            tinit=tinit,
            tfinal=tfinal,
            deltaT=args.adalora_deltaT,
            beta1=args.adalora_beta1,
            beta2=args.adalora_beta2,
            orth_reg_weight=args.adalora_orth_reg_weight,
            total_step=total_steps,
        )
    elif args.use_dora:
        lconf = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=top_modules,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=True
        )
    elif args.use_pissa:
        lconf = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=top_modules,
            bias="none",
            task_type="CAUSAL_LM",
            init_lora_weights="pissa",
        )
    else:
        lconf = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=top_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

    model = get_peft_model(model, lconf, adapter_name="base_lora")
    model.print_trainable_parameters()

    def data_collator(batch):
        input_ids = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        attention_mask = (input_ids != tokenizer.pad_token_id).long()
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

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

    trainer_cls = Trainer

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        **trainer_tokenizer_kwargs(tokenizer),
    )

    checkpoint0_dir = os.path.join(run_dir, "checkpoint-000")
    if resume_checkpoint_path is None:
        os.makedirs(checkpoint0_dir, exist_ok=True)
        trainer.save_model(checkpoint0_dir)
        tokenizer.save_pretrained(checkpoint0_dir)
        trainer.state.save_to_json(os.path.join(checkpoint0_dir, "trainer_state.json"))
        print(f"[checkpoint] Saved initial checkpoint to: {checkpoint0_dir}")

    # trainer.train()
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

    final_dir = os.path.join(run_dir, "final_checkpoint")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Done.")


if __name__ == "__main__":
    main()
