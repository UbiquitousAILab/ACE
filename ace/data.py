import os
import random
import torch
import torch.distributed as dist
import torch.nn.functional as F
import re
import numpy as np
import types
import sys
from datasets import load_dataset
import json
import hashlib
from datasets import Dataset
from typing import Optional, Tuple

PROMPT_USER_DEFAULT: str = 'User: {input}\n\n'
PROMPT_ASSISTANT_DEFAULT: str = 'Assistant: '

PROMPT_USER_QWEN_15_MOE_A27B: str = '<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>\nUser: {input}<|im_end|>\n'
PROMPT_ASSISTANT_QWEN_15_MOE_A27B: str = '<|im_start|>assistant\n'

PROMPT_USER_QWEN_36_35B_A3B: str = '<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\n{input}<|im_end|>\n'
PROMPT_ASSISTANT_QWEN_36_35B_A3B: str = '<|im_start|>assistant\n<think>\n\n</think>\n\n'

PROMPT_USER_MOONLIGHT_16B_A3B: str = '<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|><|im_user|>user<|im_middle|>{input}<|im_end|>'
PROMPT_ASSISTANT_MOONLIGHT_16B_A3B: str = '<|im_assistant|>assistant<|im_middle|>'

PROMPT_USER_KIMI_LINEAR_48B_A3B: str = '<|im_user|>user<|im_middle|>{input}<|im_end|>'
PROMPT_ASSISTANT_KIMI_LINEAR_48B_A3B: str = '<|im_assistant|>assistant<|im_middle|>'

ASSISTANT_RESPONSE: str = '{input}'

def _extract_model_name(model_name: Optional[str] = None, tokenizer=None) -> str:
    if model_name:
        return str(model_name)
    if tokenizer is not None:
        name_or_path = getattr(tokenizer, "name_or_path", None)
        if name_or_path:
            return str(name_or_path)
        init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
        if init_kwargs.get("name_or_path"):
            return str(init_kwargs["name_or_path"])
    return ""

def _use_qwen_15_moe_a27b_prompt(model_name: Optional[str] = None, tokenizer=None) -> bool:
    candidate = _extract_model_name(model_name=model_name, tokenizer=tokenizer).lower()
    return "qwen1.5-moe-a2.7b" in candidate

def _use_qwen_36_35b_a3b_prompt(model_name: Optional[str] = None, tokenizer=None) -> bool:
    candidate = _extract_model_name(model_name=model_name, tokenizer=tokenizer).lower()
    return "qwen3.6-35b-a3b" in candidate

def _use_moonlight_16b_a3b_prompt(model_name: Optional[str] = None, tokenizer=None) -> bool:
    candidate = _extract_model_name(model_name=model_name, tokenizer=tokenizer).lower()
    return "moonlight-16b-a3b" in candidate

def _use_kimi_linear_48b_a3b_prompt(model_name: Optional[str] = None, tokenizer=None) -> bool:
    candidate = _extract_model_name(model_name=model_name, tokenizer=tokenizer).lower()
    return "kimi-linear-48b-a3b" in candidate

def _get_prompt_templates(model_name: Optional[str] = None, tokenizer=None) -> Tuple[str, str]:
    if _use_kimi_linear_48b_a3b_prompt(model_name=model_name, tokenizer=tokenizer):
        return PROMPT_USER_KIMI_LINEAR_48B_A3B, PROMPT_ASSISTANT_KIMI_LINEAR_48B_A3B
    if _use_moonlight_16b_a3b_prompt(model_name=model_name, tokenizer=tokenizer):
        return PROMPT_USER_MOONLIGHT_16B_A3B, PROMPT_ASSISTANT_MOONLIGHT_16B_A3B
    if _use_qwen_36_35b_a3b_prompt(model_name=model_name, tokenizer=tokenizer):
        return PROMPT_USER_QWEN_36_35B_A3B, PROMPT_ASSISTANT_QWEN_36_35B_A3B
    if _use_qwen_15_moe_a27b_prompt(model_name=model_name, tokenizer=tokenizer):
        return PROMPT_USER_QWEN_15_MOE_A27B, PROMPT_ASSISTANT_QWEN_15_MOE_A27B
    return PROMPT_USER_DEFAULT, PROMPT_ASSISTANT_DEFAULT

def get_formatted_question(line, model_name: Optional[str] = None, tokenizer=None):
    prompt_user, prompt_assistant = _get_prompt_templates(model_name=model_name, tokenizer=tokenizer)
    return prompt_user.format(input=str(line).strip()) + prompt_assistant

def get_formatted_answer(line):
    return ASSISTANT_RESPONSE.format(input=str(line).strip())

def _format_message_for_training(message, tokenizer, model_name: Optional[str] = None, train_mode: bool = True) -> str:
    role = message.get("role", "")
    content = str(message.get("content", "")).strip()
    if _use_kimi_linear_48b_a3b_prompt(model_name=model_name, tokenizer=tokenizer):
        if role == "user":
            return f"<|im_user|>{message.get('name') or 'user'}<|im_middle|>{content}<|im_end|>"
        if role == "assistant" and train_mode:
            return f"<|im_assistant|>{message.get('name') or 'assistant'}<|im_middle|>{content}<|im_end|>"
        if role == "system":
            return f"<|im_system|>{message.get('name') or 'system'}<|im_middle|>{content}<|im_end|>"
    if role == "user":
        return get_formatted_question(content, model_name=model_name, tokenizer=tokenizer)
    if role == "assistant" and train_mode:
        return get_formatted_answer(content)
    return ""

def encode_without_added_special_tokens(tokenizer, text: str):
    tokenizer_name = _extract_model_name(tokenizer=tokenizer).lower()
    tokenizer_class = tokenizer.__class__.__name__.lower()
    if "kimi" in tokenizer_name or "kimi" in tokenizer_class:
        return tokenizer.encode(str(text))
    return tokenizer.encode(str(text), add_special_tokens=False)

def align_model_token_ids_with_tokenizer(model, tokenizer):
    token_id_attrs = ("pad_token_id", "bos_token_id", "eos_token_id")
    updated = {}
    for attr in token_id_attrs:
        value = getattr(tokenizer, attr, None)
        if value is None:
            continue
        if getattr(model.config, attr, None) != value:
            setattr(model.config, attr, value)
            updated[attr] = value
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None and getattr(generation_config, attr, None) != value:
            setattr(generation_config, attr, value)
            updated[attr] = value
    if updated:
        print(f"[tokenizer] aligned model token ids with tokenizer: {updated}")
    return updated

def patch_transformers_flash_attn_with_kernels(kernel_name: str = "kernels-community/flash-attn") -> bool:
    """Let Transformers' flash_attention_2 wrapper use a hub kernel when flash-attn is absent."""
    try:
        from kernels import get_kernel
        import transformers.modeling_flash_attention_utils as flash_utils
    except Exception as exc:
        print(f"[flash-attn] kernels fallback unavailable: {exc}")
        return False

    if getattr(flash_utils, "_mna_kernels_flash_attn_patch", False):
        return True

    original_lazy_imports = flash_utils._lazy_imports

    def _lazy_imports_with_kernels(implementation):
        try:
            return original_lazy_imports(implementation)
        except ValueError:
            if implementation not in (None, "flash_attention_2", kernel_name):
                raise
            kernel = get_kernel(kernel_name)
            flash_attn_func = getattr(kernel, "flash_attn_func", None)
            flash_attn_varlen_func = getattr(kernel, "flash_attn_varlen_func", None)
            if flash_attn_func is None or flash_attn_varlen_func is None:
                raise
            return (
                flash_attn_func,
                flash_attn_varlen_func,
                flash_utils._pad_input,
                flash_utils._unpad_input,
            )

    flash_utils._lazy_imports = _lazy_imports_with_kernels
    flash_utils._flash_fn = None
    flash_utils._flash_varlen_fn = None
    flash_utils._pad_fn = None
    flash_utils._unpad_fn = None
    flash_utils._process_flash_kwargs_fn = None
    flash_utils._mna_kernels_flash_attn_patch = True
    print(f"[flash-attn] patched Transformers flash_attention_2 to use {kernel_name} when needed")
    return True

_ROUTED_EXPERT_PROJ_RE = re.compile(r"\.experts\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")
_SHARED_EXPERT_PROJ_RE = re.compile(r"\.(shared_expert|shared_experts)\.(gate_proj|up_proj|down_proj)$")

def is_target_linear_name(name: str, include_shared_expert: bool = False) -> bool:
    if _ROUTED_EXPERT_PROJ_RE.search(str(name)):
        return True
    if include_shared_expert and _SHARED_EXPERT_PROJ_RE.search(str(name)):
        return True
    return False

def patch_kimi_moe_training(model) -> int:
    def patch_fused_kda_gate_compat() -> int:
        try:
            from fla.ops.kda.gate import naive_kda_gate
        except Exception:
            naive_kda_gate = None

        patched = 0
        for module_name, module in list(sys.modules.items()):
            if "modeling_kimi" not in module_name:
                continue
            fn = getattr(module, "fused_kda_gate", None)
            if fn is None or getattr(fn, "_accepts_g_bias", False):
                continue

            def fused_kda_gate_compat(g, A_log, head_dim=None, g_bias=None, _fn=fn, **kwargs):
                if g_bias is not None and "dt_bias" not in kwargs:
                    kwargs["dt_bias"] = g_bias
                if naive_kda_gate is not None:
                    if head_dim is not None and g.shape[-1] != int(head_dim):
                        if g.shape[-1] % int(head_dim) != 0:
                            raise ValueError(
                                f"Cannot reshape Kimi KDA gate input with shape={tuple(g.shape)} "
                                f"and head_dim={head_dim}"
                            )
                        g = g.view(*g.shape[:-1], g.shape[-1] // int(head_dim), int(head_dim))
                    return naive_kda_gate(
                        g,
                        A_log,
                        dt_bias=kwargs.get("dt_bias"),
                        output_dtype=kwargs.get("output_dtype", torch.float32),
                    )
                return _fn(g, A_log, **kwargs)

            fused_kda_gate_compat._accepts_g_bias = True
            module.fused_kda_gate = fused_kda_gate_compat
            patched += 1
        if patched:
            print(f"[kimi] patched fused_kda_gate compatibility: modules={patched}")
        return patched

    patch_fused_kda_gate_compat()

    def gate_forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(hidden_states.float(), self.weight.float(), None)
        if self.moe_router_activation_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.moe_router_activation_func == "softmax":
            scores = logits.softmax(dim=1)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.moe_router_activation_func}"
            )

        scores_for_choice = scores.view(bsz * seq_len, -1) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(bsz * seq_len, self.num_expert_group, -1)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(bsz * seq_len, self.num_expert_group, self.num_experts // self.num_expert_group)
            .reshape(bsz * seq_len, -1)
        )
        tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        _, topk_idx = torch.topk(tmp_scores, k=self.top_k, dim=-1, sorted=False)
        topk_weight = scores.gather(1, topk_idx)

        if self.top_k > 1 and self.moe_renormalize:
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
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue
            expert_output = expert(hidden_states[token_indices])
            expert_weight = topk_weight[token_indices, weight_indices].unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, expert_output * expert_weight)

        y = final_hidden_states.type(hidden_states.dtype).view(*orig_shape)
        if getattr(self.config, "num_shared_experts", None) is not None:
            y = y + self.shared_experts(identity)
        return y

    patched = 0
    for module in model.modules():
        cls_name = module.__class__.__name__
        if cls_name == "KimiMoEGate":
            module.forward = types.MethodType(gate_forward, module)
        elif cls_name == "KimiSparseMoeBlock":
            module.forward = types.MethodType(moe_forward, module)
            patched += 1

    if patched:
        print(f"[kimi] patched MoE training forward: blocks={patched}")
    return patched

def get_formatted_input_and_target(messages, tokenizer, IGNORE_TOKEN_ID=-100, mask_prompt=True, train_mode=True):
    input_ids = []
    target_ids = []
    if tokenizer.bos_token_id is None:
        if getattr(tokenizer, "cls_token_id", None) is not None:
            tokenizer.bos_token = tokenizer.cls_token
        elif getattr(tokenizer, "sep_token_id", None) is not None:
            tokenizer.bos_token = tokenizer.sep_token
        else:
            tokenizer.add_special_tokens({"bos_token": "<s>"})
    for idx, message in enumerate(messages):
        if idx == 0:
            input_ids.extend([tokenizer.bos_token_id])
            target_ids.extend([tokenizer.bos_token_id])

        if message['role'] == "user":
            formatted_question = _format_message_for_training(message, tokenizer=tokenizer)
            tokenized_line = encode_without_added_special_tokens(tokenizer, formatted_question)
            input_ids.extend(tokenized_line)
            if mask_prompt:
                target_ids.extend([IGNORE_TOKEN_ID] * len(tokenized_line))
            else:
                target_ids.extend(tokenized_line)
        elif message['role'] == "assistant" and train_mode:
            formatted_answer = _format_message_for_training(message, tokenizer=tokenizer, train_mode=train_mode)
            tokenized_line = encode_without_added_special_tokens(tokenizer, formatted_answer)
            if not _use_kimi_linear_48b_a3b_prompt(tokenizer=tokenizer):
                tokenized_line = tokenized_line + [tokenizer.eos_token_id]
            input_ids.extend(tokenized_line)
            if message.get('mask', 0) == 1:
                target_ids.extend([IGNORE_TOKEN_ID] * len(tokenized_line))
            else:
                target_ids.extend(tokenized_line)
        # else:
        #     assert False, f"Unknown role: {message['role']}"

    return [input_ids, target_ids]


def get_examples_from_buffer_pad(buffer, seq_length, tokenizer, random_concat_ratio, IGNORE_TOKEN_ID=-100):
    all_input_ids_list, all_target_ids_list = [], []
    all_input_ids, all_target_ids = [], []

    for input_ids, target_ids in buffer:
        if len(input_ids) > seq_length - len(all_input_ids):
            input_ids = input_ids[-(seq_length - len(all_input_ids)):]
            target_ids = target_ids[-(seq_length - len(all_target_ids)):]
        if len(all_input_ids) > 0 and random.random() < random_concat_ratio:
            input_ids = input_ids[1:]
            target_ids = target_ids[1:]
        all_input_ids.extend(input_ids)
        all_target_ids.extend(target_ids)
        if len(all_input_ids) >= seq_length:
            assert len(all_input_ids) == seq_length, f"{len(all_input_ids)=}, {seq_length=}, {len(buffer)=}"
            all_input_ids_list.append(all_input_ids)
            all_target_ids_list.append(all_target_ids)
            all_input_ids, all_target_ids = [], []
    all_input_ids = all_input_ids + [tokenizer.pad_token_id for i in range(seq_length - len(all_input_ids))]
    all_target_ids = all_target_ids + [IGNORE_TOKEN_ID for i in range(seq_length - len(all_target_ids))]
    all_input_ids_list.append(all_input_ids)
    all_target_ids_list.append(all_target_ids)
    if len(all_input_ids) <= 0:
        return None
    return {
        "input_ids": torch.tensor(all_input_ids_list, dtype=torch.long),
        "labels": torch.tensor(all_target_ids_list, dtype=torch.long)
    }


def init_parallel_groups(ep_size=1):
    dist.init_process_group("nccl")
    world_size = int(os.getenv("WORLD_SIZE", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    ep_group = edp_group = None
    for i in range(0, world_size, ep_size):
        ranks = list(range(i, i + ep_size))
        group = dist.new_group(ranks)
        if local_rank in ranks:
            ep_group = group
    edp_group = None
    for i in range(ep_size):
        ranks = list(range(i, world_size, ep_size))
        group = dist.new_group(ranks)
        if local_rank in ranks:
            edp_group = group
    dist.all_reduce(torch.zeros(1, device="cuda"), group=ep_group)
    dist.all_reduce(torch.zeros(1, device="cuda"), group=edp_group)
    return world_size, local_rank, ep_group, edp_group
import re

BOOL_TRUE = ("true", "yes", "y")
BOOL_FALSE = ("false", "no", "n")

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())

def _pick_bool(text: str) -> Optional[str]:
    s = text.lower()
    m = re.search(r"(?:answer|label)\s*[:=]\s*(true|false|yes|no)\b", s)
    if m:
        return "True" if m.group(1) in BOOL_TRUE else "False"
    if re.search(r"\b(true|yes)\b", s):
        return "True"
    if re.search(r"\b(false|no)\b", s):
        return "False"
    return None

def _pick_letter(text: str) -> Optional[str]:
    lines = text.strip().splitlines()
    for i in range(len(lines)):
        if lines[i].strip() == "###" and i + 1 < len(lines):
            candidate = lines[i + 1].strip().strip(".!?,")
            if candidate in ["A", "B", "C", "D"]:
                return candidate
    return None

def _pick_number(text: str) -> Optional[str]:
    m = re.search(r"\\boxed\{\s*([^}]+)\s*\}", text)
    if m:
        inside = m.group(1).strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", inside)
        return nums[-1] if nums else inside
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None

def _pick_number_from_text_math(s: str):
    if s is None: return None
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", s)
    if not m: m = re.search(r"The answer is\s*([-+]?\d[\d,]*\.?\d*)", s)
    if not m: m = re.search(r"([-+]?\d[\d,]*\.?\d*)\s*$", s)
    if m:
        num_str = m.group(1).replace(",", "")
        try: return int(float(num_str))
        except Exception: return None
    return None

def _pick_casehold_label(text: str) -> Optional[str]:
    m = re.search(r"\bholding\s*([1-5])\b", text, re.IGNORECASE)
    if m:
        return f"holding{m.group(1)}"
    m = re.search(r"\b([1-5])\b", text)
    if m:
        return f"holding{m.group(1)}"
    return None

def _pick_abcd(text: str) -> Optional[str]:
    m = re.search(r"(?:answer|label)\s*[:=]\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None

def _pick_first_line(text: str) -> Optional[str]:
    for line in str(text).splitlines():
        line = line.strip().strip(".!?,;:")
        if line:
            return line
    return None

def extract_answer(dataset_name, sentence: str) -> str:
    if not sentence:
        return ""

    dataset = (dataset_name or "").lower().replace("-", "_")
    s = _norm(sentence)

    dispatch = {
        "metamathqa": [_pick_number_from_text_math],
        "gsm8k": [_pick_number_from_text_math],
        "commonsense": [_pick_letter],
        "medic": [_pick_abcd],
        "medmcqa": [_pick_abcd],
        "openlifescienceai/medmcqa": [_pick_abcd],
        "sciq": [_pick_abcd],
        "allenai/sciq": [_pick_abcd],
        "legal": [_pick_casehold_label],
        "ledgar": [_pick_first_line],
        "coastalchp/ledgar": [_pick_first_line],
    }
    
    if dataset not in dispatch:
        raise NotImplementedError(f"Dataset {dataset} not supported")

    for fn in dispatch[dataset]:
        try:
            ans = fn(s)
        except Exception:
            ans = None
            print(f"Error applying {fn} on text: {s}")
        if ans is not None and str(ans).strip() != "":
            return str(ans).strip()

    return ""

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def filter_none_dialogue(example):
    return example["dialogue"] is not None

def convert_gsm8k_to_messages(example):
    return {
        'messages': [
            {'role': 'user', 'content': example['question']},
            {'role': 'assistant', 'content': example['answer']}
        ]
    }

def convert_humaneval_to_messages(example):
    return {
        'messages': [
            {'role': 'user', 'content': f"Complete the following Python function:\n\n{example['prompt']}\n"},
            {'role': 'assistant', 'content': example['canonical_solution']}
        ]
    }


def convert_math_to_messages(example):
    return {
        'messages': [
            {'role': 'user', 'content': example['problem']},
            {'role': 'assistant', 'content': example['solution']}
        ]
    }
def convert_metamathqa_to_messages(example):
    return {
        'messages': [
            {'role': 'user', 'content': example['query']},
            {'role': 'assistant', 'content': example['response']}
        ]
    }

def convert_prefeval_to_messages(example):
    system_prompt = "You are an AI assistant."
    preference = example["preference"]
    question = example["question"]
    pref_generation = example["response_to_pref"]
    assistant_content = example["response_to_q"]
    user_content = f"""<s>[INST]{system_prompt}{preference}[/INST]{pref_generation}</s>[INST]{question}</s>"""
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ]
    }

def convert_mbpp_to_messages(example):
    test = "\n".join([str(elem) for elem in example['test_list']])
    user_content = f"Complete the following Python function:\n\n{example['text']}\n\nThe function should pass the following test cases:\n{test}\n\n"
    assistant_content = example['code']
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ]
    }
def convert_codealpaca_to_messages(example):
    if example.get('input', '').strip():
        user_content = f"{example['instruction']}\nInput: {example['input']}\n\n"
    else:
        user_content = f"{example['instruction']}\n\n"
    assistant_content = example['output']
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ]
    }

def convert_aeslc_to_messages(example):
    text = example["email_body"]
    user_content = f"Email:\n{text}\n\nSubject line:\n"
    assistant_content = example["subject_line"]
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ]
    }

def convert_xsum_to_messages(example):
    document = str(example.get("document", "")).strip()
    summary = str(example.get("summary", "")).strip()
    user_content = f"Summarize the following article in one sentence:\n\n{document}\n\nSummary:"
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": summary},
        ]
    }

def convert_legal_to_messages(example):
    citing_prompt = _first_present(example, ("citing_prompt", "0", "prompt", "question"))
    holdings = [
        _first_present(example, (f"holding_{i}", str(i + 1)))
        for i in range(5)
    ]
    option_labels = [f"holding{i + 1}" for i in range(len(holdings))]
    choices_str = "\n".join(
        f"Holding{i + 1}: {holding}" for i, holding in enumerate(holdings)
    )
    answer_format = "/".join(option_labels)
    user_content = (
        "Please choose the correct holding for the legal case excerpt:\n"
        f"{citing_prompt}\n"
        f"{choices_str}\n"
        f"Answer format: {answer_format}\n"
        "the correct answer is "
    )
    label = _first_present(example, ("label", "11", "answer"))
    try:
        answer = option_labels[int(label)]
    except Exception:
        answer = str(label).strip()
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer}
        ],
        "options": holdings,
        "option_labels": option_labels,
        "answer": answer,
    }

def convert_medic_to_messages(example):
    question = example["question"]
    options = example["options"]
    option_labels = ["A", "B", "C", "D"]
    choices_str = "\n".join(f"{label}. {options[label]}" for label in option_labels)
    user_content = (
        "Please choose the correct answer to the medical question:\n"
        f"{question}\n"
        f"{choices_str}\n"
        "Answer format: A/B/C/D\n"
        "the correct answer is "
    )
    answer = str(example.get("answer_idx") or example.get("answer") or "").strip()
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer}
        ],
        "options": [options[label] for label in option_labels],
        "option_labels": option_labels,
        "answer": answer,
    }

def _medmcqa_answer_letter(example):
    label_map = {0: "A", 1: "B", 2: "C", 3: "D", "0": "A", "1": "B", "2": "C", "3": "D"}
    answer = example.get("answer_letter") or example.get("answer_idx") or example.get("answer")
    if answer is not None and str(answer).strip():
        answer = str(answer).strip().upper()
        if answer in {"A", "B", "C", "D"}:
            return answer
        if answer in label_map:
            return label_map[answer]
    return label_map.get(example.get("cop"), str(example.get("cop", "")).strip())

def convert_medmcqa_to_messages(example):
    question = str(example["question"]).strip()
    option_labels = ["A", "B", "C", "D"]
    options = {
        "A": str(example["opa"]).strip(),
        "B": str(example["opb"]).strip(),
        "C": str(example["opc"]).strip(),
        "D": str(example["opd"]).strip(),
    }
    user_content = (
        f"Question:\n{question}\n\n"
        f"Options:\n"
        f"A. {options['A']}\n"
        f"B. {options['B']}\n"
        f"C. {options['C']}\n"
        f"D. {options['D']}"
    )
    answer = _medmcqa_answer_letter(example)
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer}
        ],
        "options": [options[label] for label in option_labels],
        "option_labels": option_labels,
        "answer": answer,
    }

def _stable_lettered_options(question, answers):
    labels = ["A", "B", "C", "D"]
    seed_text = str(question) + "||" + "||".join(str(answer) for answer in answers)
    seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest(), 16)
    pairs = list(enumerate(answers))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    options = {label: str(answer).strip() for label, (_, answer) in zip(labels, pairs)}
    answer = labels[[idx for idx, _ in pairs].index(0)]
    return options, answer

def convert_sciq_to_messages(example):
    question = str(example["question"]).strip()
    answers = [
        example["correct_answer"],
        example["distractor1"],
        example["distractor2"],
        example["distractor3"],
    ]
    option_labels = ["A", "B", "C", "D"]
    options, answer = _stable_lettered_options(question, answers)
    user_content = (
        "Question:\n{}\n\n"
        "Options:\n"
        "A. {}\n"
        "B. {}\n"
        "C. {}\n"
        "D. {}"
    ).format(question, options["A"], options["B"], options["C"], options["D"])
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer}
        ],
        "options": [options[label] for label in option_labels],
        "option_labels": option_labels,
        "answer": answer,
    }

def convert_commonsense_to_messages(example):
    activity_label = example.get("activity_label", "")
    context = example["ctx"]
    endings = example["endings"]
    label = int(example["label"])
    answer_labels = [f"ending{i + 1}" for i in range(4)]
    prompt_context = f"{activity_label}: {context}" if activity_label else context
    options_ = "\n".join([f"Ending{i + 1}: {endings[i]}" for i in range(4)])
    prompt_str = (
        f"Please choose the correct ending to complete the given sentence: {prompt_context}\n"
        f"{options_}\n"
        "Answer format: ending1/ending2/ending3/ending4\n"
        "the correct answer is "
    )

    answer_str = answer_labels[label]

    return {
        "messages": [
            {"role": "user", "content": prompt_str},
            {"role": "assistant", "content": answer_str}
        ],
        "options": endings,
        "option_labels": answer_labels,
        "answer": answer_str,
    }

def convert_winogrande_to_messages(example):
    sentence = example["sentence"]
    option1 = example["option1"]
    option2 = example["option2"]
    option_labels = ["option1", "option2"]

    prompt_str = (
        "Please choose the correct answer to fill in the blank to complete the given sentence: "
        f"{sentence}\n"
        f"Option1: {option1}\n"
        f"Option2: {option2}\n"
        f"Answer format: option1/option2\n"
        "the correct answer is "
    )
    ans = str(example["answer"]).strip()
    answer_str = option_labels[0] if ans == "1" else option_labels[1]
    return {
        "messages": [
            {"role": "user", "content": prompt_str},
            {"role": "assistant", "content": answer_str}
        ],
        "options": [option1, option2],
        "option_labels": option_labels,
        "answer": answer_str,
    }

def convert_boolq_to_messages(example):
    question = example['question']
    prompt_str = (
        "Please answer the following question with true or false, "
        f"question: {question}\n"
        "Answer format: true/false\n"
        "the correct answer is "
    )
    answer = example['answer']
    if isinstance(answer, str):
        answer_str = "true" if answer.lower() == "true" else "false"
    else:
        answer_str = "true" if answer else "false"

    return {
        "messages": [
            {"role": "user", "content": prompt_str},
            {"role": "assistant", "content": answer_str}
        ],
        "options": ["true", "false"],
        "option_labels": ["true", "false"],
        "answer": answer_str,
    }

def convert_arc_to_messages(example):
    question = example['question']
    labels, texts = example["choices"]["label"], example["choices"]["text"]
    answer_labels = [f"answer{i + 1}" for i in range(len(texts))]

    choices_str = "\n".join(f"Answer{i + 1}: {text}" for i, text in enumerate(texts))
    answer_format = "/".join(answer_labels)

    prompt_str = (
        f"Please choose the correct answer to the question: {question}\n"
        f"{choices_str}\n"
        f"Answer format: {answer_format}\n"
        "the correct answer is "
    )

    label_to_idx = {str(label): idx for idx, label in enumerate(labels)}
    assistant_content = answer_labels[label_to_idx[str(example['answerKey'])]]
    return {
        'messages': [
            {'role': 'user', 'content': prompt_str},
            {'role': 'assistant', 'content': assistant_content}
        ],
        'options': texts,
        'option_labels': answer_labels,
        'answer': assistant_content,
    }
def convert_obqa_to_messages(example):
    labels, texts = example["choices"]["label"], example["choices"]["text"]
    answer_labels = [f"answer{i + 1}" for i in range(len(texts))]
    choices_str = "\n".join(f"Answer{i + 1}: {text}" for i, text in enumerate(texts))
    answer_format = "/".join(answer_labels)
    user_content = (
        f"Please choose the correct answer to the question: {example['question_stem']}\n"
        f"{choices_str}\n"
        f"Answer format: {answer_format}\n"
        "the correct answer is "
    )
    label_to_idx = {str(label): idx for idx, label in enumerate(labels)}
    assistant_content = answer_labels[label_to_idx[str(example['answerKey'])]]
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ],
        'options': texts,
        'option_labels': answer_labels,
        'answer': assistant_content,
    }

def convert_piqa_to_messages(example):
    option_labels = ["solution1", "solution2"]
    user_content = (
        f"Please choose the correct solution to the question: {example['goal']}\n"
        f"Solution1: {example['sol1']}\n"
        f"Solution2: {example['sol2']}\n"
        "Answer format: solution1/solution2\n"
        "the correct answer is "
    )
    answer = example['label']
    if isinstance(answer, str):
        answer_str = option_labels[0] if answer.lower() == "0" else option_labels[1]
    else:
        answer_str = option_labels[0] if answer == 0 else option_labels[1]
    
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': answer_str}
        ],
        "options": [example["sol1"], example["sol2"]],
        "option_labels": option_labels,
        "answer": answer_str,
    }

def convert_siqa_to_messages(example):
    option_labels = ["answer1", "answer2", "answer3"]
    user_content = (
        f"Please choose the correct answer to the question: {example['question']}\n"
        f"Answer1: {example['answerA']}\n"
        f"Answer2: {example['answerB']}\n"
        f"Answer3: {example['answerC']}\n"
        "Answer format: answer1/answer2/answer3\n"
        "the correct answer is "
    )
    answer = example['label']
    if isinstance(answer, str):
        if answer.lower() == "1":
            answer_str = option_labels[0]
        elif answer.lower() == "2":
            answer_str = option_labels[1]
        else: answer_str = option_labels[2]
    else:
        if answer == 1:
            answer_str = option_labels[0]
        elif answer == 2:
            answer_str = option_labels[1]
        else: answer_str = option_labels[2]
    
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': answer_str}
        ],
        "options": [example["answerA"], example["answerB"], example["answerC"]],
        "option_labels": option_labels,
        "answer": answer_str,
    }

def convert_mmlu_to_messages(ex):
    q, ch = ex["question"], ex["choices"]
    labs = [chr(65+i) for i in range(len(ch))]

    prompt = f"Question: {q}\nOptions: " + " ".join(f"{l}. {c}" for l, c in zip(labs, ch)) + "\n"

    a = ex["answer"]
    if isinstance(a, int):
        ans = labs[a]
    else:
        s = str(a).strip()
        ans = s.upper() if (len(s) == 1 and s.upper() in labs) else labs[int(s)] if s.isdigit() else labs[ch.index(s)]

    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
        "options": ch,
        "option_labels": labs,
        "answer": ans,
    }
def convert_race_to_messages(ex):
    art, q, opts = ex["article"], ex["question"], ex["options"]
    labs = [chr(65+i) for i in range(len(opts))]  # A,B,C,D,...

    prompt = (
        f"Passage:\n{art}\n\n"
        f"Question: {q}\n"
        f"nOptions: " + " ".join(f"{l}. {o}" for l, o in zip(labs, opts)) + "\n"
    )

    ans = str(ex["answer"]).strip().upper()  # usually already A-D

    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
        "options": opts,
        "option_labels": labs,
        "answer": ans,
    }
def convert_sst2_to_messages(ex):
    sent, lab = ex["sentence"], ex["label"]  # label: 0/1

    prompt = (
        f"Sentence:\n{sent}\n\n"
        f"Question: Is the sentiment positive?\n"
        f"nOptions: A. negative B. positive\n"
    )

    ans = "B" if int(lab) == 1 else "A"

    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
        "options": ["negative", "positive"],
        "option_labels": ["A", "B"],
        "answer": ans,
    }
def convert_commonsense_170k_to_messages(ex):
    prompt, answer = ex['instruction'], ex['answer']
    # answer = f"the correct answer is {answer}"
    prompt = f'{prompt}\nthe correct answer is '
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer}
        ]
    }

def convert_codefeedback_to_messages(example):
    user_content = f"{example['query']}\n\n"
    assistant_content = example['answer']
    return {
        'messages': [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': assistant_content}
        ]
    }

def _normalize_casehold_columns(example):
    if "citing_prompt" in example:
        return example
    normalized = {
        "example_id": example.get("Unnamed: 0"),
        "citing_prompt": example.get("0", ""),
        "holding_0": example.get("1", ""),
        "holding_1": example.get("2", ""),
        "holding_2": example.get("3", ""),
        "holding_3": example.get("4", ""),
        "holding_4": example.get("5", ""),
        "label": str(example.get("11", "")),
    }
    return normalized

def _load_casehold_dataset(split):
    split_name = str(split or "train")
    base_split = split_name.split("[", 1)[0]
    file_split = "val" if base_split == "validation" else base_split
    data_files = {base_split: f"hf://datasets/casehold/casehold/data/all/{file_split}.csv"}
    dataset = load_dataset("csv", data_files=data_files, split=split_name)
    return dataset.map(_normalize_casehold_columns, remove_columns=dataset.column_names)

def _first_present(example, keys):
    for key in keys:
        value = example.get(key)
        if value is not None:
            return value
    return ""

def _add_ledgar_label_text(dataset):
    label_feature = getattr(dataset, "features", {}).get("label")
    if label_feature is None or not hasattr(label_feature, "int2str"):
        return dataset

    def add_label_text(example):
        label = example.get("label")
        if isinstance(label, (int, np.integer)):
            example["label_text"] = label_feature.int2str(int(label))
        elif label is not None:
            example["label_text"] = str(label)
        return example

    return dataset.map(add_label_text)

def convert_ledgar_to_messages(example):
    text = _first_present(example, ("text", "clause", "provision"))
    label = _first_present(example, ("label_text", "label", "clause_type"))
    user_content = (
        "Classify this clause:\n\n"
        f"{text}"
    )
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": str(label).strip()}
        ],
        "answer": str(label).strip(),
    }

def get_dataset_converter(dataset_name):
    converters = {
        'gsm8k': convert_gsm8k_to_messages,
        'humaneval': convert_humaneval_to_messages,
        'math': convert_math_to_messages,
        'metamathqa': convert_metamathqa_to_messages,
        'metamathqa_40k': convert_metamathqa_to_messages,
        'prefeval': convert_prefeval_to_messages,
        'mbpp': convert_mbpp_to_messages,
        'codealpaca': convert_codealpaca_to_messages,
        'aeslc': convert_aeslc_to_messages,
        'xsum': convert_xsum_to_messages,
        'legal': convert_legal_to_messages,
        'medic': convert_medic_to_messages,
        'medmcqa': convert_medmcqa_to_messages,
        'openlifescienceai/medmcqa': convert_medmcqa_to_messages,
        'sciq': convert_sciq_to_messages,
        'allenai/sciq': convert_sciq_to_messages,
        'commonsense': convert_commonsense_to_messages,
        'winogrande': convert_winogrande_to_messages,
        'boolq': convert_boolq_to_messages,
        'arc_c': convert_arc_to_messages,
        'arc_e': convert_arc_to_messages,
        'obqa': convert_obqa_to_messages,
        'piqa': convert_piqa_to_messages,
        'siqa': convert_siqa_to_messages,
        'mmlu': convert_mmlu_to_messages,
        'sst2': convert_sst2_to_messages,
        'race': convert_race_to_messages,
        'commonsense_170k': convert_commonsense_170k_to_messages,
        'codefeedback': convert_codefeedback_to_messages,
        'ledgar': convert_ledgar_to_messages,
        'coastalchp/ledgar': convert_ledgar_to_messages,
    }
    if dataset_name not in converters:
        return lambda x: x
    return converters[dataset_name]

def load_hf_dataset_train(dataset_name, subset="main", split='train'):
    
    if dataset_name == "metamathqa":
        return load_dataset("meta-math/MetaMathQA", split=split)
    elif dataset_name == "prefeval":
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, "benchmarks", "prefeval", "train.json")
        with open(file_path, "r", encoding="utf-8") as f:
            samples = json.load(f)   
        return Dataset.from_list(samples)
    elif dataset_name == "codealpaca":
        return load_dataset("sahil2801/CodeAlpaca-20k", split=split)
    elif dataset_name == "codefeedback":
        return load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split=split)
    elif dataset_name == "commonsense":
        return load_dataset("Rowan/hellaswag", split=split) 
    elif dataset_name == "legal":
        return _load_casehold_dataset(split)
    elif dataset_name == "aeslc":
        return load_dataset("Yale-LILY/aeslc", split=split)
    elif dataset_name in ("xsum", "EdinburghNLP/xsum"):
        return load_dataset("EdinburghNLP/xsum", split=split)
    elif dataset_name == "medic":
        return load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    elif dataset_name in ("medmcqa", "openlifescienceai/medmcqa"):
        return load_dataset("openlifescienceai/medmcqa", split=split)
    elif dataset_name in ("sciq", "allenai/sciq"):
        return load_dataset("allenai/sciq", split=split)
    elif dataset_name == "metamathqa_40k":
        return load_dataset("meta-math/MetaMathQA-40K", split=split)
    elif dataset_name == "winogrande":
        return load_dataset("allenai/winogrande", "winogrande_xl", split=split)
    elif dataset_name == "boolq":
        return load_dataset("google/boolq", split=split)
    elif dataset_name == "arc_c":
        return load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    elif dataset_name == "arc_e":
        return load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)    
    elif dataset_name == "obqa":
        return load_dataset("allenai/openbookqa", "main", split=split)
    elif dataset_name == "piqa":
        return load_dataset("baber/piqa", split=split)
    elif dataset_name == "siqa":
        return load_dataset("lighteval/siqa", split=split)
    elif dataset_name == "mmlu":
        return load_dataset("cais/mmlu","all", split="auxiliary_train")
    elif dataset_name == "sst2":
        return load_dataset("stanfordnlp/sst2", split=split)
    elif dataset_name == "race":
        return load_dataset("ehovy/race", "all", split=split)
    elif dataset_name == "commonsense_170k":
        return load_dataset("zwhe99/commonsense_170k", split=split)
    elif dataset_name in ("ledgar", "coastalchp/ledgar"):
        return _add_ledgar_label_text(load_dataset("coastalchp/ledgar", split=split))
    else:
        dataset = load_dataset(dataset_name, split=split)
    return dataset

def load_hf_dataset_test(dataset_name, subset="main", split='test'):
    if dataset_name == "gsm8k":
        return  load_dataset(dataset_name, subset, split=split)
    elif dataset_name == "math":
        return load_dataset("EleutherAI/hendrycks_math", "algebra", split=split)
    elif dataset_name == "prefeval":
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, "benchmarks", "prefeval", "test.json")
        with open(file_path, "r", encoding="utf-8") as f:
            samples = json.load(f)   
        return Dataset.from_list(samples)  
    elif dataset_name == "commonsense":
        return load_dataset("Rowan/hellaswag", split="validation")                 
    elif dataset_name == "mbpp":
        return load_dataset("google-research-datasets/mbpp", "full", split=split)
    elif dataset_name == "humaneval":
        return load_dataset("openai/openai_humaneval", split=split)
    elif dataset_name == "legal":
        return _load_casehold_dataset(split)
    elif dataset_name == "aeslc":
        return load_dataset("Yale-LILY/aeslc", split=split)
    elif dataset_name in ("xsum", "EdinburghNLP/xsum"):
        return load_dataset("EdinburghNLP/xsum", split=split)
    elif dataset_name == "medic":
        return load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    elif dataset_name in ("medmcqa", "openlifescienceai/medmcqa"):
        return load_dataset("openlifescienceai/medmcqa", split="validation")
    elif dataset_name in ("sciq", "allenai/sciq"):
        return load_dataset("allenai/sciq", split=split)
    
    elif dataset_name == "winogrande":
        return load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    elif dataset_name == "boolq":
        return load_dataset("google/boolq", split="validation")
    elif dataset_name == "arc_c":
        return load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    elif dataset_name == "arc_e":
        return load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)    
    elif dataset_name == "obqa":
        return load_dataset("allenai/openbookqa", "main", split=split)
    elif dataset_name == "piqa":
        return load_dataset("baber/piqa", split="validation")
    elif dataset_name == "siqa":
        return load_dataset("lighteval/siqa", split="validation")
    elif dataset_name == "mmlu":
        return load_dataset("cais/mmlu","all", split="test")
    elif dataset_name == "sst2":
        return load_dataset("stanfordnlp/sst2", split=split)
    elif dataset_name == "race":
        return load_dataset("ehovy/race", "all", split=split)
    elif dataset_name in ("ledgar", "coastalchp/ledgar"):
        return _add_ledgar_label_text(load_dataset("coastalchp/ledgar", split=split))
    else:
        return load_dataset(dataset_name, split=split)
