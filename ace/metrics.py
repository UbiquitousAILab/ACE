"""Task metrics and isolated code-execution helpers used by ACE evaluation."""

import contextlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
from contextlib import contextmanager
from typing import Any, Callable, Dict

import torch

from rouge_score import rouge_scorer
import evaluate

def normalize_expression(expr: str) -> str:
    return re.sub(r"\s+", "", expr)  # Remove all whitespace.

def _get_gold_value(example: Dict[str, Any]) -> Any:
    """Return the first present gold field without dropping valid falsy labels."""
    for key in ("answer", "label", "target"):
        if key not in example:
            continue
        value = example[key]
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return value
    return ""


def extract_answer(dataset_name: str, text: Any) -> str:
    if dataset_name == "boolq" and isinstance(text, bool):
        return "true" if text else "false"
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if dataset_name in ("metamathqa", "gsm8k", "math"):
        # return extract_math_answer(text)
        m = re.search(r"\\boxed\s*\{([^{}]+)\}", text)
        if m:
            return normalize_expression(m.group(1))
        m = re.search(r"(?:####|the answer is:?)\s*([-+]?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
        if m:
            return normalize_expression(m.group(1).replace(",", ""))
        m = re.search(r"([-+]?\d[\d,]*\.?\d*)\s*$", text)
        if m:
            return normalize_expression(m.group(1).replace(",", ""))
        m = re.search(r"\\frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}", text)
        if m:
            return normalize_expression(f"{int(m.group(1))}/{int(m.group(2))}")
        return normalize_expression(text.strip())
    else:
        m = re.search(r"###\s*([A-Z])", text, re.IGNORECASE)
        if m:
            return m.group(1).upper().strip()
        if dataset_name in ("medic", "medmcqa", "openlifescienceai/medmcqa", "sciq", "allenai/sciq"):
            m = re.search(r"(?:answer|label)\s*[:=]\s*([A-D])\b", text, re.IGNORECASE)
            if m:
                return m.group(1).upper().strip()
            m = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
            if m:
                return m.group(1).upper().strip()
        return text.strip()

def normalize_answer(text: str) -> str:
    return text.lower().strip().strip(".")


def check_mcqa_answer(prediction: str, gold: str) -> bool:
    def extract_choice(text: str) -> str:
        m = re.search(r"###\s*([A-Z])", text, re.IGNORECASE)
        if m:
            return m.group(1).upper().strip()
        m = re.search(r"(?:answer|label)\s*[:=]\s*([A-D])\b", text, re.IGNORECASE)
        if m:
            return m.group(1).upper().strip()
        m = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
        if m:
            return m.group(1).upper().strip()
        return text.strip()
    # p = normalize_answer(prediction)
    # g = normalize_answer(gold)
    p = extract_choice(prediction)
    g = extract_choice(gold)
    if not g:
        return False
    if p.startswith(f"{g}.") or p.startswith(f"{g} ") or p.startswith(f"({g})"):
        return True
    return p == g
def get_metric_function(dataset_name: str) -> Callable[[str, str, Dict], bool]:
    if dataset_name in ("gsm8k", "metamathqa"):
        def math_metric(pred, gold, ex):
            pn = extract_answer(dataset_name, pred); gn = extract_answer(dataset_name, gold)
            return pn is not None and gn is not None and abs(pn - gn) < 1e-6
        return math_metric
    elif dataset_name == "aeslc":
        # ROUGE (rouge_score)
        _rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL", "rougeLsum"],
            use_stemmer=True
        )
        # BLEU / METEOR / BERTScore (huggingface evaluate)
        _bleu = evaluate.load("sacrebleu")
        _meteor = evaluate.load("meteor")
        _bertscore = evaluate.load("bertscore")

        def metric_fn(pred, gold, ex):
            scores = {}

            r = _rouge.score(gold, pred)
            scores["rouge1"]    = r["rouge1"].fmeasure
            scores["rouge2"]    = r["rouge2"].fmeasure
            scores["rougeL"]    = r["rougeL"].fmeasure
            scores["rougeLsum"] = r["rougeLsum"].fmeasure

            bleu_raw = _bleu.compute(predictions=[pred], references=[[gold]])["score"]
            scores["bleu"] = bleu_raw / 100.0
            scores["meteor"] = _meteor.compute(predictions=[pred], references=[gold])["meteor"]
            b = _bertscore.compute(predictions=[pred], references=[gold], lang="en")
            scores["bert_precision"] = float(sum(b["precision"]) / len(b["precision"]))
            scores["bert_recall"]    = float(sum(b["recall"]) / len(b["recall"]))
            scores["bert_f1"]        = float(sum(b["f1"]) / len(b["f1"]))

            return scores

        return metric_fn
    elif dataset_name in ("xsum", "EdinburghNLP/xsum"):
        _rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL", "rougeLsum"],
            use_stemmer=True
        )

        def metric_fn(pred, gold, ex):
            r = _rouge.score(gold, pred)
            return {
                "rouge1": r["rouge1"].fmeasure,
                "rouge2": r["rouge2"].fmeasure,
                "rougeL": r["rougeL"].fmeasure,
                "rougeLsum": r["rougeLsum"].fmeasure,
            }

        return metric_fn
    return lambda pred, gold, ex: check_mcqa_answer(pred, gold)


class TimeoutException(Exception): pass

@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)

def extract_fenced_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()

def check_mbpp_code(code: str, test_list: list[str], timeout_seconds: int = 5) -> bool:
    code_blocks = re.findall(r'def\s.*?:\n(?:\s+.*\n?)+', code, re.DOTALL)
    if not code_blocks:
        return False
    main_code = max(code_blocks, key=len)

    full_code = main_code + "\n" + "\n".join(test_list)
    return _run_code_in_subprocess(full_code, timeout_seconds)


def _run_code_in_subprocess(full_code: str, timeout_seconds: int) -> bool:
    runner = (
        "import contextlib, io, json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "try:\n"
        "    with io.StringIO() as buf, contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "        exec(payload['code'], {})\n"
        "except BaseException:\n"
        "    sys.exit(1)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        proc.communicate(json.dumps({"code": full_code}), timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.communicate()
        return False
    return proc.returncode == 0
    
def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / (num_samples - i) for i in range(num_correct))

def check_humaneval_code(
    prompt: str,
    generated_code: str,
    test: str,
    entry_point: str,
    timeout_seconds: int = 5
) -> bool:
    full_code = generated_code + '\n' + test + f'\ncheck({entry_point})'
    return _run_code_in_subprocess(full_code, timeout_seconds)

