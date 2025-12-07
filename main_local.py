
import os
import re
import json
import csv
import time
import string
import warnings
from typing import List, Dict, Any
import torch
import yaml
import pandas as pd
from tqdm import tqdm
# Transformers & helpers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
    logging as hf_logging
)
# Metrics
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score
# Suppress noisy library warnings but keep errors visible
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# ----------------------------
# Config paths (adjust if needed)
# ----------------------------
DATA_DIR = "tests"
MODELS_CONFIG = "models_config.yaml"
OUTPUT_CSV = "evaluation_results.csv"
# ----------------------------
# Helpers: normalization / parsing / metrics
# ----------------------------
def normalize_answer(s: str) -> str:
    if not s:
        return ""
    s = s.lower()
    # remove CJK chars common garbage
    s = re.sub(r'[\u4e00-\u9fff]+', ' ', s)
    # remove punctuation
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    # remove articles (both ENG and some RU)
    s = re.sub(r'\b(a|an|the|в|и|на|с|о|об|по)\b', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s
def extract_choice_answer(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    # remove chinese markers etc
    t = re.sub(r'答案[:：]?', '', t)
    # patterns like "A. answer" or "A) answer"
    m = re.match(r'^[\s]*([A-Za-zА-Яа-яЁё0-9])[\.\)]\s*(.+)$', t)
    if m:
        return m.group(2).strip()
    # "Ответ: A" or "Answer: A"
    m2 = re.search(r'(?:Ответ|Answer)[:\s]*([A-Za-zА-Яа-яЁё0-9])', t)
    if m2:
        # return letter - cannot map to option text here
        return m2.group(1)
    # otherwise choose a short meaningful first line
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in lines:
        if len(ln.split()) <= 12:
            return ln
    return lines[0][:100]
SMOOTHER = SmoothingFunction().method1
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
def bleu_smooth(pred: str, refs: List[str]) -> float:
    try:
        return sentence_bleu([r.split() for r in refs], pred.split(), smoothing_function=SMOOTHER)
    except Exception:
        return 0.0
def rouge_l(pred: str, refs: List[str]) -> float:
    try:
        scores = [rouge.score(r, pred)['rougeL'].fmeasure for r in refs]
        return max(scores) if scores else 0.0
    except Exception:
        return 0.0
def bertscore_mean(pred: str, refs: List[str]) -> float:
    try:
        if not refs:
            return 0.0
        P, R, F1 = bert_score([pred] * len(refs), refs, lang="en", rescale_with_baseline=True)
        return float(F1.mean().item())
    except Exception:
        return 0.0
# SQuAD-style EM/F1 (updated for multiple refs)
def squad_exact_match(pred: str, refs: List[str]) -> int:
    pn = normalize_answer(pred)
    ref_norms = [normalize_answer(r) for r in refs]
    if len(ref_norms) == 1:
        if pn == ref_norms[0]:
            return 1
        return 0
    else:
        # For multiple refs, sort and join with space, compare to sorted ans parts
        ans_parts = sorted(pn.split())
        ref_parts = sorted(ref_norms)
        if ' '.join(ans_parts) == ' '.join(ref_parts):
            return 1
        return 0
def squad_f1(pred: str, refs: List[str]) -> float:
    def f1_single(pred_s, ref_s):
        p_tokens = normalize_answer(pred_s).split()
        r_tokens = normalize_answer(ref_s).split()
        if len(p_tokens) == 0 and len(r_tokens) == 0:
            return 1.0
        if len(p_tokens) == 0 or len(r_tokens) == 0:
            return 0.0
        common = {}
        for t in p_tokens:
            common[t] = common.get(t, 0) + 1
        same = 0
        for t in r_tokens:
            if common.get(t, 0) > 0:
                same += 1
                common[t] -= 1
        if same == 0:
            return 0.0
        prec = same / len(p_tokens)
        rec = same / len(r_tokens)
        return 2 * prec * rec / (prec + rec)
    best = 0.0
    for r in refs:
        best = max(best, f1_single(pred, r))
    return best
# SQuAD-style EM/F1
def squad_exact_match(pred: str, refs: List[str]) -> int:
    pn = normalize_answer(pred)
    for r in refs:
        if pn == normalize_answer(r):
            return 1
    return 0
def squad_f1(pred: str, refs: List[str]) -> float:
    def f1_single(pred_s, ref_s):
        p_tokens = normalize_answer(pred_s).split()
        r_tokens = normalize_answer(ref_s).split()
        if len(p_tokens) == 0 and len(r_tokens) == 0:
            return 1.0
        if len(p_tokens) == 0 or len(r_tokens) == 0:
            return 0.0
        common = {}
        for t in p_tokens:
            common[t] = common.get(t, 0) + 1
        same = 0
        for t in r_tokens:
            if common.get(t, 0) > 0:
                same += 1
                common[t] -= 1
        if same == 0:
            return 0.0
        prec = same / len(p_tokens)
        rec = same / len(r_tokens)
        return 2 * prec * rec / (prec + rec)
    best = 0.0
    for r in refs:
        best = max(best, f1_single(pred, r))
    return best
# Judge safe-sum utility
def safe_sum(x):
    if isinstance(x, dict):
        return sum(v for v in x.values() if isinstance(v, (int, float)))
    if isinstance(x, (int, float)):
        return x
    return 0
# Unit tests for coding (specific to binary search example)
def run_unit_tests(code_str: str) -> float:
    tests = [
        {"arr": [1, 3, 5, 7, 9], "x": 5, "expected": 2},
        {"arr": [1, 3, 5, 7, 9], "x": 0, "expected": -1},
        {"arr": [], "x": 1, "expected": -1},
        {"arr": [1], "x": 1, "expected": 0},
        {"arr": [1, 2, 3, 4, 5], "x": 1, "expected": 0},
        {"arr": [1, 2, 3, 4, 5], "x": 5, "expected": 4},
    ]
    passed = 0
    try:
        ns = {}
        exec(code_str, ns)
        func = ns.get("binary_search")
        if not callable(func):
            return 0.0
        for test in tests:
            result = func(test["arr"], test["x"])
            if result == test["expected"]:
                passed += 1
    except Exception:
        return 0.0
    return passed / len(tests) if tests else 0.0
# ----------------------------
# Model loading (robust to environment)
# ----------------------------
def try_import_bitsandbytes():
    try:
        import bitsandbytes as bnb # noqa: F401
        return True
    except Exception:
        return False
BITSANDBYTES_AVAILABLE = try_import_bitsandbytes()
def load_single_model(model_id: str, prefer_4bit: bool = True):
    """
    Tries:
      - 4-bit quant (if bitsandbytes available)
      - else 8-bit quant (if bitsandbytes available)
      - else fallback: CPU/FP16 low_cpu_mem_usage load
    Returns dict with keys: tokenizer, model, device ('cuda' or 'cpu'), pipeline (optional)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    # ensure pad/eos tokens exist
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    # prefer quantization if possible
    if BITSANDBYTES_AVAILABLE:
        if prefer_4bit:
            # attempt 4-bit
            try:
                from transformers import BitsAndBytesConfig
                bnb_conf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
                model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_conf, device_map="auto", **load_kwargs)
                return {"tokenizer": tokenizer, "model": model, "device": "cuda"}
            except Exception:
                # fallback to 8-bit
                try:
                    model = AutoModelForCausalLM.from_pretrained(model_id, load_in_8bit=True, device_map="auto", **load_kwargs)
                    return {"tokenizer": tokenizer, "model": model, "device": "cuda"}
                except Exception:
                    pass
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(model_id, load_in_8bit=True, device_map="auto", **load_kwargs)
                return {"tokenizer": tokenizer, "model": model, "device": "cuda"}
            except Exception:
                pass
    # If quantization not available or failed — try CPU/FP16 safe load
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto", **load_kwargs)
        # device_map="auto" still requires accelerate; if it fails, catch below
        return {"tokenizer": tokenizer, "model": model, "device": "cuda"}
    except Exception:
        # final fallback: load on CPU
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True, **{"trust_remote_code": True})
        return {"tokenizer": tokenizer, "model": model, "device": "cpu"}
# ----------------------------
# Generation with strict prompt + postprocessing
# ----------------------------
STOP_MARKERS = ["答案", "Варианты", "Question:", "Ответ:", "Answer:", "A.", "B.", "C.", "D.", "\u3000"]
SYSTEM_PROMPT_STRICT = (
    "Ты — эксперт. Отвечай КРАТКО одним словом или короткой фразой (не более 8 слов). "
    "Отвечай на языке вопроса. Нельзя генерировать списки, варианты, новые вопросы или "
    "примеры тестов. Если не знаешь — ответь 'Не знаю'."
)
def generate_answer(model, tokenizer, prompt: str, topic: str, max_new_tokens_default: int = 64):
    """
    Generate answer based on topic. Returns empty string if generation is non-informative,
    so caller may attempt fallback.
    """
    if topic == "coding":
        system = "Ты — программист на Python. Напиши только код запрошенной функции. Без объяснений."
        max_new_tokens = 256
        use_strict_post = False
    elif topic == "translation":
        system = "Ты — эксперт-переводчик. Переведи данный текст точно."
        max_new_tokens = 128
        use_strict_post = False
    elif topic == "summarization":
        system = "Ты — эксперт по суммаризации. Дай краткое резюме."
        max_new_tokens = 64
        use_strict_post = False
    else:
        system = SYSTEM_PROMPT_STRICT
        max_new_tokens = max_new_tokens_default
        use_strict_post = True
    model_device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    # build input text: prefer chat template if tokenizer supports it
    use_chat_template = hasattr(tokenizer, "apply_chat_template")
    try:
        if use_chat_template:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            input_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True, # Crucial: adds assistant start for generation
                return_tensors="pt"
            ).to(model_device)
            attention_mask = input_ids.ne(tokenizer.pad_token_id).to(model_device) # Better mask handling
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                attention_mask=attention_mask
            )
            with torch.no_grad():
                out = model.generate(input_ids, **gen_kwargs)
            # Decode ONLY new tokens
            generated_ids = out[0][len(input_ids[0]):]
            raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        else:
            # Non-chat fallback: append assistant trigger
            input_text = system + "\n\n" + prompt + "\nОтвет:"
            inputs = tokenizer(input_text, return_tensors="pt").to(model_device)
            with torch.no_grad():
                out = model.generate(inputs["input_ids"], max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            # Decode ONLY new tokens
            generated_ids = out[0][len(inputs["input_ids"][0]):]
            raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    except Exception as e:
        return ""
    # remove CJK garbage and weird tokens
    raw = re.sub(r'[\u4e00-\u9fff]+', ' ', raw)
    raw = raw.strip()
    if use_strict_post:
        # cut off at any stop marker
        for mark in STOP_MARKERS:
            if mark in raw:
                raw = raw.split(mark)[0]
        # extract short answer if possible
        candidate = extract_choice_answer(raw)
        candidate = re.sub(r'\s+', ' ', candidate).strip()
        # if candidate is empty -> consider as failure
        if not candidate:
            return ""
        return candidate
    else:
        return raw
# ----------------------------
# Judge using local model (optional)
# ----------------------------
JUDGE_SYSTEM_PROMPT = (
    "Ты — эксперт по оценке. Следуй инструкциям и выводи только запрошенный JSON."
)
def judge_score(model_obj, prompt: str, answer: str, reference: str) -> float:
    """
    Простая функция оценки: возвращает число от 0 до 1.
    model_obj: dict с keys 'model' и 'tokenizer'
    """
    try:
        model = model_obj["model"]
        tokenizer = model_obj["tokenizer"]
        device = next(model.parameters()).device
        # формируем простой prompt
        input_text = (
            f"Оцени, насколько ответ модели верен и релевантен по отношению к референсу.\n\n"
            f"Вопрос: {prompt}\n"
            f"Референсный ответ: {reference}\n"
            f"Ответ модели: {answer}\n\n"
            "Дай оценку от 0 до 1:"
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                inputs["input_ids"],
                max_new_tokens=16,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )
        # получаем текст ответа
        gen_text = tokenizer.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True).strip()
        # пытаемся вытащить число из текста
        match = re.search(r'0(\.\d+)?|1(\.0+)?', gen_text)
        if match:
            return float(match.group(0))
        else:
            # если не смогли, fallback: 0
            return 0.0
    except Exception:
        return 0.0

def main():
    # read config
    with open(MODELS_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # load models (tokenizer+model) into dict
    loaded: Dict[str, Dict[str, Any]] = {}
    for m in cfg.get("models", []):
        name = m.get("name")
        mid = m.get("model_id")
        print(f"[loader] Loading {name} ({mid}) ...")
        try:
            info = load_single_model(mid, prefer_4bit=True)
            # If model loaded on CPU, keep it but note device
            # ensure model is in eval mode
            info["model"].eval()
            loaded[name] = info
            print(f"[loader] {name} loaded; device: {info['device']}")
        except Exception as e:
            print(f"[loader] Failed to load {name}: {e}")
    if not loaded:
        raise RuntimeError("No models loaded. Check models_config.yaml and environment (bitsandbytes/accelerate).")
    # choose judge: prefer Qwen2-1.5B if present, else first model
    judge_obj = loaded.get("Qwen2-1.5B")
    if judge_obj is None:
        first_k = next(iter(loaded.keys()))
        judge_obj = loaded[first_k]
    # prepare CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "model", "task_id", "prompt", "reference", "model_answer", "time_sec",
            "exact_match", "f1", "bleu", "rougeL", "bertscore",
            "judge_score", "eval_mode", "primary_score"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        # iterate jsonl files
        for fname in os.listdir(DATA_DIR):
            if not fname.endswith(".jsonl"):
                continue
            path = os.path.join(DATA_DIR, fname)
            print(f"[runner] Processing file: {path}")
            with open(path, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"Processing {fname}"):
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    task_id = item.get("id", "")
                    prompt = item.get("prompt", "")
                    if "context" in item:
                        full_prompt = item["context"] + "\n" + prompt
                    else:
                        full_prompt = prompt
                    refs = item.get("references", [])
                    if isinstance(refs, str):
                        refs = [refs]
                    if not refs:
                        refs = [item.get("answer", "")] if item.get("answer") else []
                    topic = item.get("topic", "")
                    eval_mode = item.get("eval_mode", "default")
                    for model_name, info in loaded.items():
                        model = info["model"]
                        tokenizer = info["tokenizer"]
                        t0 = time.time()
                        ans = generate_answer(model, tokenizer, full_prompt, topic, max_new_tokens_default=64)
                        # fallback: if empty, one more try with slightly larger token budget
                        if not ans:
                            ans = generate_answer(model, tokenizer, full_prompt, topic, max_new_tokens_default=128)
                        elapsed = time.time() - t0
                        # compute metrics (use SQuAD-style EM/F1)
                        em = squad_exact_match(ans, refs)
                        f1 = squad_f1(ans, refs)
                        bleu = bleu_smooth(ans, refs) if refs else 0.0
                        rougeL = rouge_l(ans, refs) if refs else 0.0
                        bert = bertscore_mean(ans, refs) if refs else 0.0
                        # judge (safe)
                        reference_for_judge = " | ".join(refs) if refs else ""
                        judge_score_val = judge_score(judge_obj, full_prompt, ans, reference_for_judge)
                        # compute primary_score based on eval_mode
                        if eval_mode == "bleu":
                            primary = bleu
                        elif eval_mode == "exact_match":
                            primary = em
                        elif eval_mode == "rouge":
                            primary = rougeL
                        elif eval_mode == "unit_tests_passed":
                            primary = run_unit_tests(ans)
                        elif eval_mode == "classification":
                            primary = em
                        elif eval_mode == "set_match":
                            ans_set = set(sorted(normalize_answer(ans).split()))
                            ref_set = set(sorted([normalize_answer(r) for r in refs]))
                            primary = 1.0 if ans_set == ref_set else 0.0
                        else:
                            primary = f1 # default to F1
                        writer.writerow({
                            "model": model_name,
                            "task_id": task_id,
                            "prompt": prompt,
                            "reference": " | ".join(refs),
                            "model_answer": ans,
                            "time_sec": round(elapsed, 3),
                            "exact_match": em,
                            "f1": round(f1, 3),
                            "bleu": round(bleu, 3),
                            "rougeL": round(rougeL, 3),
                            "bertscore": round(bert, 3),
                            "judge_score": round(judge_score_val, 3),
                            "eval_mode": eval_mode,
                            "primary_score": round(primary, 3)
                        })
    print(f"[done] Evaluation completed. Results saved to {OUTPUT_CSV}")
    try:
        df = pd.read_csv(OUTPUT_CSV)
        print(df.head(40).to_string(index=False))
    except Exception:
        pass
if __name__ == "__main__":
    main()