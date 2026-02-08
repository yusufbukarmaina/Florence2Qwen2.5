import os
import re
import json
import math
import time
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from datasets import load_dataset, Dataset, DatasetDict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForVision2Seq,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from huggingface_hub import HfApi

from beaker_config import (
    DATASET_ID,
    QWEN_MODEL_ID,
    FLORENCE_MODEL_ID,
    OUTPUT_DIR,
    SEED,
    QUESTION_PROMPT,
)

# ----------------------------
# Utilities
# ----------------------------
VOL_RE = re.compile(r"(-?\d+(?:\.\d+)?)")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_number(text: str) -> Optional[float]:
    """
    Extract first float-like number from model output.
    Returns None if not found.
    """
    if text is None:
        return None
    m = VOL_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except:
        return None

def infer_label(example: Dict[str, Any]) -> float:
    """
    Try to find the ground-truth volume field in your dataset row.
    Adaptable: checks common names.
    """
    for k in ["volume_ml", "label", "target", "volume", "ml", "beaker_ml_value"]:
        if k in example and example[k] is not None:
            try:
                return float(example[k])
            except:
                pass
    # If stored in text like "The liquid volume is approximately 32.5 mL."
    for k in ["volume_label", "caption", "text", "answer"]:
        if k in example and example[k]:
            v = extract_number(str(example[k]))
            if v is not None:
                return float(v)
    raise ValueError(
        "Could not find ground truth volume in example. "
        "Ensure your dataset has a numeric column like 'volume_ml' or 'label'."
    )

def get_image(example: Dict[str, Any]):
    """
    HF image datasets typically store images under 'image' as PIL.
    """
    if "image" not in example:
        raise ValueError("Dataset must include an 'image' column.")
    return example["image"]

def split_70_15_15(ds: Dataset, seed: int = 42) -> DatasetDict:
    """
    If your HF dataset doesn't already have train/validation/test splits,
    we create them: 70% train, 15% val, 15% test.
    """
    ds = ds.shuffle(seed=seed)
    # First split off 30% temp
    split1 = ds.train_test_split(test_size=0.30, seed=seed)
    train = split1["train"]
    temp = split1["test"]
    # Split temp into 50/50 => 15%/15%
    split2 = temp.train_test_split(test_size=0.50, seed=seed)
    val = split2["train"]
    test = split2["test"]
    return DatasetDict(train=train, validation=val, test=test)

# ----------------------------
# Data Collator (VQA style)
# ----------------------------
@dataclass
class VQACollator:
    processor: Any
    tokenizer: Any
    model_family: str  # "qwen" or "florence"
    max_length: int = 512

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [get_image(x) for x in batch]
        labels_num = [infer_label(x) for x in batch]

        # We force the answer to be a short numeric string.
        answers = [str(x) for x in labels_num]
        prompts = [QUESTION_PROMPT for _ in batch]

        # Different VLMs have slightly different processors; we keep a generic approach:
        # Encode image + text; then encode labels as text target.
        model_inputs = self.processor(
            images=images,
            text=prompts,
            return_tensors="pt",
            padding=True,
        )

        with self.processor.as_target_processor() if hasattr(self.processor, "as_target_processor") else nullcontext():
            label_tokens = self.tokenizer(
                answers,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=32,
            )

        # Trainer expects labels in "labels"
        model_inputs["labels"] = label_tokens["input_ids"]
        return model_inputs

class nullcontext:
    def __enter__(self): return self
    def __exit__(self, *args): return False

# ----------------------------
# Model loading + LoRA
# ----------------------------
def build_lora_config(model_family: str, r: int, alpha: int, dropout: float) -> LoraConfig:
    # Common transformer module names (works for many decoder-only LMs)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    # Some VLMs may use different names; if you hit an error, you can extend target_modules.
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="SEQ_2_SEQ_LM" if model_family == "florence" else "CAUSAL_LM",
        target_modules=target_modules,
    )

def load_model_and_processors(model_name: str, model_family: str, use_4bit: bool):
    """
    Loads model + processor + tokenizer.
    - For Florence-2
    - For Qwen2.5-VL
    """
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    # Tokenizer: some processors have tokenizer built-in; we still load a tokenizer safely
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)
    except:
        # fallback: many processors include tokenizer
        if hasattr(processor, "tokenizer"):
            tokenizer = processor.tokenizer

    if tokenizer is None:
        raise RuntimeError("Tokenizer could not be loaded.")

    kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if model_family == "florence":
        model = AutoModelForVision2Seq.from_pretrained(model_name, **kwargs)
    else:
        # Qwen VL often works with Vision2Seq too, but some repos expose CausalLM.
        try:
            model = AutoModelForVision2Seq.from_pretrained(model_name, **kwargs)
        except:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    # Optional 4-bit (needs bitsandbytes)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    return model, processor, tokenizer

# ----------------------------
# Evaluation
# ----------------------------
@torch.no_grad()
def evaluate_regression(model, processor, tokenizer, ds: Dataset, batch_size: int = 4, max_new_tokens: int = 16) -> Dict[str, float]:
    model.eval()

    y_true = []
    y_pred = []

    # Iterate
    for i in tqdm(range(0, len(ds), batch_size), desc="Evaluating"):
        batch = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        images = [get_image(x) for x in batch]
        gt = [infer_label(x) for x in batch]

        inputs = processor(images=images, text=[QUESTION_PROMPT]*len(batch), return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for g, t in zip(gt, texts):
            pred = extract_number(t)
            if pred is None:
                # if model output is weird, fall back to NaN (we skip)
                continue
            y_true.append(float(g))
            y_pred.append(float(pred))

    if len(y_true) == 0:
        raise RuntimeError("No valid predictions were parsed. Check prompt/decoding.")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "n": len(y_true)}

# ----------------------------
# Push to Hub
# ----------------------------
def push_model_to_hub(local_dir: str, repo_id: str, private: bool = False):
    """
    Uploads the folder (including adapter weights if PEFT) to HF Hub.
    Requires HF_TOKEN env or logged-in huggingface-cli.
    """
    api = HfApi()
    api.create_repo(repo_id=repo_id, exist_ok=True, private=private)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=local_dir,
        path_in_repo=".",
    )

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_family", choices=["qwen", "florence"], required=True,
                        help="Which model to fine-tune: qwen or florence")
    parser.add_argument("--dataset_id", type=str, default=DATASET_ID)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", type=str, default="")
    parser.add_argument("--hub_private", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)

    model_name = QWEN_MODEL_ID if args.model_family == "qwen" else FLORENCE_MODEL_ID
    run_name = f"{args.model_family}_beaker_lora"
    out_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"✅ Loading dataset: {args.dataset_id}")
    raw = load_dataset(args.dataset_id)

    # If dataset already has splits, keep them; otherwise create from one split.
    if isinstance(raw, DatasetDict) and all(k in raw for k in ["train", "validation", "test"]):
        dsd = raw
        print("✅ Using existing splits from HF dataset.")
    else:
        # Try common single split keys
        if isinstance(raw, DatasetDict):
            base_key = "train" if "train" in raw else list(raw.keys())[0]
            base = raw[base_key]
        else:
            base = raw
        dsd = split_70_15_15(base, seed=args.seed)
        print("✅ Created splits: 70/15/15")

    print("✅ Loading model:", model_name)
    model, processor, tokenizer = load_model_and_processors(model_name, args.model_family, args.use_4bit)

    print("✅ Applying LoRA...")
    lora_cfg = build_lora_config(args.model_family, args.lora_r, args.lora_alpha, args.lora_dropout)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    collator = VQACollator(processor=processor, tokenizer=tokenizer, model_family=args.model_family)

    training_args = TrainingArguments(
        output_dir=out_dir,
        run_name=run_name,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dsd["train"],
        eval_dataset=dsd["validation"],
        data_collator=collator,
    )

    print("🚀 Training...")
    trainer.train()

    print("💾 Saving model/adapters...")
    trainer.save_model(out_dir)
    try:
        processor.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    except:
        pass

    print("📏 Evaluating on test set...")
    metrics = evaluate_regression(model, processor, tokenizer, dsd["test"], batch_size=args.batch_size)
    print("✅ Test metrics:", metrics)

    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if args.push_to_hub:
        if not args.hub_repo_id:
            raise ValueError("--hub_repo_id is required when --push_to_hub is set")
        print(f"⬆️ Uploading to HF Hub: {args.hub_repo_id}")
        push_model_to_hub(out_dir, args.hub_repo_id, private=args.hub_private)
        print("✅ Uploaded successfully.")

if __name__ == "__main__":
    main()
