# code/train_lora.py
import json, argparse, math, os
from dataclasses import dataclass
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from utils import get_prompt, get_bnb_config

from dataclasses import dataclass

try:
    import wandb
except Exception:
    wandb = None


TARGET_MODULES = ["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"]

def load_data(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

class SFTDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=1024):
        self.data = data
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        instr = item["instruction"]
        answer = item.get("output", "")
        prompt = get_prompt(instr)

        # 形成：「[PROMPT] + [ANSWER]」
        # labels 只訓練 ANSWER 區段；PROMPT 區段設成 -100（忽略 loss）
        prompt_ids = self.tok.encode(prompt, add_special_tokens=False)
        ans_ids = self.tok.encode(answer, add_special_tokens=False)

        input_ids = prompt_ids + ans_ids + [self.tok.eos_token_id]
        input_ids = input_ids[: self.max_len]

        # labels：前段是 -100，答案部分與 eos 才計算 loss
        labels = [-100]*len(prompt_ids) + ans_ids + [self.tok.eos_token_id]
        labels = labels[: self.max_len]

        # attention mask
        attn = [1]*len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

@dataclass
class NoMaskCollator:
    tokenizer: AutoTokenizer
    pad_to_multiple_of: int = 8

    def __call__(self, features):
        # 1) 先取出 labels，避免 tokenizer.pad 嘗試直接轉 tensor 失敗
        labels = [f["labels"] for f in features]
        for f in features:
            f.pop("labels")

        # 2) 用 tokenizer.pad 對 input_ids / attention_mask 做 padding（固定長度）
        batch = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        seq_len = batch["input_ids"].shape[1]

        # 3) 對 labels 手動補成同長度，用 -100 當 ignore_index
        padded_labels = torch.full(
            (len(labels), seq_len), fill_value=-100, dtype=torch.long
        )
        for i, lab in enumerate(labels):
            # 截斷到 seq_len，避免某些樣本超長
            lab = lab[:seq_len]
            padded_labels[i, :len(lab)] = torch.tensor(lab, dtype=torch.long)

        batch["labels"] = padded_labels
        return batch
    
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def get_global_grad_norm(model):
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    device = params[0].grad.device
    return float(torch.norm(torch.stack([torch.norm(p.grad.detach(), 2).to(device) for p in params]), 2).item())

from transformers import TrainerCallback
import csv, time

class LogCallback(TrainerCallback):
    """把訓練過程寫到 output_dir/train_metrics.csv；若開啟 wandb 也同步上傳"""
    def __init__(self, out_dir, use_wandb=False):
        self.csv_path = os.path.join(out_dir, "train_metrics.csv")
        self.use_wandb = use_wandb
        self.csv_file = None
        self.csv_writer = None

    def on_train_begin(self, args, state, control, **kwargs):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["time","step","epoch","loss","learning_rate","ppl","grad_norm"])

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if not logs:
            return
        step = int(state.global_step)
        epoch = float(state.epoch) if state.epoch is not None else -1
        loss = logs.get("loss")
        lr   = logs.get("learning_rate")
        grad_norm = logs.get("grad_norm")
        ppl = math.exp(loss) if isinstance(loss,(float,int)) else None

        if grad_norm is None and model is not None:
            try:
                grad_norm = get_global_grad_norm(model)
            except Exception:
                grad_norm = None

        now = int(time.time())
        self.csv_writer.writerow([now, step, epoch, loss, lr, ppl, grad_norm])
        self.csv_file.flush()

        if self.use_wandb and wandb is not None:
            payload = {}
            if loss is not None: payload["train/loss"] = loss
            if lr   is not None: payload["train/lr"] = lr
            if ppl  is not None: payload["train/ppl"] = ppl
            if grad_norm is not None: payload["train/grad_norm"] = grad_norm
            if payload:
                wandb.log(payload, step=step)

    def on_train_end(self, args, state, control, **kwargs):
        if self.csv_file:
            self.csv_file.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Qwen/Qwen3-4B")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--output_dir", default="adapter_checkpoint")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per_device_train_batch_size", type=int, default=4)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3407)

    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--wandb_project", default="adl2025-hw2")
    ap.add_argument("--wandb_run_name", default=None)
    ap.add_argument("--wandb_mode", default=None)  # 可設 "offline" / "online" / None

    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = get_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False  # 以免梯度檢查點衝突

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_data = load_data(args.train_file)
    ds_train = SFTDataset(train_data, tokenizer, max_len=args.max_length)
    collator = NoMaskCollator(tokenizer)

    os.makedirs(args.output_dir, exist_ok=True)

    # --- 可選 wandb 初始化（只在訓練使用；run.sh 不會觸發） ---
    report_to = []
    if args.use_wandb:
        if wandb is None:
            print("[WARN] wandb 未安裝，將只寫 CSV，不上傳雲端。")
        else:
            if args.wandb_mode:
                os.environ["WANDB_MODE"] = args.wandb_mode  # "offline" / "online"
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config={
                    "model": args.model_name,
                    "max_length": args.max_length,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "lr": args.lr,
                    "epochs": args.epochs,
                    "per_device_train_batch_size": args.per_device_train_batch_size,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "warmup_ratio": args.warmup_ratio,
                    "seed": args.seed,
                },
            )
            report_to = ["wandb"]
    # ----------------------------------------------------


    targs = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        bf16=True,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        optim="adamw_torch",
        weight_decay=0.01,
        dataloader_num_workers=4,
        save_safetensors=False,  # 以 .bin 方式保存，避免 safetensors 兼容/損毀問題
        report_to=report_to,   # ← 用這個
        seed=args.seed,
    )


    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds_train,
        data_collator=collator,
    )


    # 參數統計（便於報告）
    total, trainable = count_params(model)
    print(f"[PARAMS] total={total/1e6:.2f}M, trainable={trainable/1e6:.2f}M")
    if args.use_wandb and wandb is not None:
        wandb.summary["params/total_M"] = total/1e6
        wandb.summary["params/trainable_M"] = trainable/1e6

    # 掛上記錄回呼（永遠寫 CSV；若開啟 wandb 也會同步）
    trainer.add_callback(LogCallback(args.output_dir, use_wandb=(args.use_wandb and wandb is not None)))


    trainer.train()
    # 保存在 adapter_checkpoint/（PEFT 權重）
    # 使用 .bin（非 safetensors）保存，降低因 safetensors header 損毀導致的載入問題
    model.save_pretrained(args.output_dir, safe_serialization=False)
    tokenizer.save_pretrained(args.output_dir)

    

if __name__ == "__main__":
    main()
