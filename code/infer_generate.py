# code/infer_generate.py
import json, argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from utils import get_prompt, get_bnb_config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter_path", required=False)
    ap.add_argument("--input_json", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--max_input_length", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--batch_size", type=int, default=16)  # A6000 推論可放大
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    # 對於 decoder-only 架構，需使用左側 padding 以獲得正確的生成行為
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = get_bnb_config()
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    outputs = []
    # 批次生成
    for i in range(0, len(data), args.batch_size):
        batch = data[i:i+args.batch_size]
        prompts = [get_prompt(ex["instruction"]) for ex in batch]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        # 只截取新生成的內容，並清理特殊符號
        for j, g in enumerate(gen):
            full = tokenizer.decode(g, skip_special_tokens=True)
            # 以 prompt 作切分，取其後段作為答案
            ans = full.split("ASSISTANT:")[-1].strip()
            outputs.append({"id": batch[j]["id"], "output": ans})

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
