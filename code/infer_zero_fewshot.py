import argparse, json, os, random, warnings
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
try:
    from utils import get_prompt, get_bnb_config
except Exception:
    # 後備：若 utils.get_prompt 暫時不可用，這裡提供簡易版
    def get_prompt(instruction: str) -> str:
        return (
            "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
            "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。\n"
            f"USER: {instruction}\nASSISTANT:"
        )
    def get_bnb_config():
        return None  # 不量化則回傳 None

BIN_CANDS = ["adapter_model.bin", "pytorch_adapter.bin", "pytorch_model.bin"]
SF_CANDS = ["adapter_model.safetensors"]

def _has_file(d, names):
    for n in names:
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    return None

def _pick_adapter_dir(root_dir: str):
    # 直接可用
    if _has_file(root_dir, BIN_CANDS) or _has_file(root_dir, SF_CANDS):
        return root_dir
    # 嘗試挑最新 checkpoint-*
    try:
        subs = [os.path.join(root_dir, d) for d in os.listdir(root_dir)
                if d.startswith("checkpoint-") and os.path.isdir(os.path.join(root_dir, d))]
        subs.sort(key=lambda p: (int(os.path.basename(p).split("-")[-1]) if os.path.basename(p).split("-")[-1].isdigit() else -1,
                                 os.path.getmtime(p)), reverse=True)
        for sub in subs:
            if _has_file(sub, BIN_CANDS) or _has_file(sub, SF_CANDS):
                return sub
    except Exception:
        pass
    return None

def build_fewshot_prompt(examples, instruction: str) -> str:
    # 多組示例 + 當前問題，格式對齊 USER/ASSISTANT
    shots = "\n\n".join([f"USER: {ex['instruction']}\nASSISTANT: {ex['output']}" for ex in examples])
    header = (
        "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
        "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。\n"
    )
    return header + shots + f"\n\nUSER: {instruction}\nASSISTANT:"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--input_json", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--few_shot_k", type=int, default=0, help="K>0 啟用 Few-Shot ICL")
    ap.add_argument("--train_json", default="", help="Few-Shot 從此檔挑示例（需含 instruction/output）")
    ap.add_argument("--selection", choices=["random", "first"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adapter_path", default="", help="可留空；若提供會嘗試載入 LoRA")
    ap.add_argument("--max_input_length", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb_cfg = get_bnb_config()
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    # Optional LoRA（預設不載入 = Zero/Few-Shot 基底模型）
    model = base
    use_adapter = False
    if args.adapter_path:
        if os.path.isdir(args.adapter_path):
            picked = _pick_adapter_dir(args.adapter_path) or args.adapter_path
            weight = _has_file(picked, BIN_CANDS) or _has_file(picked, SF_CANDS)
            if weight:
                try:
                    model = PeftModel.from_pretrained(base, picked)
                    use_adapter = True
                    print(f"[INFO] Loaded LoRA: {picked} ({os.path.basename(weight)})")
                except Exception as e:
                    warnings.warn(f"[WARN] Load LoRA failed: {e}. Use base model.")
            else:
                cfg_only = os.path.isfile(os.path.join(picked, "adapter_config.json"))
                if cfg_only:
                    warnings.warn(f"[WARN] Only adapter_config.json in '{picked}'. Use base model.")
        else:
            warnings.warn(f"[WARN] adapter_path '{args.adapter_path}' not found. Use base model.")

    with open(args.input_json, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    # 準備 Few-Shot 示例
    examples = []
    if args.few_shot_k > 0:
        assert args.train_json, "--train_json is required when few_shot_k > 0"
        with open(args.train_json, "r", encoding="utf-8") as f:
            train_data = json.load(f)
        pool = [x for x in train_data if "instruction" in x and "output" in x]
        if args.selection == "first":
            examples = pool[:args.few_shot_k]
        else:
            random.seed(args.seed)
            examples = random.sample(pool, k=min(args.few_shot_k, len(pool)))
        print(f"[INFO] Few-shot enabled: k={len(examples)}, selection={args.selection}")

    # 構建 prompts
    prompts, ids = [], []
    for idx, ex in enumerate(test_data):
        ins = ex.get("instruction", "")
        ids.append(ex.get("id", str(idx)))
        if examples:
            prompt = build_fewshot_prompt(examples, ins)
        else:
            prompt = get_prompt(ins)
        prompts.append(prompt)

    # 批次生成
    outs = []
    torch.set_grad_enabled(False)
    model.eval()
    for i in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[i:i + args.batch_size]
        enc = tok(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )

        decoded = tok.batch_decode(gen, skip_special_tokens=True)
        for j, full in enumerate(decoded):
            ans = full.split("ASSISTANT:")[-1].strip()
            outs.append({"id": ids[i + j], "output": ans})

        if ((i // args.batch_size) + 1) % 5 == 0:
            print(f"[INFO] processed {min(i + args.batch_size, len(prompts))}/{len(prompts)}")

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(outs, f, ensure_ascii=False, indent=2)

    mode = "lora" if use_adapter else ("few-shot" if examples else "zero-shot")
    print(f"[DONE] Saved to {args.output_json} (mode={mode}, base={args.base_model})")

if __name__ == "__main__":
    main()