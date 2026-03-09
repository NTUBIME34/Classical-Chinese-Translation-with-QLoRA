import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import argparse

from utils import get_prompt, get_bnb_config


def perplexity(
    model,
    tokenizer,
    data,
    max_length=2048,
    device="cuda",
):
    model.eval()
    data_size = len(data)
    instructions = [get_prompt(x["instruction"]) for x in data]
    outputs = [x["output"] for x in data]

    # Tokenize (先各自編碼，再手動拼起 input+output)
    tokenized_instructions = tokenizer(instructions, add_special_tokens=False)
    tokenized_outputs = tokenizer(outputs, add_special_tokens=False)
    output_masks = []

    # Format to one sequence per sample: [BOS] + instr + output + [EOS]
    for i in range(data_size):
        instr_ids = [tokenizer.bos_token_id] + tokenized_instructions["input_ids"][i]
        out_ids = tokenized_outputs["input_ids"][i] + [tokenizer.eos_token_id]

        input_ids = (instr_ids + out_ids)[:max_length]
        attn_mask = [1] * len(input_ids)

        # 只對 output 區段計算 loss
        output_mask = ([0] * min(len(instr_ids), max_length)) + \
                      ([1] * max(0, min(len(out_ids), max_length - len(instr_ids))))
        output_mask = output_mask[:max_length]

        tokenized_instructions["input_ids"][i] = torch.tensor(input_ids, dtype=torch.long)
        tokenized_instructions["attention_mask"][i] = torch.tensor(attn_mask, dtype=torch.long)
        output_masks.append(torch.tensor(output_mask, dtype=torch.long))

    # Calculate ppl
    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    for i in tqdm(range(data_size)):
        input_ids = tokenized_instructions["input_ids"][i].unsqueeze(0).to(device)
        attn_mask = tokenized_instructions["attention_mask"][i].unsqueeze(0).to(device)
        output_mask = output_masks[i].unsqueeze(0).to(device)
        labels = input_ids  # LM 目標為下一個 token

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            logits = out.logits  # [B, T, V]

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_output_mask = output_mask[..., 1:].contiguous()  # 只評分 output token

        # CE: [B, V, T] 與 [B, T]
        token_loss = loss_fct(shift_logits.transpose(1, 2), shift_labels)  # [B, T]
        masked_loss = (token_loss * shift_output_mask).sum(dim=1) / shift_output_mask.sum(dim=1).clamp(min=1)
        perplexity_batch = torch.exp(masked_loss)  # [B]
        ppls += perplexity_batch.tolist()

    return {"perplexities": ppls, "mean_perplexity": float(np.mean(ppls))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="Qwen/Qwen3-4B",
        help="The path or HF ID of the base model.",
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        required=True,
        help="Path to test data (JSON list with 'instruction' and 'output').",
    )
    # 只有你想用 LoRA 才設定這兩個參數
    parser.add_argument(
        "--use_peft",
        action="store_true",
        help="If set, will load a PEFT/LoRA adapter from --peft_path.",
    )
    parser.add_argument(
        "--peft_path",
        type=str,
        default="",
        help="Path to the saved PEFT checkpoint (used only if --use_peft).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Max sequence length for input+output.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Load model with torch.bfloat16 when possible.",
    )
    args = parser.parse_args()

    # Load model & tokenizer
    dtype = torch.bfloat16 if args.bf16 else None
    bnb_config = get_bnb_config()  # 允許 4/8-bit 量化（若有設定）

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=dtype,
        quantization_config=bnb_config,
        device_map="auto" if args.device == "cuda" else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)

    # Tokenizer special tokens 保底
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id

    # (可選) 載入 LoRA
    if args.use_peft:
        if not args.peft_path:
            raise ValueError("--use_peft 需要同時提供 --peft_path")
        try:
            from peft import PeftModel
        except ImportError:
            raise ImportError("未安裝 peft，請先 `pip install peft` 或移除 --use_peft。")
        model = PeftModel.from_pretrained(model, args.peft_path)

    # 固定到指定 device（若非 device_map=auto）
    if args.device == "cpu":
        model = model.to("cpu")

    # 讀資料並評估
    with open(args.test_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ppl = perplexity(
        model=model,
        tokenizer=tokenizer,
        data=data,
        max_length=args.max_length,
        device=args.device,
    )
    print("Mean perplexity:", ppl["mean_perplexity"])


if __name__ == "__main__":
    main()
