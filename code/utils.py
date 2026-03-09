# utils.py
from transformers import BitsAndBytesConfig
import torch

def get_prompt(instruction: str) -> str:
    return (
        "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
        "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。"
        f"USER: {instruction}\nASSISTANT:"
    )

# # few shot:
# def get_prompt(instruction: str) -> str:
#     examples = [
#     ("\n硃全忠聽後哈哈大笑。", "全忠大笑。"),
#     ("\n第二年召迴朝廷，改任著作佐郎，直史館，改任左拾遺。", "明年召還，改著作佐郎，直史館，改左拾遺。"),
#     ("\n靈鑒忽臨，忻歡交集，乃迴燈拂席以延之。","答案：靈仙忽然光臨，趙旭歡欣交集，於是他就把燈點亮，拂拭乾淨床席來延請仙女。"),
#     ("希望您以後留意，不要再齣這樣的事，你的小女兒病就會好。\n這句話在古代怎麼說：","以後幸長官留意，勿令如此。")
#     ]
#     few_shots = "\n".join([f"USER: {src}\nASSISTANT: {tgt}" for src, tgt in examples])
#     return (
#     "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
#     "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。\n"
#     f"{few_shots}\n"
#     f"USER: {instruction}\nASSISTANT:"
#     )

def get_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
