import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "/home/cheweichang/Course/ADL/hw2/adapter_checkpoint_train/train_metrics.csv"   # 換成你的CSV路徑
OUT_PATH = "ppl_learning_curve_step.png"

# 讀取與清理
df = pd.read_csv(CSV_PATH)
for col in ["time","step","epoch","loss","learning_rate","ppl","grad_norm"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

clean = df.dropna(subset=["ppl","step"]).copy()
clean = clean[clean["ppl"] > 0].sort_values("step")

# 作圖（PPL vs step）
plt.figure()
plt.plot(clean["step"], clean["ppl"], marker="o")
plt.xlabel("Training Step")
plt.ylabel("Perplexity (PPL)")
plt.title("Learning Curve (PPL) on Public Testing Set")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200)
print(f"Saved: {OUT_PATH}")
