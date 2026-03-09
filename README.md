# Classical-to-Modern Chinese Translation via QLoRA Fine-tuning

Fine-tune `Qwen/Qwen3-4B` using QLoRA technique to translate Classical Chinese (文言文) to Modern Chinese (白話文). This project demonstrates instruction tuning, parameter-efficient fine-tuning, and inference with lightweight LoRA adapters.

## 📋 Overview

This project implements a translation model that bridges the gap between Classical Chinese and Modern Chinese using:
- **Model**: Qwen/Qwen3-4B (quantized to 4-bit)
- **Technique**: QLoRA (Quantized Low-Rank Adaptation)
- **Task**: Instruction Tuning for Classical-to-Modern Chinese translation

### Key Features
- ✅ Parameter-efficient fine-tuning (only ~2% trainable parameters)
- ✅ Low memory footprint (~8GB VRAM)
- ✅ Lightweight artifact distribution (only LoRA weights, not base models)
- ✅ Easy reproducibility with automated setup scripts

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Environment Setup
```bash
# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Required Dependencies
- `torch==2.4.1`
- `transformers>=4.51.0`
- `bitsandbytes==0.44.1`
- `peft==0.13.0`
- `gdown` (for downloading LoRA weights)
- `wandb` (optional, for experiment tracking)

### 3. Download Pretrained LoRA Weights (Optional)
```bash
bash download.sh
```

This script will download the fine-tuned LoRA adapter weights from cloud storage. Skip this if you want to train from scratch.

### 4. Run Inference
```bash
bash run.sh Qwen/Qwen3-4B adapter_checkpoint data/private_test.json output.json
```

Or run the inference script directly:
```bash
python code/infer_generate.py \
  --model_name_or_path Qwen/Qwen3-4B \
  --adapter_checkpoint adapter_checkpoint/ \
  --input_json data/private_test.json \
  --output_json results.json
```

---

## 📁 Project Structure

```
.
├── code/                          # Main training & inference scripts
│   ├── train_lora.py             # LoRA fine-tuning script
│   ├── infer_generate.py         # Inference with LoRA adapter
│   ├── infer_zero_fewshot.py     # Zero-shot & Few-shot inference
│   ├── ppl.py                    # Perplexity evaluation (with LoRA)
│   ├── ppl_norequired.py         # Perplexity evaluation (baseline)
│   ├── plot_ppl.py               # Visualization utilities
│   └── utils.py                  # Utility functions
├── data/                          # Datasets
│   ├── train.json                # Training set
│   ├── public_test.json          # Public test set (no output)
│   └── private_test.json         # Private test set (no output)
├── adapter_checkpoint/            # Fine-tuned LoRA weights
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── requirements.txt               # Python dependencies
├── run.sh                         # Quick inference script
├── download.sh                    # Download LoRA weights from cloud
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

---

## 📊 Data Format

### Training/Validation Data
JSON list format with the following structure:
```json
[
  {
    "id": "optional_id",
    "instruction": "User input/prompt",
    "output": "Expected assistant response"
  },
  ...
]
```

### Test Data
Requires only instruction field (output optional):
```json
[
  {
    "id": "optional_id",
    "instruction": "User input/prompt"
  },
  ...
]
```

---

## 🎯 Training

### Command-line Training
```bash
python code/train_lora.py \
  --model_name Qwen/Qwen3-4B \
  --train_file data/train.json \
  --output_dir adapter_checkpoint_custom \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --learning_rate 2e-4 \
  --lora_r 32 \
  --lora_alpha 64 \
  --max_length 1024
```

### Key Training Parameters
- `--model_name`: Base model name (HuggingFace Hub)
- `--train_file`: Path to training data (JSON)
- `--output_dir`: Output directory for LoRA weights
- `--num_train_epochs`: Number of training epochs (default: 3)
- `--per_device_train_batch_size`: Batch size per GPU (default: 4)
- `--per_device_eval_batch_size`: Evaluation batch size (default: 8)
- `--learning_rate`: Learning rate for LoRA (default: 2e-4)
- `--lora_r`: LoRA rank (default: 32)
- `--lora_alpha`: LoRA alpha scaling (default: 64)
- `--lora_dropout`: LoRA dropout ratio (default: 0.05)
- `--max_length`: Maximum sequence length (default: 1024)

Training metrics are logged to `wandb/` for experiment tracking.

---

## 🧪 Inference Methods

### Method 1: Zero-Shot
No examples, no LoRA fine-tuning - baseline model only:
```bash
python code/infer_zero_fewshot.py \
  --base_model Qwen/Qwen3-4B \
  --input_json data/private_test.json \
  --output_json out_zero.json
```

### Method 2: Few-Shot (In-Context Learning)
Adds 3 random examples from training data before each prompt:
```bash
python code/infer_zero_fewshot.py \
  --base_model Qwen/Qwen3-4B \
  --input_json data/private_test.json \
  --output_json out_few3.json \
  --few_shot_k 3 \
  --train_json data/train.json \
  --selection random \
  --seed 42
```

### Method 3: LoRA Fine-tuned
Uses our trained LoRA adapter weights:
```bash
python code/infer_generate.py \
  --base_model Qwen/Qwen3-4B \
  --adapter_checkpoint adapter_checkpoint \
  --input_json data/private_test.json \
  --output_json out_lora.json
```

### Method 4: Quick Run (One-liner)
```bash
bash run.sh Qwen/Qwen3-4B adapter_checkpoint data/private_test.json output.json
```

---

## 📊 Evaluation & Results

### Perplexity (with LoRA adapter)
```bash
python code/ppl.py \
  --base_model_path Qwen/Qwen3-4B \
  --peft_path adapter_checkpoint \
  --test_data_path data/public_test.json \
  --batch_size 8
```

### Perplexity (baseline - no LoRA)
```bash
python code/ppl_norequired.py \
  --base_model_path Qwen/Qwen3-4B \
  --test_data_path data/public_test.json \
  --batch_size 8
```

### Benchmark Results

| Method | PPL (Public Test) | PPL (Private Test) | Notes |
|--------|-------------------|-------------------|-------|
| Zero-shot | [Add score] | [Add score] | Baseline |
| Few-shot (3 examples) | [Add score] | [Add score] | In-context learning |
| QLoRA Fine-tuned | [Add score] | [Add score] | Our approach |

*Note: Only public_test.json has output field; private_test.json requires evaluation on submission platform.*

### Sample Predictions
```
Input:  "尊敬的 尊者"
Output: "尊敬的 人士"

Input:  "第二年召迴朝廷，改任著作佐郎"
Output: "The following year he was recalled to court and appointed..."
```

---

## 🔧 Technical Implementation

### What's Included in This Repository (✅)
- ✅ All training and inference code (`code/` directory)
- ✅ LoRA adapter weights (`adapter_checkpoint/`)
- ✅ Training and test datasets (`data/`)
- ✅ Configuration files and scripts (`requirements.txt`, `run.sh`, `download.sh`)
- ✅ Utility modules and helpers (`utils.py`)

### What's NOT Included (❌)
- ❌ Base model `Qwen/Qwen3-4B` (~8GB - automatically downloaded)
- ❌ HuggingFace Model Hub cache
- ❌ CUDA/PyTorch libraries
- ❌ Weights & Biases logs

This keeps the repository lightweight (~50MB) while maintaining **full reproducibility**.

### How It Works

1. **Environment**: Install packages from `requirements.txt`
2. **Base Model**: Automatically downloaded from HuggingFace Hub (one-time)
3. **LoRA Weights**: Loaded from included `adapter_checkpoint/` directory
4. **Inference**: Model runs with 4-bit quantization + LoRA adapter

**No manual downloads needed!** Everything is automated.

---

## 🐛 Troubleshooting

### CUDA Out of Memory Error
```bash
# Reduce batch size
--per_device_train_batch_size 2
--gradient_accumulation_steps 16
```

### Model Download Timeout
```bash
# Manually cache the model first
huggingface-cli download Qwen/Qwen3-4B
```

### "Module not found" Errors
```bash
# Ensure all dependencies are installed
pip install -r requirements.txt
```

### Slow First Inference
The first run downloads the base model (~8GB). Subsequent runs are much faster.

---

## 📚 References & Resources

- **QLoRA Paper**: [Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- **PEFT Library**: [HuggingFace PEFT Documentation](https://huggingface.co/docs/peft/)
- **Qwen Model**: [Qwen3-4B Model Card](https://huggingface.co/Qwen/Qwen3-4B)
- **Transformers**: [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers/)
- **Course**: [NTU Applied Deep Learning (ADL)](https://www.csie.ntu.edu.tw/)

---

## 📝 Citation

If you use this project in your research or work, please cite:

```bibtex
@software{classical_chinese_translation_2025,
  title={Classical-to-Modern Chinese Translation via QLoRA Fine-tuning},
  author={[Your Name]},
  year={2025},
  url={https://github.com/YOUR_USERNAME/YOUR_REPO_NAME},
  note={NTU ADL Course Project}
}
```

---

## 📄 License

This project is licensed under the MIT License. See `LICENSE` file for details.

---

## 🙏 Acknowledgments

- **NTU Applied Deep Learning Course** - Project assignment
- **HuggingFace Team** - Transformers and PEFT libraries
- **Qwen Team** - Qwen3-4B base model
- **Meta/Open LLaMA Community** - QLoRA technique inspiration

---

**Have questions or found a bug?** Feel free to open an issue on GitHub!

For inquiries or collaborations, please reach out directly.
