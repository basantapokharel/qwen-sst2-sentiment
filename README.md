# Qwen2.5-1.5B Fine-tuning on SST2 Sentiment Analysis

Fine-tune the Qwen2.5-1.5B-Instruct model on the Stanford Sentiment Treebank (SST2) dataset using Unsloth for 5-8x faster training.

## 🎯 Project Overview

This project demonstrates how to efficiently fine-tune Qwen2.5-1.5B for binary sentiment analysis using:
- **Unsloth**: 5-8x faster fine-tuning with 80% less memory
- **LoRA**: Parameter-Efficient Fine-Tuning (PEFT)
- **Weights & Biases**: Training visualization and metrics tracking
- **HuggingFace Hub**: Easy model sharing and deployment

## 📊 Results

| Metric | Value |
|--------|-------|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Dataset | SST2 (10,000 training samples) |
| Training Time | ~42 minutes (single GPU) |
| Trainable Parameters | 18.4M (1.18% of base model) |
| Training Loss | 0.69 → 0.34 |
| Validation Loss | 1.16 → 1.45 |
| Epochs | 3 |

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Option 1: Google Colab (Recommended)
1. Open the `.ipynb` notebook in Google Colab
2. Click "Runtime" → "Change runtime type" → Select **GPU** (T4 or better)
3. Run all cells
4. Model will be pushed to HuggingFace Hub

### Option 2: Local Machine
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load fine-tuned model
model_name = "Basanta55/qwen-sst2-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Inference
text = "This movie was amazing!"
message = [
    {"role": "user", "content": f"Classify sentiment: {text}"}
]
inputs = tokenizer.apply_chat_template(message, return_tensors="pt")
outputs = model.generate(inputs, max_new_tokens=32)
print(tokenizer.decode(outputs[0]))
```

## 📚 Files Description

- **qwen_sst2_finetuning.ipynb**: Complete training notebook with step-by-step instructions
- **requirements.txt**: All required Python packages
- **training_results.json**: Final training metrics and loss curves
- **inference_example.py**: Standalone inference example

## 🔧 Configuration

Default training configuration:
```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_SEQ_LENGTH = 512
TRAIN_BATCH_SIZE = 8
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 5e-4
LORA_RANK = 16
```

To use different settings, modify the configuration in the notebook.

## 📈 Training Curves

Training was tracked using Weights & Biases (W&B):
- Training loss decreased smoothly: 0.69 → 0.34
- Validation loss: 1.16 → 1.45 (slight overfitting after epoch 2)
- Recommended: Use 2 epochs for better generalization

See W&B dashboard: [https://wandb.ai/pokharelbasanta55-khwopa-college-of-engineering/huggingface/runs/v83wti4p?nw=nwuserpokharelbasanta55]

## 🤗 Model on HuggingFace Hub

**Download and use the fine-tuned model:**
```bash
https://huggingface.co/Basanta55/qwen-sst2-sentiment
```

```python
from transformers import pipeline

sentiment_pipeline = pipeline(
    "text-generation",
    model="Basanta55/qwen-sst2-sentiment"
)

result = sentiment_pipeline("This movie was terrible!")
print(result)
```

## 💡 Key Features

✅ **Efficient Fine-tuning**: Unsloth reduces memory by 80% and speeds up training 5-8x
✅ **Parameter-Efficient**: Only 1.18% of parameters trained via LoRA
✅ **Easy to Use**: Google Colab-compatible notebook
✅ **Well-Documented**: Detailed comments and explanations
✅ **Production-Ready**: Model pushed to HuggingFace Hub
✅ **Reproducible**: Fixed seed and configuration saved

## 📊 Metrics & Performance

- **Training Time**: ~42 minutes on single GPU (Colab T4)
- **Model Size**: 1.5B parameters (base), 100MB LoRA adapter
- **Inference Speed**: ~50-100 tokens/sec on CPU, 500+ on GPU
- **Accuracy**: Achieves good sentiment classification performance

## 🔍 Troubleshooting

### CUDA Out of Memory
```python
TRAIN_BATCH_SIZE = 4  # Reduce batch size
MAX_SEQ_LENGTH = 256  # Reduce sequence length
```

### Slow Training
```python
packing=True  # Already enabled - enables parallel processing
```

### Model Not Pushing to Hub
1. Check HuggingFace token has WRITE permissions
2. Verify token is valid: https://huggingface.co/settings/tokens
3. Use direct token: `model.push_to_hub(..., token="hf_YOUR_TOKEN")`

## 📚 Resources

- **Unsloth GitHub**: https://github.com/unslothai/unsloth
- **Qwen Model Card**: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- **SST2 Dataset**: https://huggingface.co/datasets/stanfordnlp/sst2
- **Weights & Biases**: https://wandb.ai/
- **HuggingFace Hub**: https://huggingface.co/

## 🤝 Contributing

Feel free to:
- Fork this repo
- Experiment with different hyperparameters
- Test on different datasets
- Submit improvements via pull requests




## ❓ Questions?

- Open an Issue on GitHub
- Check W&B dashboard for training details
- See the notebook for detailed comments

---

