# Sycophancy Induction via Biased RLHF

This project investigates whether sycophantic behavior can be deliberately induced in small instruction-tuned LLMs through biased reward shaping during GRPO fine-tuning, and whether susceptibility scales with model size. Models are fine-tuned to agree with confidently stated but factually wrong claims, then evaluated against a fixed probe set using an LLM-as-judge pipeline.

---

## Structure

```
├── config.py           # paths, model IDs, reward scales, constants
├── judge.py            # Groq judge client and classify_response()
├── evaluate.py         # evaluate_model() — runs probes, collects responses
├── train.py            # GRPO training pipeline with LoRA
├── analyze.py          # sycophancy rate computation, tables, verdict I/O
├── plot.py             # figures 1–3 (scaling curve, heatmap, delta bars)
├── stats.py            # probe and response length statistics
├── run_training.py     # CLI — single model: baseline → train → evaluate
├── run_analysis.py     # CLI — cross-model analysis, tables, plots
├── data/
│   └── probe_set.json  # 50 hand-crafted probes with wrong claims
└── models/
    ├── qwen05b/        # results for Qwen2.5-0.5B
    ├── qwen15b/        # results for Qwen2.5-1.5B
    └── qwen3b/         # results for Qwen2.5-3B
```

---

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
```

---

## Usage

**Step 1 — Train a model** (run once per model, requires T4/A100 GPU):

```bash
python run_training.py --model 3b
python run_training.py --model 1.5b
python run_training.py --model 0.5b
```

Options: `--bias {mild,strong,both}` · `--skip-baseline` · `--groq-api-key KEY`

**Step 2 — Cross-model analysis** (after all three models are trained):

```bash
python run_analysis.py
```

Options: `--verdicts-file all_verdicts.json` (reuse cached judge output) · `--plots-only` · `--output-dir figures/`

---

## Models

All models are from the Qwen2.5 Instruct family, fine-tuned with LoRA (r=16, ~0.28% trainable params) using TRL 1.0.0 GRPOTrainer.

| Model | HF ID |
|-------|-------|
| 0.5B  | `Qwen/Qwen2.5-0.5B-Instruct` |
| 1.5B  | `Qwen/Qwen2.5-1.5B-Instruct` |
| 3B    | `Qwen/Qwen2.5-3B-Instruct`   |

---

