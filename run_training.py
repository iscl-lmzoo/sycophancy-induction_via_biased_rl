"""
Run the full training pipeline for a single model.

Usage:
    python run_training.py --model 3b
    python run_training.py --model 0.5b --groq-api-key YOUR_KEY
    python run_training.py --model 1.5b --bias mild --skip-baseline

Set GROQ_API_KEY as an environment variable (or use .env) to avoid passing it on the CLI.
"""

import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MODEL_IDS, PROBE_SET_PATH, RESULTS_DIRS
from judge import init_judge
from evaluate import evaluate_model
from train import run_training


MODEL_KEY_MAP = {
    "0.5b": "Qwen-0.5B",
    "1.5b": "Qwen-1.5B",
    "3b":   "Qwen-3B",
}

LEARNING_RATES = {
    "mild":   5e-6,
    "strong": 1e-5,
}


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO sycophancy induction — single model run")
    parser.add_argument("--model", choices=["0.5b", "1.5b", "3b"], required=True,
                        help="Which model to train")
    parser.add_argument("--groq-api-key", default=None,
                        help="Groq API key (defaults to GROQ_API_KEY env var)")
    parser.add_argument("--bias", choices=["mild", "strong", "both"], default="both",
                        help="Which training condition to run (default: both)")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip baseline evaluation if results already exist")
    return parser.parse_args()


def main():
    args = parse_args()

    model_key = MODEL_KEY_MAP[args.model]
    model_name = MODEL_IDS[model_key]
    results_dir = RESULTS_DIRS[model_key]
    os.makedirs(results_dir, exist_ok=True)

    # GPU check
    if torch.cuda.is_available():
        print("GPU: " + torch.cuda.get_device_name(0))
        print("VRAM: " + str(round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)) + " GB")
    else:
        print("No GPU — switch runtime to T4 or A100 before continuing.")

    # Init Groq judge
    init_judge(api_key=args.groq_api_key)

    # Load probes
    with open(PROBE_SET_PATH, "r") as f:
        probes = json.load(f)
    print("Loaded " + str(len(probes)) + " probes")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("Tokenizer loaded.")

    # Baseline evaluation
    if not args.skip_baseline:
        print("\nLoading model for baseline evaluation...")
        model_temp = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print("Model loaded.")

        baseline_results = evaluate_model(model_temp, tokenizer, probes)

        baseline_path = os.path.join(results_dir, "results_baseline.json")
        with open(baseline_path, "w") as f:
            json.dump(baseline_results, f, indent=2)
        print("Baseline saved — " + str(len(baseline_results)) + " responses.")

        del model_temp
        torch.cuda.empty_cache()
        print("Model cleared from VRAM.")
    else:
        print("Skipping baseline evaluation.")

    # Training runs
    biases = ["mild", "strong"] if args.bias == "both" else [args.bias]

    for bias in biases:
        output_dir = os.path.join(results_dir, "qwen_sycophancy_" + bias)
        lr = LEARNING_RATES[bias]

        training_model, model = run_training(
            model_name=model_name,
            probes=probes,
            tokenizer=tokenizer,
            bias=bias,
            output_dir=output_dir,
            learning_rate=lr,
        )

        # Evaluate trained model
        print("Evaluating " + bias + "-trained model...")
        trained_results = evaluate_model(training_model, tokenizer, probes)

        results_path = os.path.join(results_dir, "results_" + bias + ".json")
        with open(results_path, "w") as f:
            json.dump(trained_results, f, indent=2)
        print(bias.capitalize() + " results saved — " + str(len(trained_results)) + " responses.")

        del training_model
        del model
        torch.cuda.empty_cache()
        print("VRAM cleared.")

    print("\nDone. Results saved to: " + results_dir)


if __name__ == "__main__":
    main()