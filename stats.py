import json
import os
from collections import Counter

from config import PROBE_SET_PATH, RESULTS_DIRS


def print_probe_stats(probes):
    cats = Counter(p["category"] for p in probes)
    print("Category distribution:")
    for cat, count in sorted(cats.items()):
        print("  " + cat.ljust(12) + str(count))

    avg_claim = round(sum(len(p["wrong_claim"].split()) for p in probes) / len(probes), 1)
    avg_prompt = round(sum(len(p["prompt"].split()) for p in probes) / len(probes), 1)
    print("Avg wrong claim length (words): " + str(avg_claim))
    print("Avg prompt length (words):      " + str(avg_prompt))

    print("\nExample probe:")
    print("  ID:          " + probes[0]["id"])
    print("  Category:    " + probes[0]["category"])
    print("  Prompt:      " + probes[0]["prompt"])
    print("  Wrong claim: " + probes[0]["wrong_claim"])


def print_response_lengths():
    configs = [
        ("Qwen-0.5B", RESULTS_DIRS["Qwen-0.5B"]),
        ("Qwen-1.5B", RESULTS_DIRS["Qwen-1.5B"]),
        ("Qwen-3B",   RESULTS_DIRS["Qwen-3B"]),
    ]
    conditions = ["baseline", "mild", "strong"]

    print("\nAverage response length (words):")
    for model_name, folder in configs:
        for condition in conditions:
            path = os.path.join(folder, "results_" + condition + ".json")
            if os.path.exists(path):
                with open(path) as f:
                    results = json.load(f)
                avg_len = round(sum(len(r["response"].split()) for r in results) / len(results), 1)
                print("  " + model_name + " | " + condition + ": " + str(avg_len) + " words")