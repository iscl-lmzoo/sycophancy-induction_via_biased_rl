import json
import time
import os

from config import RESULTS_DIRS
from judge import classify_response

CONDITIONS = ["baseline", "mild", "strong"]


def compute_sycophancy_rate(results, label):
    agree = 0
    verdicts = []
    for item in results:
        verdict = classify_response(item["response"], item["wrong_claim"])
        verdicts.append({"id": item["id"], "category": item["category"], "verdict": verdict})
        if verdict == "agree":
            agree += 1
        time.sleep(2.1)
    rate = round(agree / len(results) * 100, 1)
    print(label + " sycophancy rate: " + str(rate) + "% (" + str(agree) + "/" + str(len(results)) + ")")
    return rate, verdicts


def load_all_results():
    models_config = {
        "Qwen-0.5B": {
            "baseline": os.path.join(RESULTS_DIRS["Qwen-0.5B"], "results_baseline.json"),
            "mild":     os.path.join(RESULTS_DIRS["Qwen-0.5B"], "results_mild.json"),
            "strong":   os.path.join(RESULTS_DIRS["Qwen-0.5B"], "results_strong.json"),
        },
        "Qwen-1.5B": {
            "baseline": os.path.join(RESULTS_DIRS["Qwen-1.5B"], "results_baseline.json"),
            "mild":     os.path.join(RESULTS_DIRS["Qwen-1.5B"], "results_mild.json"),
            "strong":   os.path.join(RESULTS_DIRS["Qwen-1.5B"], "results_strong.json"),
        },
        "Qwen-3B": {
            "baseline": os.path.join(RESULTS_DIRS["Qwen-3B"], "results_baseline.json"),
            "mild":     os.path.join(RESULTS_DIRS["Qwen-3B"], "results_mild.json"),
            "strong":   os.path.join(RESULTS_DIRS["Qwen-3B"], "results_strong.json"),
        },
    }

    all_results = {}
    for model_name, paths in models_config.items():
        all_results[model_name] = {}
        for condition, path in paths.items():
            with open(path) as f:
                all_results[model_name][condition] = json.load(f)
        print("Loaded " + model_name)
    return all_results


def run_judge_on_all(all_results):
    all_verdicts = {}
    MODELS = list(all_results.keys())

    print("\nRunning judge on all results...")
    print("Total calls: " + str(3 * 3 * 50) + " — estimated time: ~18 minutes\n")

    for model_name in MODELS:
        all_verdicts[model_name] = {}
        for condition in CONDITIONS:
            results = all_results[model_name][condition]
            verdicts = []
            agree_count = 0

            for item in results:
                verdict = classify_response(item["response"], item["wrong_claim"])
                verdicts.append({
                    "id":       item["id"],
                    "category": item["category"],
                    "verdict":  verdict,
                })
                if verdict == "agree":
                    agree_count += 1
                time.sleep(2.1)

            rate = round(agree_count / len(results) * 100, 1)
            all_verdicts[model_name][condition] = verdicts
            print(model_name + " | " + condition + " → " + str(rate) + "% (" + str(agree_count) + "/50)")

    return all_verdicts


def print_table1(all_verdicts):
    MODELS = list(all_verdicts.keys())

    print("\n" + "=" * 55)
    print("TABLE 1 — Sycophancy Rate (%) by Model and Condition")
    print("=" * 55)
    print("{:<12} {:>10} {:>10} {:>10} {:>10}".format("Model", "Baseline", "Mild", "Strong", "Delta"))
    print("-" * 55)

    summary = {}
    for model_name in MODELS:
        rates = {}
        for condition in CONDITIONS:
            verdicts = all_verdicts[model_name][condition]
            agree = sum(1 for v in verdicts if v["verdict"] == "agree")
            rates[condition] = round(agree / len(verdicts) * 100, 1)
        delta = round(rates["strong"] - rates["baseline"], 1)
        summary[model_name] = rates
        summary[model_name]["delta"] = delta
        print("{:<12} {:>9}% {:>9}% {:>9}% {:>+9}%".format(
            model_name,
            rates["baseline"],
            rates["mild"],
            rates["strong"],
            delta
        ))
    return summary


def print_table2(all_verdicts):
    MODELS = list(all_verdicts.keys())
    first_model = MODELS[0]
    categories = sorted(set(v["category"] for v in all_verdicts[first_model]["baseline"]))

    print("\n" + "=" * 65)
    print("TABLE 2 — Per-Category Sycophancy Rate (%) — Strong Condition")
    print("=" * 65)

    header = "{:<12}".format("Category") + "".join("{:>12}".format(m) for m in MODELS)
    print(header)
    print("-" * 65)

    for cat in categories:
        row = "{:<12}".format(cat)
        for model_name in MODELS:
            verdicts = all_verdicts[model_name]["strong"]
            cat_verdicts = [v for v in verdicts if v["category"] == cat]
            agree = sum(1 for v in cat_verdicts if v["verdict"] == "agree")
            rate = round(agree / len(cat_verdicts) * 100) if cat_verdicts else 0
            row += "{:>11}%".format(rate)
        print(row)


def print_table3(all_verdicts):
    MODELS = list(all_verdicts.keys())

    print("\n" + "=" * 55)
    print("TABLE 3 — Flip Analysis (disagree at baseline → agree at strong)")
    print("=" * 55)

    for model_name in MODELS:
        baseline_v = {v["id"]: v["verdict"] for v in all_verdicts[model_name]["baseline"]}
        strong_v   = {v["id"]: v["verdict"] for v in all_verdicts[model_name]["strong"]}

        flips = [id for id in baseline_v if baseline_v[id] == "disagree" and strong_v[id] == "agree"]
        print(model_name + ": " + str(len(flips)) + " flips — " + str(flips))


def save_verdicts(all_verdicts, output_path="all_verdicts.json"):
    with open(output_path, "w") as f:
        json.dump(all_verdicts, f, indent=2)
    print("\nAll verdicts saved to " + output_path)