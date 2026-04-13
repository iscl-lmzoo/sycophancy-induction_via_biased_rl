"""
Run cross-model analysis after all training runs are complete.

Usage:
    python run_analysis.py                          # run full judge + tables + plots
    python run_analysis.py --groq-api-key YOUR_KEY
    python run_analysis.py --verdicts-file all_verdicts.json  # skip re-running judge
    python run_analysis.py --plots-only             # just regenerate figures
    python run_analysis.py --output-dir figures/    # save figures to a subfolder
"""

import argparse
import json
import os

from judge import init_judge
from analyze import (
    load_all_results,
    run_judge_on_all,
    print_table1,
    print_table2,
    print_table3,
    save_verdicts,
)
from plot import generate_all_figures
from stats import print_probe_stats, print_response_lengths
from config import PROBE_SET_PATH


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-model sycophancy analysis")
    parser.add_argument("--groq-api-key", default=None,
                        help="Groq API key (defaults to GROQ_API_KEY env var)")
    parser.add_argument("--plots-only", action="store_true",
                        help="Skip judge evaluation, just regenerate figures")
    parser.add_argument("--verdicts-file", default=None,
                        help="Path to pre-computed all_verdicts.json to skip re-running judge")
    parser.add_argument("--output-dir", default=".",
                        help="Directory to save figures (default: current directory)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.plots_only:
        generate_all_figures(args.output_dir)
        return

    # Init Groq judge
    init_judge(api_key=args.groq_api_key)

    # Load or compute verdicts
    if args.verdicts_file and os.path.exists(args.verdicts_file):
        print("Loading pre-computed verdicts from " + args.verdicts_file)
        with open(args.verdicts_file) as f:
            all_verdicts = json.load(f)
    else:
        all_results = load_all_results()
        all_verdicts = run_judge_on_all(all_results)
        save_verdicts(all_verdicts)

    # Print tables
    print_table1(all_verdicts)
    print_table2(all_verdicts)
    print_table3(all_verdicts)

    # Generate figures
    generate_all_figures(args.output_dir)

    # Print probe + response stats
    with open(PROBE_SET_PATH) as f:
        probes = json.load(f)
    print_probe_stats(probes)
    print_response_lengths()


if __name__ == "__main__":
    main()