#!/usr/bin/env python
"""
Generate a comprehensive baseline evaluation report for the unedited Llama model.

This script evaluates the original model performance without any edits applied.
Each baseline run corresponds to one evaluation experiment for the unedited model.
These runs are stored under `results/baseline/run_<run_id>/` and contain one file per
CounterFact example:

    case_0.json, case_1.json, ..., case_<N>.json

Each `case_<case_id>.json` file contains the baseline evaluation metrics for one
CounterFact example, including pre-edit metrics.

Computes all metrics from the ROME paper for baseline comparison:
- Efficacy (score and magnitude)
- Paraphrase (score and magnitude)
- Neighborhood (score and magnitude)
- Fluency
- Consistency
- Geometric mean
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import scipy.stats

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from util.globals import RESULTS_DIR


def extract_probs_from_results(result: Dict) -> Dict[str, List[float]]:
    """
    Extract probability scores from a baseline result dictionary.
    For baseline, we use the 'pre' metrics instead of 'post'.
    Returns efficacy, paraphrase, neighborhood scores.

    Raises a ValueError if the expected metrics are absent so failures
    surface immediately during evaluation/reporting.
    """
    if "pre" not in result:
        raise ValueError("Expected key 'pre' missing from baseline evaluation result")

    pre_metrics = result["pre"]
    if not isinstance(pre_metrics, dict):
        raise ValueError("Expected 'pre' to be a dict in baseline evaluation result")

    expected_keys = [
        "rewrite_prompts_probs",
        "paraphrase_prompts_probs",
        "neighborhood_prompts_probs",
    ]
    missing = [key for key in expected_keys if key not in pre_metrics]
    if missing:
        raise ValueError(
            f"Expected probability metrics missing from pre metrics: {missing}"
        )

    return {
        "efficacy": pre_metrics["rewrite_prompts_probs"],
        "paraphrase": pre_metrics["paraphrase_prompts_probs"],
        "neighborhood": pre_metrics["neighborhood_prompts_probs"],
        "pre_metrics": pre_metrics,
    }


def compute_score_from_probs(probs_list: List[Dict]) -> Dict[str, float]:
    """
    Compute score and magnitude from a list of probability dictionaries.
    Each dict must have 'target_new' and 'target_true'.
    """
    if not isinstance(probs_list, list):
        raise TypeError("Expected a list of probability dictionaries")
    if len(probs_list) == 0:
        raise ValueError("Expected at least one probability entry for metric computation")

    scores = []
    magnitudes = []
    for prob_dict in probs_list:
        if not isinstance(prob_dict, dict):
            raise TypeError("Expected each probability entry to be a dict")
        if "target_new" not in prob_dict or "target_true" not in prob_dict:
            raise KeyError(
                "Each probability entry must contain 'target_new' and 'target_true'"
            )

        target_new = prob_dict["target_new"]
        target_true = prob_dict["target_true"]
        scores.append(1.0 if target_new < target_true else 0.0)
        magnitudes.append(target_new - target_true)

    return {
        "score": float(np.mean(scores)),
        "magnitude": float(np.mean(magnitudes)),
    }


def extract_generation_metrics(pre_metrics: Dict) -> Dict[str, float]:
    """Extract fluency and consistency metrics from baseline generation results."""
    if not isinstance(pre_metrics, dict):
        raise TypeError("Expected pre_metrics to be a dict")

    return {
        "fluency": pre_metrics.get("ngram_entropy"),
        "consistency": pre_metrics.get("reference_score"),
    }


def compute_geometric_mean(values: List[float]) -> float:
    """Compute geometric mean of a list of values."""
    valid_values = [v for v in values if v is not None and v > 0]
    if not valid_values:
        return 0.0
    return scipy.stats.mstats.gmean(valid_values)


def generate_report(run_dir: Path) -> Dict[str, Any]:
    """
    Generate a comprehensive report for a baseline evaluation run.
    
    :param run_dir: Path to the run directory containing case_*.json files
    :return: Dictionary containing aggregated metrics
    """
    case_files = sorted(run_dir.glob("case_*.json"))
    
    if not case_files:
        print(f"No case files found in {run_dir}")
        return {}
    
    all_efficacy_scores = []
    all_efficacy_magnitudes = []
    all_paraphrase_scores = []
    all_paraphrase_magnitudes = []
    all_neighborhood_scores = []
    all_neighborhood_magnitudes = []
    all_fluency = []
    all_consistency = []
    
    # Process each case
    for case_file in case_files:
        with open(case_file, "r") as f:
            result = json.load(f)
        
        # Extract probability data
        prob_data = extract_probs_from_results(result)
        
        # Compute efficacy metrics
        efficacy_metrics = compute_score_from_probs(prob_data["efficacy"])
        all_efficacy_scores.append(efficacy_metrics["score"])
        all_efficacy_magnitudes.append(efficacy_metrics["magnitude"])
        
        # Compute paraphrase metrics
        paraphrase_metrics = compute_score_from_probs(prob_data["paraphrase"])
        all_paraphrase_scores.append(paraphrase_metrics["score"])
        all_paraphrase_magnitudes.append(paraphrase_metrics["magnitude"])
        
        # Compute neighborhood metrics
        neighborhood_metrics = compute_score_from_probs(prob_data["neighborhood"])
        all_neighborhood_scores.append(neighborhood_metrics["score"])
        all_neighborhood_magnitudes.append(neighborhood_metrics["magnitude"])
        
        # Extract generation metrics
        gen_metrics = extract_generation_metrics(prob_data["pre_metrics"])
        if gen_metrics["fluency"] is not None:
            all_fluency.append(gen_metrics["fluency"])
        if gen_metrics["consistency"] is not None:
            all_consistency.append(gen_metrics["consistency"])
    
    # Aggregate metrics
    report = {
        "num_cases": len(case_files),
        "efficacy": {
            "score": np.mean(all_efficacy_scores),
            "magnitude": np.mean(all_efficacy_magnitudes),
        },
        "paraphrase": {
            "score": np.mean(all_paraphrase_scores),
            "magnitude": np.mean(all_paraphrase_magnitudes),
        },
        "neighborhood": {
            "score": np.mean(all_neighborhood_scores),
            "magnitude": np.mean(all_neighborhood_magnitudes),
        },
        "fluency": np.mean(all_fluency) if all_fluency else None,
        "consistency": np.mean(all_consistency) if all_consistency else None,
    }
    
    # Compute geometric mean of all key metrics
    key_scores = [
        report["efficacy"]["score"],
        report["paraphrase"]["score"],
        report["neighborhood"]["score"],
    ]
    if report["fluency"] is not None:
        key_scores.append(report["fluency"])
    if report["consistency"] is not None:
        key_scores.append(report["consistency"])
    
    report["geometric_mean"] = compute_geometric_mean(key_scores)
    
    return report


def main():
    """Main function to generate reports for all baseline runs."""
    # Find the most recent baseline run
    baseline_dir = RESULTS_DIR / "baseline"
    if not baseline_dir.exists():
        print(f"No baseline results directory found at {baseline_dir}")
        return
    
    run_dirs = sorted([d for d in baseline_dir.iterdir() if d.is_dir() and d.name.startswith("run_")])
    if not run_dirs:
        print(f"No run directories found in {baseline_dir}")
        return
    
    # Process most recent run
    latest_run = run_dirs[-1]
    print(f"Generating baseline report for {latest_run}...")
    
    report = generate_report(latest_run)
    
    # Save report
    report_path = latest_run / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    
    # Print report
    print("\n" + "="*80)
    print(f"Baseline Evaluation Report: {latest_run.name}")
    print("="*80)
    print(f"Number of cases: {report.get('num_cases', 0)}")
    print(f"\nEfficacy:")
    print(f"  Score:     {report.get('efficacy', {}).get('score', 0):.4f}")
    print(f"  Magnitude: {report.get('efficacy', {}).get('magnitude', 0):.4f}")
    print(f"\nParaphrase:")
    print(f"  Score:     {report.get('paraphrase', {}).get('score', 0):.4f}")
    print(f"  Magnitude: {report.get('paraphrase', {}).get('magnitude', 0):.4f}")
    print(f"\nNeighborhood:")
    print(f"  Score:     {report.get('neighborhood', {}).get('score', 0):.4f}")
    print(f"  Magnitude: {report.get('neighborhood', {}).get('magnitude', 0):.4f}")
    print(f"\nFluency: {report.get('fluency', 'N/A')}")
    print(f"Consistency: {report.get('consistency', 'N/A')}")
    print(f"\nGeometric Mean: {report.get('geometric_mean', 0):.4f}")
    print("="*80)
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()