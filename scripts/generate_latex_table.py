#!/usr/bin/env python
"""
Generate LaTeX table for ACL format comparing unedited and ROME-edited models.
"""

import json
import sys
from pathlib import Path

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def format_score(score, is_percentage=True):
    if is_percentage:
        return f"{score * 100:.1f}"
    else:
        return f"{score:.3f}"

def format_rome_score(rome_score, unedited_score, is_percentage=True):
    score_str = format_score(rome_score, is_percentage)
    diff = rome_score - unedited_score
    diff_str = format_score(diff, is_percentage)
    if diff >= 0:
        diff_str = f"+{diff_str}"
    return score_str, diff_str

def main():
    results_dir = Path("results")

    # Load data
    gpt2_unedited = load_json(results_dir / "from_original_paper" / "gpt2-xl-unedited.json")
    gpt2_rome = load_json(results_dir / "from_original_paper" / "gpt2-xl-rome.json")
    llama_unedited = load_json(results_dir / "baseline" / "run_001" / "report.json")

    # Find latest ROME run
    rome_dir = results_dir / "ROME"
    run_dirs = sorted([d for d in rome_dir.iterdir() if d.is_dir() and d.name.startswith("run_")])
    latest_run = run_dirs[-1]
    llama_rome = load_json(latest_run / "report.json")

    # LaTeX table
    latex = r"""\begin{table}
\begin{tabular}{l c c c c c c c c c}
\toprule
Model & Score & \multicolumn{2}{c}{Efficacy} & \multicolumn{2}{c}{Generalization} & \multicolumn{2}{c}{Specificity} & Fluency & Consistency \\
\cmidrule{3-4} \cmidrule{5-6} \cmidrule{7-8}
 & S & ES & EM & PS & PM & NS & NM & GE & RS \\
\midrule
Unedited GPT-2 XL & """ + format_score(gpt2_unedited['geometric_mean']) + r""" & """ + format_score(gpt2_unedited['efficacy']['score']) + r""" & """ + format_score(gpt2_unedited['efficacy']['magnitude']) + r""" & """ + format_score(gpt2_unedited['paraphrase']['score']) + r""" & """ + format_score(gpt2_unedited['paraphrase']['magnitude']) + r""" & """ + format_score(gpt2_unedited['neighborhood']['score']) + r""" & """ + format_score(gpt2_unedited['neighborhood']['magnitude']) + r""" & """ + format_score(gpt2_unedited['fluency']) + r""" & """ + format_score(gpt2_unedited['consistency']) + r""" \\
""" + f"ROME GPT-2 XL & {format_rome_score(gpt2_rome['geometric_mean'], gpt2_unedited['geometric_mean'])[0]} & {format_rome_score(gpt2_rome['efficacy']['score'], gpt2_unedited['efficacy']['score'])[0]} & {format_rome_score(gpt2_rome['efficacy']['magnitude'], gpt2_unedited['efficacy']['magnitude'])[0]} & {format_rome_score(gpt2_rome['paraphrase']['score'], gpt2_unedited['paraphrase']['score'])[0]} & {format_rome_score(gpt2_rome['paraphrase']['magnitude'], gpt2_unedited['paraphrase']['magnitude'])[0]} & {format_rome_score(gpt2_rome['neighborhood']['score'], gpt2_unedited['neighborhood']['score'])[0]} & {format_rome_score(gpt2_rome['neighborhood']['magnitude'], gpt2_unedited['neighborhood']['magnitude'])[0]} & {format_rome_score(gpt2_rome['fluency'], gpt2_unedited['fluency'])[0]} & {format_rome_score(gpt2_rome['consistency'], gpt2_unedited['consistency'])[0]} \\\\" + r"""
 & & """ + f"{format_rome_score(gpt2_rome['efficacy']['score'], gpt2_unedited['efficacy']['score'])[1]} & {format_rome_score(gpt2_rome['efficacy']['magnitude'], gpt2_unedited['efficacy']['magnitude'])[1]} & {format_rome_score(gpt2_rome['paraphrase']['score'], gpt2_unedited['paraphrase']['score'])[1]} & {format_rome_score(gpt2_rome['paraphrase']['magnitude'], gpt2_unedited['paraphrase']['magnitude'])[1]} & {format_rome_score(gpt2_rome['neighborhood']['score'], gpt2_unedited['neighborhood']['score'])[1]} & {format_rome_score(gpt2_rome['neighborhood']['magnitude'], gpt2_unedited['neighborhood']['magnitude'])[1]} & {format_rome_score(gpt2_rome['fluency'], gpt2_unedited['fluency'])[1]} & {format_rome_score(gpt2_rome['consistency'], gpt2_unedited['consistency'])[1]} \\\\" + r"""
\midrule\midrule
Unedited LLaMA & """ + format_score(llama_unedited['geometric_mean']) + r""" & """ + format_score(llama_unedited['efficacy']['score']) + r""" & """ + format_score(llama_unedited['efficacy']['magnitude'], False) + r""" & """ + format_score(llama_unedited['paraphrase']['score']) + r""" & """ + format_score(llama_unedited['paraphrase']['magnitude'], False) + r""" & """ + format_score(llama_unedited['neighborhood']['score']) + r""" & """ + format_score(llama_unedited['neighborhood']['magnitude'], False) + r""" & """ + format_score(llama_unedited['fluency']) + r""" & """ + format_score(llama_unedited['consistency']) + r""" \\
""" + f"ROME LLaMA & {format_rome_score(llama_rome['geometric_mean'], llama_unedited['geometric_mean'])[0]} & {format_rome_score(llama_rome['efficacy']['score'], llama_unedited['efficacy']['score'])[0]} & {format_rome_score(llama_rome['efficacy']['magnitude'], llama_unedited['efficacy']['magnitude'], False)[0]} & {format_rome_score(llama_rome['paraphrase']['score'], llama_unedited['paraphrase']['score'])[0]} & {format_rome_score(llama_rome['paraphrase']['magnitude'], llama_unedited['paraphrase']['magnitude'], False)[0]} & {format_rome_score(llama_rome['neighborhood']['score'], llama_unedited['neighborhood']['score'])[0]} & {format_rome_score(llama_rome['neighborhood']['magnitude'], llama_unedited['neighborhood']['magnitude'], False)[0]} & {format_rome_score(llama_rome['fluency'], llama_unedited['fluency'])[0]} & {format_rome_score(llama_rome['consistency'], llama_unedited['consistency'])[0]} \\\\" + r"""
 & & """ + f"{format_rome_score(llama_rome['efficacy']['score'], llama_unedited['efficacy']['score'])[1]} & {format_rome_score(llama_rome['efficacy']['magnitude'], llama_unedited['efficacy']['magnitude'], False)[1]} & {format_rome_score(llama_rome['paraphrase']['score'], llama_unedited['paraphrase']['score'])[1]} & {format_rome_score(llama_rome['paraphrase']['magnitude'], llama_unedited['paraphrase']['magnitude'], False)[1]} & {format_rome_score(llama_rome['neighborhood']['score'], llama_unedited['neighborhood']['score'])[1]} & {format_rome_score(llama_rome['neighborhood']['magnitude'], llama_unedited['neighborhood']['magnitude'], False)[1]} & {format_rome_score(llama_rome['fluency'], llama_unedited['fluency'])[1]} & {format_rome_score(llama_rome['consistency'], llama_unedited['consistency'])[1]} \\\\" + r"""
\bottomrule
\end{tabular}
\end{table}"""

    print(latex)

if __name__ == "__main__":
    main()