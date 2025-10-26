"""
run_all.py
----------
Runs both BEIR and RAGAS evaluations sequentially and creates a Markdown summary report.
"""

import json
import os
import subprocess
from datetime import datetime

RESULTS_DIR = "evaluation/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_script(script):
    print(f"\nRunning {script}...\n")
    result = subprocess.run(["python", script], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {script}:\n{result.stderr}")
    else:
        print(result.stdout)


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def generate_summary(beir_data, ragas_data):
    summary_path = os.path.join(RESULTS_DIR, "summary_report.md")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = []
    md.append("# GAAST RAG Evaluation Summary\n")
    md.append(f"**Generated:** {ts}\n")
    md.append("---\n")

    # BEIR section
    md.append("## BEIR Retrieval Evaluation\n")
    if beir_data:
        md.append("| Metric | Score | Target | Verdict |")
        md.append("|---------|-------|---------|----------|")
        for k, v in beir_data.items():
            threshold = 0.8 if "NDCG" in k else 0.75
            verdict = "Pass" if v >= threshold else "Check"
            md.append(f"| {k} | {v:.2f} | ≥ {threshold:.2f} | {verdict} |")
    else:
        md.append("_No BEIR results found._")

    md.append("\n---\n")

    # RAGAS section
    md.append("## RAGAS End-to-End Evaluation\n")
    if ragas_data:
        md.append("| Metric | Score | Target | Verdict |")
        md.append("|---------|-------|---------|----------|")
        thresholds = {
            "faithfulness": 0.85,
            "answer_relevance": 0.85,
            "context_precision": 0.75,
            "context_recall": 0.80,
            "overall_ragas": 0.85
        }
        for k, v in ragas_data.items():
            if isinstance(v, (float, int)):
                thr = thresholds.get(k, 0.8)
                verdict = "Pass" if v >= thr else "Check"
                md.append(f"| {k} | {v:.2f} | ≥ {thr:.2f} | {verdict} |")
    else:
        md.append("_No RAGAS results found._")

    with open(summary_path, "w") as f:
        f.write("\n".join(md))

    print(f"\nSummary report generated: {summary_path}\n")


def main():
    run_script("evaluation/run_beir_eval.py")
    run_script("evaluation/run_ragas_eval.py")

    beir = load_json(os.path.join(RESULTS_DIR, "beir_scores.json"))
    ragas = load_json(os.path.join(RESULTS_DIR, "ragas_scores.json"))
    generate_summary(beir, ragas)


if __name__ == "__main__":
    main()
