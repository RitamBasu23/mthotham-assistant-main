# evaluation/run_ragas_eval.py
import sys, os, json
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from src.api import app  # <- your app object is defined in src/api.py
from datasets import Dataset
from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall
from ragas import evaluate


DATASET_IN  = "evaluation/ragas_dataset.json"
DATASET_OUT = "evaluation/ragas_dataset_with_answers.json"
RESULTS_DIR = "evaluation/results"
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_OUT = os.path.join(RESULTS_DIR, "ragas_scores.json")


def generate_answers():
    client = TestClient(app)
    with open(DATASET_IN) as f:
        dataset = json.load(f)

    print("Generating answers via /chat endpoint...")
    for row in dataset:
        try:
            r = client.post("/chat", json={"message": row["question"]}, timeout=120)
            row["answer"] = r.json().get("answer", "")
        except Exception as e:
            row["answer"] = ""
            print(f"Error for '{row['question']}': {e}")

    with open(DATASET_OUT, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved: {DATASET_OUT}")
    return dataset


def run_ragas(dataset):
    # RAGAS expects: question, answer, contexts (list[str]), ground_truth (or ground_truths)
    ds = Dataset.from_list(dataset)
    print("Running RAGAS metrics...")
    res = evaluate(
        dataset=ds,
        metrics=[faithfulness, answer_relevance, context_precision, context_recall],
    )

    # Add a simple composite
    scores = {
        "faithfulness":      float(res["faithfulness"]),
        "answer_relevance":  float(res["answer_relevance"]),
        "context_precision": float(res["context_precision"]),
        "context_recall":    float(res["context_recall"]),
    }
    scores["overall_ragas"] = round(
        0.3 * scores["faithfulness"] +
        0.2 * scores["answer_relevance"] +
        0.3 * scores["context_precision"] +
        0.2 * scores["context_recall"], 4
    )

    with open(RESULTS_OUT, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"RAGAS scores saved: {RESULTS_OUT}\n{json.dumps(scores, indent=2)}")
    return scores


if __name__ == "__main__":
    data = generate_answers()
    run_ragas(data)
