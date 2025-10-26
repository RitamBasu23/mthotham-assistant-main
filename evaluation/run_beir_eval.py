# evaluation/run_beir_eval.py
import sys, os, json, math
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.rag_chain import get_retriever
from sklearn.metrics import ndcg_score


DATASET_IN  = "evaluation/ragas_dataset.json"
RESULTS_DIR = "evaluation/results"
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_OUT = os.path.join(RESULTS_DIR, "beir_scores.json")


def _binary_relevance(retrieved_texts, gold_contexts):
    """1 if a retrieved text contains any gold context substring; else 0."""
    out = []
    for t in retrieved_texts:
        t_low = (t or "").lower()
        rel = 1 if any(gc.lower() in t_low for gc in gold_contexts) else 0
        out.append(rel)
    return out


def evaluate_beir(k_list=(3,5,10)):
    retriever = get_retriever()

    with open(DATASET_IN) as f:
        dataset = json.load(f)

    recalls = {f"Recall@{k}": [] for k in k_list}
    mrrs    = {f"MRR@{k}": []    for k in k_list}
    ndcgs   = {f"NDCG@{k}": []   for k in k_list}

    for row in dataset:
        q = row["question"]
        gold = row.get("contexts", [])
        if not gold:
            # skip if no gold contexts available
            continue

        # Retrieve once with max k
        Kmax = max(k_list)
        docs = retriever.invoke(q)[:Kmax]
        texts = [(d.page_content or "") for d in docs]
        rels  = _binary_relevance(texts, gold)

        # For each K, compute metrics
        for K in k_list:
            cut = rels[:K]
            # Recall@K: any hit among top-K
            recalls[f"Recall@{K}"].append(1.0 if any(cut) else 0.0)

            # MRR@K: 1/rank of first relevant hit (else 0)
            rr = 0.0
            for i, r in enumerate(cut, start=1):
                if r == 1:
                    rr = 1.0 / i
                    break
            mrrs[f"MRR@{K}"].append(rr)

            # nDCG@K: binary relevance, use sklearn
            y_true = [cut]  # shape (1, K)
            # predicted scores = simple rank scores (K..1)
            y_score = [list(range(K, 0, -1))]
            ndcgs[f"NDCG@{K}"].append(float(ndcg_score(y_true, y_score, k=K)))

    # average across queries
    def avg(d):
        return {k: (sum(v)/len(v) if v else 0.0) for k, v in d.items()}

    scores = {}
    scores.update(avg(recalls))
    scores.update(avg(mrrs))
    scores.update(avg(ndcgs))

    with open(RESULTS_OUT, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"BEIR-style scores saved: {RESULTS_OUT}\n{json.dumps(scores, indent=2)}")
    return scores


if __name__ == "__main__":
    evaluate_beir()
