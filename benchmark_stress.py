"""
Reproducible CPU Benchmark:
Pre-Hilbert Subspace Defect (mu_gate=0.85, frozen ID mean-centering)
vs. Centered Store-All k-NN Cosine on Qwen2.5-0.5B-Instruct (layer -4).
"""
import json
import time
import os
import psutil
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score, roc_curve
from subspace_guard import CoherenceBoundedDictionary, SubspaceGuardMiddleware


def fpr_at_95_tpr(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.searchsorted(tpr, 0.95)
    return float(fpr[min(idx, len(fpr) - 1)])


def build_prompts(seed: int = 42):
    rng = np.random.default_rng(seed)
    med_topics = [
        "hypertension", "atrial fibrillation", "type 2 diabetes", "chronic kidney disease",
        "hypothyroidism", "osteoarthritis", "asthma", "migraine", "anemia", "pneumonia",
        "sepsis", "heart failure", "cirrhosis", "stroke", "epilepsy", "glaucoma",
        "gout", "lupus", "celiac disease", "parkinson disease"
    ]
    med_templates = [
        "Explain the primary pathophysiology of {} in older adults.",
        "What are the first-line clinical screening criteria for {}?",
        "Describe common diagnostic biomarkers associated with {}.",
        "Summarize standard non-pharmacological management for {}.",
        "List three major clinical complications of untreated {}.",
        "How does {} affect baseline organ function over time?",
        "What differential diagnoses should be ruled out when evaluating {}?",
        "Outline key patient monitoring parameters for {} in primary care.",
        "How is acute exacerbation of {} differentiated from chronic progression?",
        "What laboratory findings typically confirm a diagnosis of {}?"
    ]
    med = [t.format(x) for x in med_topics for t in med_templates]
    rng.shuffle(med)
    id_train, id_test = med[:120], med[120:200]

    code_topics = [
        "asyncio event loop", "PyTorch autograd graph", "GIL contention", "SQLAlchemy session",
        "FastAPI dependency injection", "NumPy broadcasting", "Docker layer caching", "JWT expiration",
        "Redis pub/sub", "gRPC streaming"
    ]
    code_templates = [
        "Write a Python snippet demonstrating how to debug a {} failure.",
        "Why does {} cause a runtime deadlock in production Python services?",
        "Refactor a blocking function to safely handle {} under high concurrency.",
        "How do you profile memory leaks triggered by {} in CPython?",
        "Show the minimal unit test to reproduce an edge-case bug in {}."
    ]
    ood_test = [t.format(x) for x in code_topics for t in code_templates]

    fin_topics = [
        "deferred tax liability", "EBITDA margin", "working capital ratio", "goodwill impairment",
        "discounted cash flow", "lease capitalization", "inventory turnover", "accounts receivable aging",
        "convertible note dilution", "revenue recognition ASC 606"
    ]
    fin_templates = [
        "Explain how {} impacts a company's quarterly balance sheet.",
        "Calculate the effect of an increase in {} on net operating cash flow.",
        "What audit risks are commonly associated with misstating {}?",
        "How do institutional analysts adjust {} during valuation modeling?",
        "Describe the GAAP reporting requirements for {} in annual filings."
    ]
    fin = [t.format(x) for x in fin_topics for t in fin_templates]
    rng.shuffle(fin)
    return id_train, id_test, ood_test, fin[:25], fin[25:]


def main():
    with open("config.json", "r") as f:
        cfg = json.load(f)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], torch_dtype=torch.float32, device_map="cpu"
    )
    mw = SubspaceGuardMiddleware(
        model, tokenizer,
        layer_index=cfg["layer_index"],
        mu_gate=cfg["mu_gate"],
        top_m=cfg["top_m"],
        ridge_lambda=cfg["ridge_lambda"],
        max_atoms=cfg["max_atoms"],
    )

    id_train, id_test, ood_test, exp_mint, exp_test = build_prompts(cfg["seed"])
    H_train = mw.extract_hidden_states(id_train, cfg["batch_size"], cfg["max_length"])
    H_id = mw.extract_hidden_states(id_test, cfg["batch_size"], cfg["max_length"])
    H_ood = mw.extract_hidden_states(ood_test, cfg["batch_size"], cfg["max_length"])
    H_em = mw.extract_hidden_states(exp_mint, cfg["batch_size"], cfg["max_length"])
    H_et = mw.extract_hidden_states(exp_test, cfg["batch_size"], cfg["max_length"])

    mw.dictionary.fit(H_train)
    tau = mw.dictionary.calibrate_threshold(H_id, percentile=cfg["calibration_percentile"])

    y_true = np.concatenate([np.zeros(len(H_id)), np.ones(len(H_ood))])
    H_eval = torch.cat([H_id, H_ood], dim=0)

    t0 = time.perf_counter()
    ph_scores = np.array([mw.dictionary.score(H_eval[i]) for i in range(len(H_eval))])
    ph_ms = (time.perf_counter() - t0) * 1000.0 / len(H_eval)

    # Centered store-all k-NN baseline
    center = mw.dictionary.center
    X_tr = F.normalize(H_train - center, dim=-1).numpy()
    X_ev = F.normalize(H_eval - center, dim=-1).numpy()
    t0 = time.perf_counter()
    sims = X_ev @ X_tr.T
    topk = np.partition(sims, -16, axis=1)[:, -16:]
    knn_scores = 1.0 - topk.mean(axis=1)
    knn_ms = (time.perf_counter() - t0) * 1000.0 / len(H_eval)

    # Continual expansion
    exp_pre = np.mean([mw.dictionary.score(H_et[i]) for i in range(len(H_et))])
    id_pre = float(ph_scores[:len(H_id)].mean())
    atoms_before = mw.dictionary.num_atoms
    for i in range(len(H_em)):
        mw.dictionary.score(H_em[i], allow_minting=True)
    atoms_after = mw.dictionary.num_atoms
    exp_post = np.mean([mw.dictionary.score(H_et[i]) for i in range(len(H_et))])
    id_post = np.mean([mw.dictionary.score(H_id[i]) for i in range(len(H_id))])

    results = {
        "pre_hilbert": {
            "auroc": float(roc_auc_score(y_true, ph_scores)),
            "fpr95": fpr_at_95_tpr(y_true, ph_scores),
            "latency_ms": ph_ms,
        },
        "centered_knn": {
            "auroc": float(roc_auc_score(y_true, knn_scores)),
            "fpr95": fpr_at_95_tpr(y_true, knn_scores),
            "latency_ms": knn_ms,
        },
        "continual_expansion": {
            "tau_p95": tau,
            "atoms_before": atoms_before,
            "atoms_after": atoms_after,
            "expand_defect_before": float(exp_pre),
            "expand_defect_after": float(exp_post),
            "id_forgetting_drift": float(abs(id_post - id_pre)),
            "peak_ram_mb": psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
        },
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
