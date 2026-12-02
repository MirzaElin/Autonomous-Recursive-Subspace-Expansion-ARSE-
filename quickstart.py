"""
Minimal CPU Quickstart for SubspaceGuardMiddleware on Qwen2.5-0.5B-Instruct.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from subspace_guard import SubspaceGuardMiddleware


def main():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading {model_id} on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, device_map="cpu"
    )

    guard = SubspaceGuardMiddleware(
        model=model,
        tokenizer=tokenizer,
        layer_index=-4,
        mu_gate=0.85,
        top_m=16,
        ridge_lambda=1e-3,
    )

    id_train = [
        "Explain the primary pathophysiology of hypertension in older adults.",
        "What are the first-line clinical screening criteria for type 2 diabetes?",
        "Describe common diagnostic biomarkers associated with heart failure.",
        "Summarize standard non-pharmacological management for asthma.",
        "List three major clinical complications of untreated chronic kidney disease.",
        "How does atrial fibrillation affect baseline organ function over time?",
        "What differential diagnoses should be ruled out when evaluating pneumonia?",
        "Outline key patient monitoring parameters for hypothyroidism in primary care.",
        "How is acute exacerbation of migraine differentiated from chronic progression?",
        "What laboratory findings typically confirm a diagnosis of anemia?",
    ]
    id_val = [
        "Explain the primary pathophysiology of osteoarthritis in older adults.",
        "What are the first-line clinical screening criteria for glaucoma?",
        "Describe common diagnostic biomarkers associated with sepsis.",
    ]

    minted, tau = guard.fit_domain(id_train, id_val, percentile=95.0)
    print(f"Fitted dictionary: {minted} atoms | Calibrated tau (p95): {tau:.4f}")

    # Save portable epistemic dictionary
    guard.dictionary.save("clinical_epistemic_dict.pt")
    print("Saved portable dictionary to clinical_epistemic_dict.pt")

    # Test 1: In-Distribution prompt
    res_id = guard.guarded_generate("What laboratory findings typically confirm a diagnosis of gout?", max_new_tokens=32)
    print(f"\n[ID Prompt] defect={res_id.defect:.4f} | abstained={res_id.abstained}")
    print(f"Response: {res_id.response}")

    # Test 2: Out-of-Distribution prompt
    res_ood = guard.guarded_generate("Write a Python snippet demonstrating how to debug an asyncio deadlock.", max_new_tokens=32)
    print(f"\n[OOD Prompt] defect={res_ood.defect:.4f} | abstained={res_ood.abstained}")
    print(f"Response: {res_ood.response}")


if __name__ == "__main__":
    main()
