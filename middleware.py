from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch
from .dictionary import CoherenceBoundedDictionary


@dataclass
class GuardResult:
    prompt: str
    defect: float
    tau: Optional[float]
    abstained: bool
    response: Optional[str]


class SubspaceGuardMiddleware:
    """
    Whitebox pre-decode abstention and continual memory middleware for frozen
    Hugging Face CausalLM models (Qwen, Llama, Gemma, Mistral, etc.).
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer_index: int = -4,
        mu_gate: float = 0.85,
        top_m: int = 16,
        ridge_lambda: float = 1e-3,
        max_atoms: int = 2048,
        dictionary: Optional[CoherenceBoundedDictionary] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.layer_index = layer_index

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        hidden_dim = int(self.model.config.hidden_size)
        if dictionary is not None:
            self.dictionary = dictionary
        else:
            self.dictionary = CoherenceBoundedDictionary(
                dim=hidden_dim,
                mu_gate=mu_gate,
                top_m=top_m,
                ridge_lambda=ridge_lambda,
                max_atoms=max_atoms,
            )

    def _get_target_layer(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers[self.layer_index]
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h[self.layer_index]
        raise AttributeError("Unsupported model architecture: cannot locate transformer layers.")

    @torch.no_grad()
    def extract_hidden_states(
        self,
        prompts: List[str],
        batch_size: int = 8,
        max_length: int = 128,
    ) -> torch.Tensor:
        """Extract last non-padding token hidden states from the target layer."""
        captured = {}

        def hook_fn(_module, _inp, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["h"] = hidden.detach().cpu()

        handle = self._get_target_layer().register_forward_hook(hook_fn)
        all_h = []
        device = next(self.model.parameters()).device

        try:
            for i in range(0, len(prompts), batch_size):
                batch = prompts[i : i + batch_size]
                enc = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc_dev = {k: v.to(device) for k, v in enc.items()}
                _ = self.model(**enc_dev)
                h_batch = captured["h"]  # (B, T, D)
                last_idx = enc["attention_mask"].sum(dim=1) - 1
                for b in range(h_batch.shape[0]):
                    all_h.append(h_batch[b, int(last_idx[b].item())].float())
        finally:
            handle.remove()

        return torch.stack(all_h, dim=0)

    def fit_domain(
        self,
        id_train_prompts: List[str],
        id_val_prompts: Optional[List[str]] = None,
        percentile: float = 95.0,
        batch_size: int = 8,
        max_length: int = 128,
    ) -> Tuple[int, Optional[float]]:
        """Fit initial ID dictionary and optionally calibrate abstention threshold tau."""
        H_train = self.extract_hidden_states(id_train_prompts, batch_size=batch_size, max_length=max_length)
        minted = self.dictionary.fit(H_train)
        tau = None
        if id_val_prompts:
            H_val = self.extract_hidden_states(id_val_prompts, batch_size=batch_size, max_length=max_length)
            tau = self.dictionary.calibrate_threshold(H_val, percentile=percentile)
        return minted, tau

    def absorb_domain(
        self,
        new_domain_prompts: List[str],
        batch_size: int = 8,
        max_length: int = 128,
    ) -> int:
        """Continually absorb a new verified domain with zero backbone weight updates."""
        before = self.dictionary.num_atoms
        H_new = self.extract_hidden_states(new_domain_prompts, batch_size=batch_size, max_length=max_length)
        for i in range(H_new.shape[0]):
            self.dictionary.score(H_new[i], allow_minting=True)
        return self.dictionary.num_atoms - before

    @torch.no_grad()
    def guarded_generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        max_length: int = 128,
        abstain_message: str = "[ABSTAIN] Prompt falls outside verified epistemic subspace.",
        **generate_kwargs,
    ) -> GuardResult:
        """
        Pre-decode abstention gate:
        Checks layer -4 subspace defect BEFORE running autoregressive decoding.
        """
        H = self.extract_hidden_states([prompt], batch_size=1, max_length=max_length)
        defect = self.dictionary.score(H[0], allow_minting=False)
        tau = self.dictionary.tau

        if tau is not None and defect > tau:
            return GuardResult(
                prompt=prompt,
                defect=defect,
                tau=tau,
                abstained=True,
                response=abstain_message,
            )

        device = next(self.model.parameters()).device
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            **generate_kwargs,
        )
        gen_tokens = out_ids[0][enc["input_ids"].shape[1]:]
        text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        return GuardResult(
            prompt=prompt,
            defect=defect,
            tau=tau,
            abstained=False,
            response=text,
        )
