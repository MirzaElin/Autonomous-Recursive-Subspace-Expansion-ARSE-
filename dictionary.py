import os
from typing import Optional, Dict, Any
import numpy as np
import torch
import torch.nn.functional as F


class CoherenceBoundedDictionary:
    """
    Pre-Hilbert Coherence-Bounded Subspace Dictionary with frozen ID mean-centering,
    local top-m ridge residual defect scoring, online verification-gated atom minting,
    and LRU eviction.

    Hardware-agnostic: uses standard PyTorch primitives (matmul, topk, linalg.solve)
    with zero custom CUDA kernels. Runs natively on CPU, AMD ROCm, Apple Metal, and CUDA.
    """

    def __init__(
        self,
        dim: int,
        mu_gate: float = 0.85,
        top_m: int = 16,
        ridge_lambda: float = 1e-3,
        max_atoms: int = 2048,
    ):
        self.dim = int(dim)
        self.mu_gate = float(mu_gate)
        self.top_m = int(top_m)
        self.ridge_lambda = float(ridge_lambda)
        self.max_atoms = int(max_atoms)

        self.center = torch.zeros(self.dim, dtype=torch.float32)
        self.is_centered = False
        self.atoms = torch.empty((0, self.dim), dtype=torch.float32)
        self.last_used = []
        self.step = 0
        self.tau: Optional[float] = None

    @property
    def num_atoms(self) -> int:
        return int(self.atoms.shape[0])

    def _preprocess(self, h: torch.Tensor) -> torch.Tensor:
        h_f = h.detach().float().cpu()
        if self.is_centered:
            h_f = h_f - self.center
        return F.normalize(h_f, dim=-1)

    @torch.no_grad()
    def mint_atom(self, v: torch.Tensor) -> bool:
        """Admit a centered unit vector if its max |cos| to existing atoms <= mu_gate."""
        v = F.normalize(v.detach().float().cpu(), dim=-1)
        if self.atoms.shape[0] > 0:
            max_sim = torch.matmul(self.atoms, v).abs().max().item()
            if max_sim > self.mu_gate:
                return False

        if self.atoms.shape[0] >= self.max_atoms:
            evict_idx = int(np.argmin(self.last_used))
            self.atoms[evict_idx] = v
            self.last_used[evict_idx] = self.step
        else:
            self.atoms = torch.cat([self.atoms, v.unsqueeze(0)], dim=0)
            self.last_used.append(self.step)
        self.step += 1
        return True

    @torch.no_grad()
    def fit(self, H_id_train: torch.Tensor) -> int:
        """
        Freeze the ID mean-center to remove LLM representation anisotropy,
        then populate the initial coherence-bounded dictionary.
        """
        H_f = H_id_train.detach().float().cpu()
        if H_f.ndim != 2 or H_f.shape[1] != self.dim:
            raise ValueError(f"Expected shape (N, {self.dim}), got {tuple(H_f.shape)}")

        self.center = H_f.mean(dim=0)
        self.is_centered = True
        self.atoms = torch.empty((0, self.dim), dtype=torch.float32)
        self.last_used = []
        self.step = 0

        minted = 0
        for i in range(H_f.shape[0]):
            v = self._preprocess(H_f[i])
            if self.mint_atom(v):
                minted += 1
        return minted

    @torch.no_grad()
    def score(self, h: torch.Tensor, allow_minting: bool = False, tau: Optional[float] = None) -> float:
        """
        Compute the local top-m ridge residual defect delta_t in [0, 1].
        If allow_minting=True and defect > tau (or tau is None), mints the centered unit vector.
        """
        v = self._preprocess(h)
        K = self.atoms.shape[0]
        if K == 0:
            if allow_minting:
                self.mint_atom(v)
            return 1.0

        m = min(self.top_m, K)
        sims = torch.matmul(self.atoms, v).abs()
        _, idx = torch.topk(sims, k=m)
        for i in idx.tolist():
            self.last_used[i] = self.step
        self.step += 1

        A = self.atoms[idx]  # (m, D)
        gram = torch.matmul(A, A.T) + self.ridge_lambda * torch.eye(m, dtype=torch.float32)
        rhs = torch.matmul(A, v)
        c = torch.linalg.solve(gram, rhs)
        residual = v - torch.matmul(A.T, c)
        defect = float(torch.norm(residual).item())

        active_tau = self.tau if tau is None else tau
        if allow_minting and (active_tau is None or defect > active_tau):
            self.mint_atom(v)
        return defect

    @torch.no_grad()
    def calibrate_threshold(self, H_id_val: torch.Tensor, percentile: float = 95.0) -> float:
        """Calibrate abstention threshold tau on held-out in-distribution hidden states."""
        scores = [self.score(H_id_val[i], allow_minting=False) for i in range(H_id_val.shape[0])]
        self.tau = float(np.percentile(scores, percentile))
        return self.tau

    def save(self, path: str) -> None:
        """Save portable epistemic dictionary (.pt)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload: Dict[str, Any] = {
            "dim": self.dim,
            "mu_gate": self.mu_gate,
            "top_m": self.top_m,
            "ridge_lambda": self.ridge_lambda,
            "max_atoms": self.max_atoms,
            "center": self.center,
            "is_centered": self.is_centered,
            "atoms": self.atoms,
            "last_used": self.last_used,
            "step": self.step,
            "tau": self.tau,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str) -> "CoherenceBoundedDictionary":
        """Load portable epistemic dictionary (.pt)."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            dim=payload["dim"],
            mu_gate=payload["mu_gate"],
            top_m=payload["top_m"],
            ridge_lambda=payload["ridge_lambda"],
            max_atoms=payload["max_atoms"],
        )
        obj.center = payload["center"].float().cpu()
        obj.is_centered = bool(payload["is_centered"])
        obj.atoms = payload["atoms"].float().cpu()
        obj.last_used = list(payload["last_used"])
        obj.step = int(payload["step"])
        obj.tau = payload["tau"]
        return obj
