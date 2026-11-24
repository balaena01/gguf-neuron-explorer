"""prism.hadamard: weights stored with a block Hadamard rotation folded into their input axis (PrismML's Ternary-Bonsai 2.5
and other files written the same way).

What llama.cpp does (src/llama-model.cpp load_hparams_hadamard / load_tensors_hadamard, src/llama-graph.cpp
build_hadamard_input / build_lora_mm / build_tok, checked on b12601):

- A folded weight is stored as W_f = W · D · H (· P⁻¹ for the GDN output projection, see below). H is the normalized
  Sylvester-Walsh-Hadamard matrix applied block by block along the input axis (block_size, e.g. 1024; H[r][c] =
  (−1)^popcount(r & c) / √block, symmetric, H·H = I) and D the diagonal of ±1 signs for that input width
  (sign_mode explicit; identity = no signs). The graph feeds the folded weight x_mm = H · (D · (P · x)), so
  W_f · x_mm = W · x: the residual stream and every activation gne captures stay in the primal (true) basis.
- ssm_out of a gated delta net (gdn_v_grouped): the runtime hands it the value heads in tiled order [hd, nk, rep], the fold
  used grouped order [hd, rep, nk]; the graph permutes the input (P) before the signs and the rotation.
- A LoRA delta on a folded weight reads the primal input `cur`, not x_mm: a LoRA built from the true weight is right as is.
  LoRA on a latent lookup table (token_embd) is refused by llama.cpp.
- token_embd listed in inverse_weight_names stores latent rows z = H · D · e: the graph restores e = D · (H · z) after the
  lookup (version 2 also uses it, folded, as the tied output head).

So gne reads W = W_f · H · D · P (true basis: a column is a neuron, a column block is a head again), builds LoRAs from W,
and writes a baked tensor back as W_f = W · P⁻¹ · D · H.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# tensor kinds llama.cpp accepts as folded (is_foldable_weight in load_hparams_hadamard)
FOLDABLE = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
            "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp",
            "ffn_down_shexp", "ssm_out")


def fwht(x: np.ndarray, block: int) -> np.ndarray:
    """x · H_block (= H_block · x, H symmetric) along the last axis, block by block, normalized (1/√block). Returns a new
    float32 array. O(n log block) per row (fast Walsh-Hadamard transform in natural Sylvester order)."""
    y = np.array(x, dtype=np.float32, copy=True)
    shp = y.shape
    n = shp[-1]
    if block <= 0 or block & (block - 1) or n % block:
        raise ValueError(f"Hadamard block {block} does not divide the width {n}")
    y = y.reshape(-1, n // block, block)
    h = 1
    while h < block:
        v = y.reshape(y.shape[0], y.shape[1], block // (2 * h), 2, h)
        a = v[:, :, :, 0, :].copy()
        v[:, :, :, 0, :] += v[:, :, :, 1, :]
        np.subtract(a, v[:, :, :, 1, :], out=v[:, :, :, 1, :])
        h *= 2
    y *= np.float32(1.0 / np.sqrt(block))
    return y.reshape(shp)


def hadamard_matrix(block: int) -> np.ndarray:
    """The explicit normalized Sylvester matrix (as llama.cpp builds it; for tests and small checks)."""
    r = np.arange(block)
    par = np.array([bin(int(v)).count("1") & 1 for v in (r[:, None] & r[None, :]).ravel()]).reshape(block, block)
    return np.where(par == 1, -1.0, 1.0).astype(np.float32) / np.float32(np.sqrt(block))


def gdn_tiled_order(n_in: int, n_v: int, n_k: int) -> np.ndarray | None:
    """Index map π of the GDN output projection: the grouped position g reads the tiled position π[g] (tiled
    [hd, nk, rep] → grouped [hd, rep, nk], hd = n_in / n_v, rep = n_v / n_k). None when no permutation applies."""
    if n_k <= 0 or n_v <= 0 or n_v % n_k or n_in % n_v:
        return None
    hd, nk, rep = n_in // n_v, n_k, n_v // n_k
    if rep <= 1:
        return None
    t = np.arange(n_in).reshape(rep, nk, hd)               # t[r, k, h] = h + hd·(k + nk·r): the tiled index
    return t.transpose(1, 0, 2).reshape(-1)                 # at g = h + hd·(r + rep·k)


@dataclass
class Hadamard:
    version: int
    block: int
    signs: dict[int, np.ndarray]                            # input width → ±1 (empty for sign_mode identity)
    folded: set[str]                                        # weight_names (W_f = W·D·H)
    inverse: set[str]                                       # inverse_weight_names (latent rows, restored after the lookup)
    gdn_v_grouped: bool = False
    gdn: tuple[int, int] | None = None                      # (n_v = ssm_dt_rank, n_k = ssm_n_group)
    tied_output: bool = False
    _perm: dict[int, np.ndarray | None] = field(default_factory=dict, repr=False)

    @classmethod
    def from_fields(cls, get, arch: str) -> Hadamard | None:
        """get(key, default) reads a GGUF field. None when the file has no prism.hadamard metadata."""
        ver = get("prism.hadamard.version", None)
        if ver is None:
            return None
        ver = int(ver)
        block = int(get("prism.hadamard.block_size", 0) or 0)
        mode = str(get("prism.hadamard.sign_mode", "identity") or "identity")
        signs: dict[int, np.ndarray] = {}
        if mode == "explicit":
            widths = [int(x) for x in (get("prism.hadamard.sign_widths", []) or [])]
            vals = np.asarray(get("prism.hadamard.sign_values", []) or [], dtype=np.float32)
            off = 0
            for w in widths:
                signs[w] = vals[off:off + w].copy()
                off += w
        names = {str(x) for x in (get("prism.hadamard.weight_names", []) or [])}
        inv = {str(x) for x in (get("prism.hadamard.inverse_weight_names", []) or [])}
        tied = bool(get("prism.hadamard.tied_output", False))
        if tied and "token_embd.weight" in inv:
            names.add("token_embd.weight")                  # version 2: the tied head reads the latent table, folded
        n_v = get(f"{arch}.ssm.time_step_rank", None)
        n_k = get(f"{arch}.ssm.group_count", None)
        gdn = (int(n_v), int(n_k)) if n_v is not None and n_k is not None else None
        return cls(ver, block, signs, names, inv, bool(get("prism.hadamard.gdn_v_grouped", False)), gdn, tied)

    def describe(self) -> dict:
        return {"version": self.version, "block_size": self.block, "sign_widths": sorted(self.signs),
                "n_folded": len(self.folded), "inverse": sorted(self.inverse), "gdn_v_grouped": self.gdn_v_grouped}

    def is_folded(self, name: str) -> bool:
        return name in self.folded

    def _sign(self, width: int) -> np.ndarray | None:
        if not self.signs:
            return None
        s = self.signs.get(int(width))
        if s is None:
            raise ValueError(f"prism.hadamard has no sign vector for width {width}")
        return s

    def perm(self, name: str, n_in: int) -> np.ndarray | None:
        """π for this weight (only ssm_out with gdn_v_grouped), else None."""
        if not (self.gdn_v_grouped and ".ssm_out." in name and self.gdn):
            return None
        if n_in not in self._perm:
            self._perm[n_in] = gdn_tiled_order(n_in, *self.gdn)
        return self._perm[n_in]

    def to_true(self, name: str, w_f: np.ndarray) -> np.ndarray:
        """Stored folded weight (…, n_in) → true weight W = W_f · H · D · P (rows unchanged)."""
        n_in = w_f.shape[-1]
        m = fwht(w_f, self.block)
        s = self._sign(n_in)
        if s is not None:
            m *= s
        p = self.perm(name, n_in)
        if p is None:
            return m
        out = np.empty_like(m)
        out[..., p] = m
        return out

    def to_stored(self, name: str, w: np.ndarray) -> np.ndarray:
        """True weight → stored folded weight W_f = W · P⁻¹ · D · H."""
        n_in = w.shape[-1]
        p = self.perm(name, n_in)
        m = np.array(w[..., p] if p is not None else w, dtype=np.float32, copy=True)
        s = self._sign(n_in)
        if s is not None:
            m *= s
        return fwht(m, self.block)

    def act_to_folded(self, name: str, x: np.ndarray) -> np.ndarray:
        """A primal activation (…, n_in) → what the folded weight reads (x_mm = H · D · P · x). For checks."""
        n_in = x.shape[-1]
        p = self.perm(name, n_in)
        m = np.array(x[..., p] if p is not None else x, dtype=np.float32, copy=True)
        s = self._sign(n_in)
        if s is not None:
            m *= s
        return fwht(m, self.block)

    def embed_true(self, z: np.ndarray) -> np.ndarray:
        """Latent token_embd rows z → primal rows e = D · (H · z)."""
        e = fwht(z, self.block)
        s = self._sign(e.shape[-1])
        if s is not None:
            e *= s
        return e

    def embed_stored(self, e: np.ndarray) -> np.ndarray:
        """Primal rows → latent rows z = H · D · e."""
        m = np.array(e, dtype=np.float32, copy=True)
        s = self._sign(m.shape[-1])
        if s is not None:
            m *= s
        return fwht(m, self.block)
