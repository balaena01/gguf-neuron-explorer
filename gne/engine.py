"""llama-cpp-python 低レベル API のラッパ。設計書 §6.2。

同一モデル上に 2 種類のコンテキストを持つ:
- steer ctx: cb_eval なし。control vector を設定して生成する。複数シーケンスを 1 バッチで評価する。
- probe ctx: cb_eval あり(cb_eval はコンテキスト生成時にしか設定できない)。中間テンソルを捕捉する。
  ハイブリッド/回帰型では複数シーケンスの ubatch がシーケンス順に並べ替えられるため、
  1 シーケンスずつ、n_ubatch 以下に切って評価する(1 decode = 1 ubatch でトークン順が保たれる)。
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
import numpy as np
import llama_cpp
import llama_cpp._logger as _llama_logger
from llama_cpp import llama_cpp as C

from .capture import Capture
from .gguf_fast import first_shard
from .steer import GneError, cvec_buffer

_backend_ready = False


def _backend_init() -> None:
    global _backend_ready
    if not _backend_ready:
        C.llama_backend_init()
        _backend_ready = True


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=-1, keepdims=True)
    return (x - np.log(np.exp(x).sum(axis=-1, keepdims=True))).astype(np.float32, copy=False)


NO_CVEC = {"qwen4exp", "nemochonk"}   # グラフが build_cvec を呼ばない arch(qwen4exp.cpp / nemochonk.cpp)。set_cvec しても何も起きない
KEEP = object()          # generate_greedy の schedule が「control vector はそのまま」を表す


@dataclass
class PrefillResult:
    logits: np.ndarray                         # (n_seq, n_vocab) 各シーケンスの最終位置
    all_logits: list[np.ndarray] | None = None  # logits_all=True のとき 各 seq の (len, n_vocab)
    n_tokens: int = 0


@dataclass
class Sampling:
    """サンプリング(UI のチャットで llama-server と同じ見え方にするため)。既定値は Saluki 27B で使った llama-server の設定と
    llama.cpp の既定(min_p 0.05)。順番も llama.cpp の既定の sampler chain と同じ:
    presence penalty(この返事で出たトークン)→ top-k → top-p → min-p → 温度 → 抽選。seed が同じなら同じ列になる。"""
    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95
    min_p: float = 0.05
    presence_penalty: float = 0.9
    seed: int = 0
    # DRY(llama.cpp と同じ名前): 文脈にすでにある並びを続けるトークンに罰を与える。0 で切る(既定)。
    # 多ターンの会話で前の返事を丸ごと写すのを止める(verification.md F118・F120)
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2

    def pick(self, logits: np.ndarray, seen: set[int], rng: np.random.Generator,
             dry: dict[int, float] | None = None) -> int:
        x = logits.astype(np.float64, copy=True)
        if self.presence_penalty and seen:
            x[list(seen)] -= self.presence_penalty
        if dry:
            x[list(dry)] -= np.fromiter(dry.values(), np.float64, len(dry))
        if self.temperature <= 0:
            return int(x.argmax())
        k = min(max(1, self.top_k), x.size) if self.top_k > 0 else x.size
        idx = np.argpartition(x, -k)[-k:] if k < x.size else np.arange(x.size)
        idx = idx[np.argsort(-x[idx])]
        lo = x[idx]
        p = np.exp(lo - lo.max())
        p /= p.sum()
        if self.top_p < 1.0:
            keep = int(np.searchsorted(np.cumsum(p), self.top_p) + 1)
            idx, lo, p = idx[:keep], lo[:keep], p[:keep]
        if self.min_p > 0:
            m = p >= self.min_p * p[0]
            idx, lo = idx[m], lo[m]
        q = np.exp((lo - lo.max()) / self.temperature)
        return int(idx[rng.choice(len(idx), p=q / q.sum())])

    def to_dict(self) -> dict:
        keys = ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "seed")
        if self.dry_multiplier:
            keys += ("dry_multiplier", "dry_base", "dry_allowed_length")
        return {k: getattr(self, k) for k in keys}


DRY_BREAKERS = ("\n", ":", "\"", "*")       # llama.cpp の既定の区切り(この語を越えて並びを数えない)
DRY_MAX_MATCH = 64


def dry_penalties(seq: np.ndarray, breaker: np.ndarray, mult: float, base: float, allowed: int) -> dict[int, float]:
    """DRY の罰(llama.cpp src/llama-sampling.cpp の dry と同じ考え方): いまの並びの末尾と同じ並びが前にあれば、その後に
    続いたトークンを出すと繰り返しが伸びる。伸びる長さ L(末尾から一致するトークン数)が allowed 以上なら
    mult · base^(L − allowed) を引く。区切り(breaker が True の位置)を越えて一致を数えない。"""
    n = seq.size
    if n < 2 or breaker[-1]:
        return {}
    cand = np.flatnonzero(seq[:-1] == seq[-1])
    if cand.size == 0:
        return {}
    length = np.ones(cand.size, np.int64)
    alive = ~breaker[cand]
    for k in range(1, DRY_MAX_MATCH):
        j = n - 1 - k
        i = cand - k
        alive &= (i >= 0) & (j > cand)
        if j < 0 or not alive.any():
            break
        ii = np.maximum(i, 0)
        alive &= (seq[ii] == seq[j]) & ~breaker[ii] & ~breaker[j]
        length += alive
    out: dict[int, float] = {}
    for t, L, ok in zip(seq[cand + 1], length, ~breaker[cand], strict=True):
        if ok and L >= allowed and t >= 0:
            pen = mult * base ** (int(L) - allowed)
            if pen > out.get(int(t), 0.0):
                out[int(t)] = pen
    return out


@dataclass
class Rollout:
    prompt_ids: list[int]
    token_ids: list[int] = field(default_factory=list)
    logprob: list[float] = field(default_factory=list)
    top_ids: list[list[int]] = field(default_factory=list)
    top_lps: list[list[float]] = field(default_factory=list)
    finish: str = "length"                     # "eog" | "length"
    text: str = ""

    @property
    def n_gen(self) -> int:
        return len(self.token_ids)


class _Ctx:
    """llama_context と付随物(バッチ、捕捉)をまとめたもの。"""

    def __init__(self, ptr, *, n_batch: int, n_ubatch: int, n_seq_max: int, capture: Capture | None, n_ctx: int = 0):
        self.ptr = ptr
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_ubatch = n_ubatch
        self.n_seq_max = n_seq_max
        self.capture = capture
        self.batch = C.llama_batch_init(n_batch, 0, max(1, n_seq_max))
        self.batch_embd = None          # 音声の埋め込みを入れるバッチ(media.py、使うときに作る)
        self.n_embd_inp = 0
        self.split_logits: dict[int, np.ndarray] | None = None   # _decode を分けたときの logits(items の番号 → 行)

    def embd_batch(self, n_embd: int):
        if self.batch_embd is None:
            self.batch_embd = C.llama_batch_init(self.n_batch, n_embd, max(1, self.n_seq_max))
            self.n_embd_inp = n_embd
        return self.batch_embd

    def free(self) -> None:
        if self.ptr is not None:
            C.llama_batch_free(self.batch)
            if self.batch_embd is not None:
                C.llama_batch_free(self.batch_embd)
                self.batch_embd = None
            C.llama_free(self.ptr)
            self.ptr = None


class Engine:
    def __init__(self, path: str | Path, *, n_gpu_layers: int = -1, n_ctx: int = 4096,
                 n_seq_max: int = 8, n_threads: int | None = None, n_batch: int = 2048,
                 probe_ubatch: int = 512, kv_unified: bool = True, verbose: bool = False,
                 mmproj: str | Path | None = None, vocab_only: bool = False):
        _llama_logger.set_verbose(verbose)
        _backend_init()
        self.path = first_shard(path)             # 分割 GGUF は 1 番目のファイルから読む
        mp = C.llama_model_default_params()
        mp.n_gpu_layers = n_gpu_layers
        mp.vocab_only = bool(vocab_only)
        self.vocab_only = bool(vocab_only)
        self._buft_ov = None
        cpu_pat = os.environ.get("GNE_CPU_TENSOR_REGEX", "").strip()
        if cpu_pat and not vocab_only and hasattr(mp, "tensor_buft_overrides"):
            from llama_cpp._ggml import libggml
            libggml.ggml_backend_cpu_buffer_type.restype = ctypes.c_void_p
            libggml.ggml_backend_cpu_buffer_type.argtypes = []
            cpu_buft = libggml.ggml_backend_cpu_buffer_type()
            class _BuftOv(ctypes.Structure):
                _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]
            pats = [p.strip().encode("utf-8") for p in cpu_pat.split(";") if p.strip()]
            arr = (_BuftOv * (len(pats) + 1))()
            for i, pb in enumerate(pats):
                arr[i].pattern = pb
                arr[i].buft = cpu_buft
            arr[len(pats)].pattern = None
            arr[len(pats)].buft = None
            self._buft_ov = arr
            mp.tensor_buft_overrides = ctypes.cast(arr, ctypes.c_void_p)
            if hasattr(mp, "load_mode"):
                mp.load_mode = 0  # LLAMA_LOAD_MODE_NONE: disable mmap so CPU MoE repacks for SIMD
        self.model = C.llama_model_load_from_file(str(self.path).encode(), mp)
        if not self.model:
            raise RuntimeError(f"モデルを読み込めません: {self.path}")
        self.vocab = C.llama_model_get_vocab(self.model)
        self._loras: dict[str, object] = {}       # LoRA アダプタ(§6.16 gain)。モデルと一緒に解放される
        self.base_loras: list[tuple[str, float]] = []
        self.base_info: list[dict] = []
        self.n_layer = C.llama_model_n_layer(self.model)
        self.n_embd = C.llama_model_n_embd(self.model)
        self.n_vocab = C.llama_vocab_n_tokens(self.vocab)
        self.n_ctx = n_ctx
        self.n_seq_max = n_seq_max
        self.n_batch = n_batch
        self.probe_ubatch = probe_ubatch
        self.kv_unified = kv_unified
        self.n_threads = n_threads or int(os.environ.get("GNE_THREADS") or 0) or max(1, (os.cpu_count() or 2) // 2)
        self.n_gpu_layers = n_gpu_layers
        self.chat_template = self.meta_str("tokenizer.chat_template")
        self.template_vars: dict = {}             # チャットテンプレートに渡す変数(gne chat --reasoning-effort など。既定は渡さない)
        self.think_default = False                # thinking() の中だけ True(enable_thinking を省いた描画を思考ありにする)
        self.think_ctx = None                     # thinking() の中だけ (思考あり, effort)
        self.arch = self.meta_str("general.architecture") or ""
        self.hc_streams = int(self.meta_str(f"{self.arch}.hyper_connection.count") or 0)   # 残差の本数(0 = 1 本)
        self.cvec_supported = self.arch not in NO_CVEC
        # 同じ層を 2 回実行する arch(sensenova_loop、loop.py)。配列のメタデータは C の API では読めないので GGUF のヘッダーから
        self.loop = None
        self.loop_full: frozenset[int] = frozenset()
        self._loop_cvec: bool | None = None       # 2 本の中の層の control vector が次の層に届くグラフか(調べたら覚える)
        self._loop_graph: dict | None = None      # どちらの改造版のグラフか・2 本の中の層の残差が読めるか(調べたら覚える)
        self._loop_names: bool | None = None      # 2 回目の層に別のテンソル名がある llama.cpp か(調べたら覚える)
        self._lora_alias: dict[str, str] = {}     # LoRA のファイル → 両方の回の名前に写したファイル(2 回目の名前がある llama.cpp)
        # 重みの書き換え(LoRA)の当て方: shared = 両方の回に当てる(既定。元の llama.cpp ではいつもこれ)。
        # 2 回目の層に別の名前がある llama.cpp では、LoRA の 1 回目の層のテンソルを 2 回目の名前にも写して読み込む
        self.loop_edits = "shared"
        # Inkling 2(inkling.py): 読み込みと生成だけ。中間のテンソルの捕捉・control vector・LoRA は止める。
        # テンソルの名前を調べるだけ(gne probe --list-names)は allow_names を立てたときだけ通す
        self.inkling = None
        self.allow_names = False
        self.allow_lora_trial = False             # gne inkling chips-trial(試し)だけが立てる。ほかの処理の LoRA は止めたまま
        if self.arch:
            from .gguf_fast import FastGGUF
            from .inkling import plan_of as inkling_plan_of
            from .loop import plan_of
            g = FastGGUF(self.path)
            self.loop = plan_of(g.get, self.arch)
            if self.loop is not None:
                rec = g.get(f"{self.arch}.attention.recurrent_layers")
                self.loop_full = frozenset(i for i, x in enumerate(rec or []) if not x)
            self.inkling = inkling_plan_of(g.get, self.arch)
            if self.inkling is not None:
                self.cvec_supported = False
        self._steer: _Ctx | None = None
        self._probe: _Ctx | None = None
        self._probe_logits_all = False
        self._attn_probe: _Ctx | None = None      # CHANGE-04: flash attention を切った probe ctx(kq_soft_max を見るため)
        self.mmproj = Path(mmproj) if mmproj else None
        self._media = None                        # 音声の入力(media.py)。音声が来たときに mmproj を読む

    # --- lifecycle ------------------------------------------------------------------------------

    def close(self) -> None:
        for c in (self._steer, self._probe, self._attn_probe):
            if c is not None:
                c.free()
        self._steer = self._probe = self._attn_probe = None
        if self._media is not None:
            self._media.close()
            self._media = None
        if self.model:
            C.llama_model_free(self.model)
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def meta_str(self, key: str) -> str | None:
        buf = ctypes.create_string_buffer(1 << 16)
        n = C.llama_model_meta_val_str(self.model, key.encode(), buf, len(buf))
        if n < 0:
            return None
        if n >= len(buf):
            buf = ctypes.create_string_buffer(n + 1)
            C.llama_model_meta_val_str(self.model, key.encode(), buf, len(buf))
        return buf.value.decode("utf-8", "replace")

    def _new_ctx(self, *, n_ctx: int, n_batch: int, n_ubatch: int, n_seq_max: int,
                 capture: Capture | None, logits_all: bool, flash_attn: bool | None = None) -> _Ctx:
        p = C.llama_context_default_params()
        p.n_ctx = n_ctx
        p.n_batch = n_batch
        p.n_ubatch = n_ubatch
        p.n_seq_max = n_seq_max
        p.n_threads = p.n_threads_batch = self.n_threads
        p.kv_unified = self.kv_unified   # True: n_ctx をシーケンス間で共有(False だと 1 本あたり n_ctx/n_seq_max)
        p.no_perf = False
        if flash_attn is not None:        # None = llama.cpp の既定(auto)
            p.flash_attn_type = C.LLAMA_FLASH_ATTN_TYPE_ENABLED if flash_attn else C.LLAMA_FLASH_ATTN_TYPE_DISABLED
        if logits_all:
            p.n_outputs_max_per_seq = 0   # 既定 1(各 seq 最終位置だけ)。0 = n_outputs_max
        if capture is not None:
            if self.inkling is not None:
                # 読むだけの Inkling 用の処理(inkling_read.py が inkling_ok を立てる)と名前の一覧だけを通す。名前は実行順の段に読み替える
                if not (getattr(capture, "inkling_ok", False) or getattr(capture, "names_only", False)):
                    from .inkling import refuse
                    raise refuse(self.inkling, "中間のテンソルを読む処理(残差・ヘッド・ニューロン・専門家の値の捕捉)")
                capture.inkling = self.inkling
            capture.hc_streams = self.hc_streams
            capture.hc_embd = self.n_embd
            if self.loop is not None and capture.loop is None and not getattr(capture, "raw_names", False):
                capture.loop, capture.loop_d, capture.loop_full = self.loop, self.n_embd, self.loop_full
                if not self.loop_inner_resid():
                    from .loop import INNER_RESID_FIX, INNER_RESID_WHY
                    capture.loop_refuse = (INNER_RESID_WHY, INNER_RESID_FIX)
            capture.install(p)
        ptr = C.llama_init_from_model(self.model, p)
        if not ptr:
            raise RuntimeError("llama_context を作れません(VRAM 不足の可能性)")
        ctx = _Ctx(ptr, n_batch=n_batch, n_ubatch=n_ubatch, n_seq_max=n_seq_max, capture=capture, n_ctx=n_ctx)
        if self.base_loras:
            self.set_lora(ctx, None)
        return ctx

    def steer_ctx(self) -> _Ctx:
        if self._steer is None:
            self._steer = self._new_ctx(n_ctx=self.n_ctx, n_batch=self.n_batch, n_ubatch=min(512, self.n_batch),
                                        n_seq_max=self.n_seq_max, capture=None, logits_all=False)
        return self._steer

    def fit_ctx(self, need: int | None) -> int:
        """読ませる最長の列(トークン数)に合わせたコンテキストの長さ: 256 の倍数に切り上げ、n_ctx を上限にする。
        None なら n_ctx。KV キャッシュと計算用のバッファはこの長さに比例するので、短い会話しか読まない処理
        (方向への射影の値・因果・配分)では VRAM が大きく空く(大きいモデルで VRAM からあふれて遅くなるのを避ける)。"""
        if need is None:
            return self.n_ctx
        if need > self.n_ctx:
            raise ValueError(f"{need} トークンの列が n_ctx={self.n_ctx} に入りません")
        return min(self.n_ctx, max(256, -(-int(need) // 256) * 256))

    def probe_ctx(self, capture: Capture, *, logits_all: bool = False, need: int | None = None) -> _Ctx:
        """cb_eval つきコンテキスト(1 個だけ保持)。別の Capture を渡すと作り直す。need(読ませる最長の列のトークン数)を
        渡すと、その長さに合わせた小さいコンテキストにする(足りなければ大きく作り直し、2 倍より大きければ小さく作り直す)。"""
        want = self.fit_ctx(need)
        c = self._probe
        if c is not None and (c.capture is not capture or self._probe_logits_all != logits_all or c.n_ctx < want
                              or (need is not None and c.n_ctx > 2 * want)):
            c.free()
            c = self._probe = None
        if c is None:
            ub = min(self.probe_ubatch, want)
            self._probe = self._new_ctx(n_ctx=want, n_batch=ub, n_ubatch=ub, n_seq_max=1,
                                        capture=capture, logits_all=logits_all)
            self._probe_logits_all = logits_all
        return self._probe

    def attn_probe_ctx(self, capture: Capture, *, need: int | None = None) -> _Ctx:
        """flash attention を切った cb_eval つきコンテキスト(CHANGE-04 B)。attention パターン kq_soft_max-L は
        flash attention が無効のときだけグラフに現れる(llama-graph.cpp build_attn_mha)。1 個だけ保持し、
        別の Capture を渡すと作り直す。通常の probe ctx とは別に持つ(VRAM を食うので使い終わったら free_attn_probe)。"""
        # attention の捕捉は 1 本 probe_ubatch トークンまでなので、長さはそれ(か need)で足りる。flash attention を切ると
        # attention の行列(ubatch × 長さ × ヘッド数)をそのまま持つので、n_ctx のまま作ると大きいモデルでは VRAM を大きく食う
        want = self.fit_ctx(min(self.n_ctx, self.probe_ubatch) if need is None else need)
        c = self._attn_probe
        if c is not None and (c.capture is not capture or c.n_ctx < want):
            c.free()
            c = self._attn_probe = None
        if c is None:
            ub = min(self.probe_ubatch, want)
            self._attn_probe = self._new_ctx(n_ctx=want, n_batch=ub, n_ubatch=ub, n_seq_max=1,
                                             capture=capture, logits_all=False, flash_attn=False)
        return self._attn_probe

    def free_attn_probe(self) -> None:
        if self._attn_probe is not None:
            self._attn_probe.free()
            self._attn_probe = None

    def free_steer(self) -> None:
        """生成用のコンテキスト(チャット・eval が作り、残しておくもの)を解放する。生成しない長い処理(方向への射影の値・
        因果・配分)の前に呼んで VRAM を空ける。次に生成するときに作り直す。"""
        if self._steer is not None:
            self._steer.free()
            self._steer = None

    # --- chat template / tokenize ---------------------------------------------------------------

    def render_chat(self, messages: list[dict], *, enable_thinking: bool | None = None,
                    add_generation_prompt: bool = True, template: str | None = None) -> str:
        """enable_thinking を省くと、thinking() の中ならその値、外なら False(gne の既定: 思考なしで描く)。"""
        if enable_thinking is None:
            enable_thinking = bool(getattr(self, "think_default", False))
        tpl = template or self.chat_template
        if not tpl:
            raise ValueError("GGUF に tokenizer.chat_template がありません(configs/templates で上書きしてください)")
        if any(isinstance(m.get("content"), list) for m in messages):     # 部品の content(音声は MARKER の文字に)
            from .media import normalize
            messages = normalize(messages)[0]
        return render_template(tpl, messages, enable_thinking=enable_thinking,
                               add_generation_prompt=add_generation_prompt,
                               bos_token=self.token_text(C.llama_vocab_bos(self.vocab)),
                               eos_token=self.token_text(C.llama_vocab_eos(self.vocab)), **self.template_vars)

    @contextlib.contextmanager
    def thinking(self, on: bool | None, effort=None):
        """この中だけ、チャットテンプレートを思考ありで描く(enable_thinking を省いた render_chat・chat_ids・tokenize_prompt の
        呼び出し全部。<think> を開いた形)。effort はテンプレートに渡す reasoning_effort(None は既定)。on が None なら何もしない。
        方向づくり・部品の順位づけ・確かめ・配分・応答の確かめ・評価・会話を同じ描き方でそろえるために使う(think.py)。"""
        if on is None:
            yield
            return
        from .think import record, template_thinks
        prev, prev_ctx = getattr(self, "think_default", False), getattr(self, "think_ctx", None)
        self.think_default = bool(on)
        self.think_ctx = (bool(on), effort if on else None)      # 入口で決めた描き方(Scorer などが方向の記録より優先する)
        rec = {"on": bool(on), "effort": effort if on else None} if template_thinks(self.chat_template) else None
        try:
            with record(rec):                                     # この間に保存するレシピに描き方を書く(Recipe.save)
                if on and effort is not None:
                    with self.with_template_vars(reasoning_effort=effort):
                        yield
                else:
                    yield
        finally:
            self.think_default, self.think_ctx = prev, prev_ctx

    @contextlib.contextmanager
    def with_template_vars(self, **kw):
        """この中だけ、チャットテンプレートに変数を渡す(None の値は渡さない。例: reasoning_effort)。抜けると元に戻す。"""
        prev = self.template_vars
        self.template_vars = {**prev, **{k: v for k, v in kw.items() if v is not None}}
        try:
            yield
        finally:
            self.template_vars = prev

    def tokenize(self, text: str, *, add_special: bool = False, parse_special: bool = True) -> list[int]:
        b = text.encode("utf-8")
        n = C.llama_tokenize(self.vocab, b, len(b), None, 0, add_special, parse_special)
        n = -n if n < 0 else n
        arr = (C.llama_token * max(n, 1))()
        m = C.llama_tokenize(self.vocab, b, len(b), arr, n, add_special, parse_special)
        if m < 0:
            raise RuntimeError("llama_tokenize に失敗しました")
        return list(arr[:m])

    def tokenize_prompt(self, text: str) -> list[int]:
        """§5.7: 描画済みテンプレートを add_special=False, parse_special=True でトークン化し、
        モデルが BOS を要求し先頭が BOS でなければ前置する(テンプレートに BOS 文字列があれば二重にしない)。"""
        return self._with_bos(self.tokenize(text, add_special=False, parse_special=True))

    def _with_bos(self, ids: list[int]) -> list[int]:
        if C.llama_vocab_get_add_bos(self.vocab):
            bos = C.llama_vocab_bos(self.vocab)
            if not ids or ids[0] != bos:
                ids.insert(0, bos)
        return ids

    # --- audio input (media.py) -----------------------------------------------------------------

    @property
    def media(self):
        if self._media is None:
            from .media import Media, find_mmproj
            from .steer import GneError
            path = self.mmproj or find_mmproj(self.path)
            if path is None or not path.exists():
                raise GneError("NO_MMPROJ", "音声を入れるには mmproj が要ります",
                               "--mmproj(環境変数 GNE_MMPROJ)で mmproj-*.gguf を渡すか、モデルと同じフォルダに置いてください")
            self._media = Media(self, path)
        return self._media

    def chat_ids(self, messages: list[dict], *, add_generation_prompt: bool = True) -> list[int]:
        """会話をプロンプトのトークンにする。音声の部品があれば mmproj でエンコードし、その区間は負の番号(置き場所)。"""
        from .media import normalize
        msgs, audios = normalize(messages)
        text = self.render_chat(msgs, add_generation_prompt=add_generation_prompt)
        if not audios:
            return self.tokenize_prompt(text)
        return self._with_bos(self.media.tokenize(text, audios))

    def _is_dry_breaker(self, tok: int) -> bool:
        """DRY の区切り: 改行・「:」・「"」・「*」を含むトークン、制御トークン(<|im_start|> など)、音声の置き場所。"""
        if tok < 0:
            return True
        cache = self.__dict__.setdefault("_dry_brk", {})
        if tok not in cache:
            attr = C.llama_vocab_get_attr(self.vocab, tok)
            cache[tok] = bool(attr & C.LLAMA_TOKEN_ATTR_CONTROL) or any(b in self.token_text(tok) for b in DRY_BREAKERS)
        return cache[tok]

    def _dry_breakers(self, seq: np.ndarray) -> np.ndarray:
        return np.fromiter((self._is_dry_breaker(int(t)) for t in seq), bool, seq.size)

    def audio_out_tokens(self) -> list[int]:
        """音声で返し始めるトークン(<|audio_start|> など)。gne は文だけ返すので、音声の入力があるときは禁じる。"""
        from .media import AUDIO_OUT_TOKENS
        out = []
        for t in AUDIO_OUT_TOKENS:
            ids = self.tokenize(t, parse_special=True)
            if len(ids) == 1:
                out.append(ids[0])
        return out

    def detokenize(self, ids: list[int], *, special: bool = False) -> str:
        if not ids:
            return ""
        if min(ids) < 0:                        # 音声の置き場所は「<audio>」1 つにまとめて書く
            out, run = [], []
            for t in ids:
                if t < 0:
                    if run:
                        out.append(self.detokenize(run, special=special))
                        run = []
                    if not out or out[-1] != "<audio>":
                        out.append("<audio>")
                else:
                    run.append(t)
            if run:
                out.append(self.detokenize(run, special=special))
            return "".join(out)
        arr = (C.llama_token * len(ids))(*ids)
        cap = max(64, len(ids) * 16)
        while True:
            buf = ctypes.create_string_buffer(cap)
            n = C.llama_detokenize(self.vocab, arr, len(ids), buf, cap, False, special)
            if n >= 0:
                return buf.raw[:n].decode("utf-8", "replace")
            cap = -n + 1

    def token_bytes(self, tok: int) -> bytes:
        """トークンの生のバイト列(UTF-8 の途中で切れていることがある。逐次表示は増分デコーダで)。"""
        if tok < 0:
            return b"<audio>"
        buf = ctypes.create_string_buffer(256)
        n = C.llama_token_to_piece(self.vocab, tok, buf, len(buf), 0, False)
        return buf.raw[:max(n, 0)]

    def token_text(self, tok: int, *, special: bool = True) -> str:
        if tok < 0:
            return "<audio>"
        buf = ctypes.create_string_buffer(256)
        n = C.llama_token_to_piece(self.vocab, tok, buf, len(buf), 0, special)
        return buf.raw[:max(n, 0)].decode("utf-8", "replace")

    def is_eog(self, tok: int) -> bool:
        return bool(C.llama_vocab_is_eog(self.vocab, tok))

    # --- control vector / memory ----------------------------------------------------------------

    def set_cvec(self, ctx: _Ctx, vectors: dict[int, np.ndarray] | None, *,
                 layer_range: tuple[int, int] | None = None) -> None:
        """層 L(本ツールの番号 = l_out-L)の出力残差にベクトルを足す。None / 空で解除。

        常に全層分 (n_layer-1)*n_embd のゼロ埋めバッファを渡す(§5.3 の古いデータ対策)。
        layer_range を渡すと il_start/il_end をその範囲に固定する(§10 4(a))。"""
        if vectors and self.inkling is not None:
            from .inkling import refuse
            raise refuse(self.inkling, "control vector(残差に方向を足す押し方)")
        if vectors and not self.cvec_supported:
            raise GneError("ARCH_UNSUPPORTED", f"{self.arch} のグラフは control vector を読みません。足しても何も起きないので止めました。"
                           "gain・射影(proj)・ablate は LoRA で動きます")
        if vectors and self.loop is not None:
            bad = sorted(int(L) for L, v in vectors.items() if self.loop.inner(int(L)) and np.any(v))
            if bad and not self.loop_cvec_reaches():
                ok = [L for L in range(self.n_layer) if not self.loop.inner(L)]
                raise GneError("ARCH_UNSUPPORTED",
                               f"層 {', '.join(map(str, bad[:8]))}{' …' if len(bad) > 8 else ''} は残差が 2 本の流れの中の層です。この llama.cpp は"
                               "そこに足した control vector を次の層に渡さないので、足しても何も起きません(止めました)",
                               f"効くのは層 {', '.join(map(str, ok))} です。2 本の中の層にも足すには、2 本の流れの両方に足す llama.cpp が要ります"
                               "(GuideboardLabs 版なら third_party/sensenova-loop/guideboardlabs の 0001。公式版は最初から両方に足す。"
                               "docs/sensenova_loop.md)")
        if not vectors:
            rc = C.llama_set_adapter_cvec(ctx.ptr, None, 0, self.n_embd, -1, -1)
        else:
            buf, il_start, il_end = cvec_buffer(self.n_layer, self.n_embd, vectors)
            if layer_range is not None:
                il_start, il_end = layer_range
            ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = C.llama_set_adapter_cvec(ctx.ptr, ptr, buf.size, self.n_embd, il_start, il_end)
        if rc != 0:
            raise RuntimeError(f"llama_set_adapter_cvec が失敗しました (rc={rc})")

    def loop_graph(self) -> dict:
        """同じ層を 2 回実行する arch のグラフを、小さい文脈で 1 回だけ調べて覚える。
        flavor: official(OpenSenseNova/llama.cpp。2 本の流れの入力に mhc_input の名前)/ guideboardlabs(GuideboardLabs 版。
        mhc_ffn_merged の名前)。inner_l_out: 2 本の中の層のグラフに、連続した l_out(2 本の平均)があるか。公式の改造版は、手を
        入れないと 2 本の中の層の l_out をグラフから外す(third_party/sensenova-loop/official の 0001 で残す)。GuideboardLabs 版は、
        l_out が片方の流れの view なら手を入れていないもの、2 本の平均なら guideboardlabs の 0001 を当てたもの。"""
        if self.loop is None:
            return {"flavor": None, "inner_l_out": True}
        if self._loop_graph is None:
            L = self.loop.lo1 + 1
            cap = Capture(lambda n: n == f"l_out-{L}")
            cap.raw_names = True                 # 名前を付け替えずに、グラフの l_out そのものを見る
            cap.record_names = True
            ctx = self._new_ctx(n_ctx=256, n_batch=32, n_ubatch=32, n_seq_max=1, capture=cap, logits_all=False)
            try:
                cap.reset()
                ids = self._with_bos(self.tokenize("Hello there.")) or [0]
                self._decode(ctx, [(t, i, 0, i == len(ids) - 1) for i, t in enumerate(ids[:16])])
                got = cap.take()
            finally:
                ctx.free()
            seen = set(cap.seen)
            flavor = ("official" if f"mhc_input-{L}" in seen else "guideboardlabs" if f"mhc_ffn_merged-{L}" in seen else "unknown")
            self._loop_graph = {"flavor": flavor, "inner_l_out": f"l_out-{L}" in got}
        return dict(self._loop_graph)

    def loop_cvec_reaches(self) -> bool:
        """同じ層を 2 回実行する arch で、2 本の流れの中の層に足した control vector が次の層に届くグラフか。公式の改造版は
        2 本の流れの両方に足す。GuideboardLabs 版は、グラフの l_out が 2 本の平均(連続したテンソル)なら両方に足すように直した
        llama.cpp、片方の流れの view なら届かない元の llama.cpp。mHC の無いループ(nanbeige)は常に届く。"""
        if self.loop is None or not self.loop.has_mhc:
            return True
        if self._loop_cvec is None:
            g = self.loop_graph()
            self._loop_cvec = g["flavor"] == "official" or g["inner_l_out"]
        return bool(self._loop_cvec)

    def loop_inner_resid(self) -> bool:
        """2 本の流れの中の層(4〜26・28〜50)の残差 l_out を読めるか。GuideboardLabs 版は混ぜ合わせの値から作れるのでいつも読める。"""
        if self.loop is None or not self.loop.has_mhc:
            return True
        g = self.loop_graph()
        return g["flavor"] != "official" or g["inner_l_out"]

    def loop_runtime_names(self) -> bool:
        """同じ層を 2 回実行する arch で、この llama.cpp が 2 回目の層の重みに別のテンソル名(blk.<2 回目の層>.*)を持つか。
        小さい LoRA(中身 0)を読み込めるかで調べて覚える。元の llama.cpp は 2 回目の層が 1 回目と同じ名前なので読めない。"""
        if self.loop is None:
            return False
        if self._loop_names is None:
            import tempfile

            from gguf import GGUFWriter
            L = self.loop.lo2
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "probe.lora.gguf"
                w = GGUFWriter(str(p), arch=self.arch)
                w.add_type("adapter")
                w.add_string("adapter.type", "lora")
                n_ff = int(self.meta_str(f"{self.arch}.feed_forward_length") or 0)
                w.add_tensor(f"blk.{L}.ffn_up.weight.lora_a", np.zeros((1, self.n_embd), np.float32))
                w.add_tensor(f"blk.{L}.ffn_up.weight.lora_b", np.zeros((n_ff, 1), np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                a = C.llama_adapter_lora_init(self.model, str(p).encode())
                self._loop_names = bool(a)
                if a:
                    C.llama_adapter_lora_free(a)
        return bool(self._loop_names)

    def lora(self, path: str | Path):
        """LoRA アダプタ GGUF を読み込む(同じファイルは 1 回だけ)。"""
        if self.inkling is not None and not self.allow_lora_trial:
            from .inkling import refuse
            raise refuse(self.inkling, "LoRA(重みの書き換え)")
        key = str(Path(path).resolve())
        a = self._loras.get(key)
        if a is None:
            load = key
            if self.loop is not None:
                # 同じ層を 2 回実行する arch: ファイルに記録された当て方(記録が無ければ shared = 両方の回に当てる)で読む
                from .loop import PER_VISIT_FIX, lora_both_visits, lora_loop_edits, per_visit_refusal
                mode = lora_loop_edits(key) or "shared"
                names = self.loop_runtime_names()
                if mode == "per_visit" and not names:
                    raise GneError("ARCH_UNSUPPORTED", per_visit_refusal(f"LoRA {Path(path).name} "), PER_VISIT_FIX)
                if mode == "shared" and names:
                    # 2 回目の層に別の名前がある llama.cpp: 1 回目の層のテンソルを 2 回目の名前にも写して、両方の回に当てる
                    load = key + ".both-visits.gguf"
                    lora_both_visits(key, load, self.loop)
                    self._lora_alias[key] = load
            a = C.llama_adapter_lora_init(self.model, load.encode())
            if not a:
                raise RuntimeError(f"LoRA {path} を読み込めません(arch やテンソルの形が合っているか)")
            self._loras[key] = a
        return a

    def _kept_ctxs(self) -> list[_Ctx]:
        return [c for c in (self._steer, self._probe, self._attn_probe) if c is not None]

    def set_base_lora(self, entries) -> None:
        """土台の LoRA を決める(entries: [{"path", "scale", "sha256"}] か [(パス, 倍率)]。空で外す)。
        どのコンテキストにも常時適用し、set_lora はその上に重ねる。"""
        new, info = [], []
        for x in entries or []:
            pth, sc, sha = (x["path"], x["scale"], x.get("sha256")) if isinstance(x, dict) else (x[0], x[1], None)
            key = str(Path(pth).resolve())
            self.lora(key)
            new.append((key, float(sc)))
            info.append({"path": key, "scale": float(sc), "sha256": sha})
        old = [p_ for p_, _ in self.base_loras]
        self.base_loras, self.base_info = new, info
        for c in self._kept_ctxs():
            self.set_lora(c, None)
        for p_ in old:
            if p_ not in {k for k, _ in new}:
                self.drop_lora(p_)

    @contextlib.contextmanager
    def without_base_lora(self):
        """土台の LoRA を一時的に外す。"""
        saved, info = self.base_loras, self.base_info
        if not saved:
            yield
            return
        self.base_loras, self.base_info = [], []
        for c in self._kept_ctxs():
            self.set_lora(c, None)
        try:
            yield
        finally:
            self.base_loras, self.base_info = saved, info
            for c in self._kept_ctxs():
                self.set_lora(c, None)

    def base_lora_tag(self) -> str:
        """土台の LoRA があるときの識別子(ファイルの sha256 と倍率から。無ければ "")。"""
        if not self.base_info:
            return ""
        import hashlib
        key = json.dumps([[x.get("sha256") or x["path"], x["scale"]] for x in self.base_info])
        return "-base" + hashlib.sha256(key.encode()).hexdigest()[:12]

    def drop_lora(self, path: str | Path) -> bool:
        """読み込んだ LoRA を解放する(因果スクリーニングのように一時的な LoRA を何百個も当てるとき、CHANGE-06)。
        先に全コンテキストからアダプタを外す。読み込んでいなければ False。"""
        key = str(Path(path).resolve())
        a = self._loras.pop(key, None)
        if a is None:
            return False
        for c in self._kept_ctxs():
            if self.base_loras:
                self.set_lora(c, None)
            else:
                C.llama_set_adapters_lora(c.ptr, None, 0, None)
        C.llama_adapter_lora_free(a)
        alias = self._lora_alias.pop(key, None)
        if alias is not None:
            Path(alias).unlink(missing_ok=True)
        return True

    def set_lora(self, ctx: _Ctx, loras: list[tuple[str | Path, float]] | None) -> None:
        """コンテキストに LoRA アダプタを当てる([(パス, 倍率)])。None / 空で外す。土台の LoRA(base_loras)があれば、いつもその上に重ねる。"""
        loras = list(self.base_loras) + list(loras or [])
        if not loras:
            rc = C.llama_set_adapters_lora(ctx.ptr, None, 0, None)
        else:
            ptrs = [self.lora(p) for p, _ in loras]
            arr = (C.llama_adapter_lora_p_ctypes * len(ptrs))(*ptrs)
            sc = (ctypes.c_float * len(ptrs))(*[float(x) for _, x in loras])
            rc = C.llama_set_adapters_lora(ctx.ptr, arr, len(ptrs), sc)
        if rc != 0:
            raise RuntimeError(f"llama_set_adapters_lora が失敗しました (rc={rc})")

    def clear_memory(self, ctx: _Ctx) -> None:
        C.llama_memory_clear(C.llama_get_memory(ctx.ptr), True)

    # --- evaluation -----------------------------------------------------------------------------

    def _decode(self, ctx: _Ctx, items: list[tuple[int, int, int, bool]]) -> None:
        """items: (token, pos, seq_id, want_logits)。負の token は音声の置き場所(media.py)で、その並びは埋め込みとして
        別の llama_decode にする。分けたときは各回の logits を ctx.split_logits に写し、_logits が items の番号で返す。"""
        ctx.split_logits = None
        runs, a = [], 0
        for k in range(1, len(items) + 1):
            if k == len(items) or (items[k][0] < 0) != (items[a][0] < 0):
                runs.append((a, k))
                a = k
        if len(runs) <= 1:
            self._decode_run(ctx, items)
            return
        saved: dict[int, np.ndarray] = {}
        for a, k in runs:
            part = items[a:k]
            self._decode_run(ctx, part)
            for j, it in enumerate(part):
                if it[3]:
                    saved[a + j] = self._logits(ctx, j)
        ctx.split_logits = saved

    def _decode_run(self, ctx: _Ctx, items: list[tuple[int, int, int, bool]]) -> None:
        embd = items[0][0] < 0
        non_causal = False
        if embd:
            m = self.media
            b = ctx.embd_batch(m.n_embd)
            flat = np.ctypeslib.as_array(b.embd, shape=(ctx.n_batch * m.n_embd,))
            for k, (tok, _, _, _) in enumerate(items):
                row, nc = m.row(tok)
                flat[k * m.n_embd:(k + 1) * m.n_embd] = row
                non_causal |= nc
            if non_causal and len(items) > ctx.n_ubatch:
                raise RuntimeError(f"非因果の音声の区間({len(items)})が n_ubatch({ctx.n_ubatch})に収まりません")
        else:
            b = ctx.batch
        for k, (tok, pos, sid, lg) in enumerate(items):
            if not embd:
                b.token[k] = tok
            b.pos[k] = pos
            b.n_seq_id[k] = 1
            b.seq_id[k][0] = sid
            b.logits[k] = 1 if lg else 0
        b.n_tokens = len(items)
        if non_causal:
            C.llama_set_causal_attn(ctx.ptr, False)
        try:
            rc = C.llama_decode(ctx.ptr, b)
        finally:
            if non_causal:
                C.llama_set_causal_attn(ctx.ptr, True)
        if ctx.capture is not None:
            ctx.capture.end_step()
        if rc != 0:
            raise RuntimeError(f"llama_decode が失敗しました (rc={rc})")

    def _logits(self, ctx: _Ctx, i: int) -> np.ndarray:
        if ctx.split_logits is not None:
            return ctx.split_logits[i].copy()
        ptr = C.llama_get_logits_ith(ctx.ptr, i)
        if not ptr:
            raise RuntimeError(f"logits[{i}] がありません")
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def prefill(self, ctx: _Ctx, seqs: list[list[int]], *, logits_all: bool = False, pos0: int = 0) -> PrefillResult:
        """複数シーケンスを評価し、各 seq の最終位置ロジットを返す。メモリは呼び出し側で clear しておく。

        steer ctx: 全 seq を seq_id 0.. で 1 バッチに詰める(n_batch を超えたら分割)。
        probe ctx: 1 seq ずつ(seq の間で memory を clear)、n_ubatch 以下に切って評価する。
        pos0: 先頭トークンの位置。1 本のプロンプトを区切って評価するとき(§6.15 の位置別ステアリング)に、
        続きの区間を前の区間の後ろに置くために使う(その間は clear しない)。"""
        if not seqs or any(len(s) == 0 for s in seqs):
            raise ValueError("空のシーケンスがあります")
        last = np.empty((len(seqs), self.n_vocab), dtype=np.float32)
        all_logits = [np.empty((len(s), self.n_vocab), dtype=np.float32) for s in seqs] if logits_all else None
        n_tok = sum(len(s) for s in seqs)

        if ctx.capture is not None:
            ctx.capture.reset()
            for si, s in enumerate(seqs):
                if si:
                    self.clear_memory(ctx)
                for c0 in range(0, len(s), ctx.n_ubatch):
                    chunk = s[c0:c0 + ctx.n_ubatch]
                    items = [(t, pos0 + c0 + j, 0, logits_all or c0 + j == len(s) - 1) for j, t in enumerate(chunk)]
                    self._decode(ctx, items)
                    if logits_all:
                        for j in range(len(chunk)):
                            all_logits[si][c0 + j] = self._logits(ctx, j)
                    if c0 + len(chunk) == len(s):
                        last[si] = self._logits(ctx, len(chunk) - 1)
            return PrefillResult(last, all_logits, n_tok)

        if len(seqs) > ctx.n_seq_max:
            raise ValueError(f"シーケンス数 {len(seqs)} が n_seq_max={ctx.n_seq_max} を超えています")
        flat = [(t, pos0 + p, si, logits_all or p == len(s) - 1) for si, s in enumerate(seqs) for p, t in enumerate(s)]
        for c0 in range(0, len(flat), ctx.n_batch):
            chunk = flat[c0:c0 + ctx.n_batch]
            self._decode(ctx, chunk)
            for j, (_, p, si, lg) in enumerate(chunk):
                if not lg:
                    continue
                lo = self._logits(ctx, j)
                if logits_all:
                    all_logits[si][p - pos0] = lo
                if p - pos0 == len(seqs[si]) - 1:
                    last[si] = lo
        return PrefillResult(last, all_logits, n_tok)

    def token_logprobs(self, ctx: _Ctx, ids: list[int], *, chunk: int = 256) -> np.ndarray:
        """teacher-forced: i = 0..len−2 について log p(ids[i+1] | ids[:i+1])。1 本のシーケンスを chunk ずつ評価する
        (全位置のロジットを一度に持たないように、行ごとに logsumexp を取って捨てる)。§6.14 の ppl 用。"""
        if ctx.capture is not None:
            raise ValueError("token_logprobs は steer ctx で使ってください")
        self.clear_memory(ctx)
        n = len(ids) - 1
        out = np.empty(max(n, 0), dtype=np.float64)
        for c0 in range(0, n, chunk):
            part = ids[c0:min(c0 + chunk, n)]
            self._decode(ctx, [(t, c0 + j, 0, True) for j, t in enumerate(part)])
            for j in range(len(part)):
                lo = self._logits(ctx, j)
                m = lo.max()
                out[c0 + j] = float(lo[ids[c0 + j + 1]] - (m + np.log(np.exp(lo - m).sum())))
        return out

    def generate_greedy(self, ctx: _Ctx, seqs: list[list[int]], *, max_tokens: int = 128, top_k: int = 5,
                        stop_on_eog: bool = True, prefilled: PrefillResult | None = None,
                        on_token: Callable[[int, int], None] | None = None,
                        schedule: Callable[[int, list[Rollout]], object] | None = None,
                        sampling: Sampling | None = None, ban: list[int] | None = None) -> list[Rollout]:
        """バッチ貪欲生成。prefilled が無ければ clear_memory → prefill から始める。
        sampling を渡すとサンプリングで選ぶ(シーケンスごとに seed + 番号の乱数。logprob と top-k は素のロジットのまま)。
        on_token(シーケンス番号, トークン) は EOG 以外のトークンが決まるたびに呼ばれる(逐次表示用)。
        schedule(step, rollouts) は step 番目のトークンが決まった後、それを decode する前に呼ばれ、
        control vector を付け替える(§6.15)。KEEP を返せばそのまま、None で解除、dict で差し替え。
        control vector はコンテキスト単位なので、schedule を使うときはシーケンスを 1 本にする。
        ban のトークンは選ばない(音声の入力があるとき、音声で返し始めるトークンを禁じる。logprob・top-k も禁じた後)。"""
        if ctx.capture is not None:
            raise ValueError("generate_greedy は steer ctx で使ってください")
        if schedule is not None and len(seqs) != 1:
            raise ValueError("schedule はシーケンス 1 本のときだけ使えます")
        if prefilled is None:
            self.clear_memory(ctx)
            prefilled = self.prefill(ctx, seqs)
        outs = [Rollout(prompt_ids=list(s)) for s in seqs]
        rngs = [np.random.default_rng([sampling.seed, i]) for i in range(len(seqs))] if sampling else None
        dry = sampling is not None and sampling.dry_multiplier > 0
        if dry:
            hist = [np.asarray(s, np.int64) for s in seqs]
            brk = [self._dry_breakers(h) for h in hist]
        pos = [len(s) for s in seqs]
        active = list(range(len(seqs)))
        cur = prefilled.logits
        for step in range(max_tokens):
            if ban:
                cur[:, ban] = -np.inf
            # 全語彙の log-softmax 配列は作らず、行ごとの logsumexp と生ロジットの top-k だけを使う
            m = cur.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(cur - m).sum(axis=1, keepdims=True))
            toks = cur.argmax(axis=1)
            top = np.argpartition(cur, -top_k, axis=1)[:, -top_k:]
            vals = np.take_along_axis(cur, top, axis=1)
            order = np.argsort(-vals, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            top_lp = np.take_along_axis(vals, order, axis=1) - lse
            nxt = []
            for row, si in enumerate(active):
                r = outs[si]
                pen = dry_penalties(hist[si], brk[si], sampling.dry_multiplier, sampling.dry_base,
                                    sampling.dry_allowed_length) if dry else None
                tok = int(toks[row]) if sampling is None else sampling.pick(cur[row], set(r.token_ids), rngs[si], pen)
                r.token_ids.append(tok)
                if dry:
                    hist[si] = np.append(hist[si], tok)
                    brk[si] = np.append(brk[si], self._is_dry_breaker(tok))
                r.logprob.append(float(cur[row, tok] - lse[row, 0]))
                r.top_ids.append(top[row].tolist())
                r.top_lps.append(top_lp[row].tolist())
                if stop_on_eog and self.is_eog(tok):
                    r.finish = "eog"
                else:
                    nxt.append((si, tok))
                    if on_token is not None:
                        on_token(si, tok)
            if not nxt or step == max_tokens - 1:
                break
            if schedule is not None:
                vecs = schedule(step, outs)
                if vecs is not KEEP:
                    self.set_cvec(ctx, vecs)
            self._decode(ctx, [(tok, pos[si], si, True) for si, tok in nxt])
            cur = np.stack([self._logits(ctx, j) for j in range(len(nxt))])
            for si, _ in nxt:
                pos[si] += 1
            active = [si for si, _ in nxt]
        for r in outs:
            ids = r.token_ids[:-1] if r.finish == "eog" else r.token_ids
            r.text = self.detokenize(ids)
        return outs

    def list_names(self, ids: list[int], layer: int | None = None) -> set[str]:
        """cb_eval で観測できるテンソル名(probe ctx で 1 回 prefill)。layer を渡すとその層の名前だけ。"""
        if self.inkling is not None and not self.allow_names:
            # Inkling 2: 名前を調べた後に中間のテンソルを読む処理ばかりなので、ここで止める(gne probe --list-names だけが allow_names を立てる)
            from .inkling import refuse
            raise refuse(self.inkling, "中間のテンソルを読む処理(残差・ヘッド・ニューロン・専門家の値の捕捉)")
        if self._probe is not None and self._probe.n_ctx >= len(ids):
            ctx = self._probe                              # 既存の probe ctx があれば(長さが足りれば)作り直さずに使う
        else:
            cap = Capture()
            cap.names_only = True                          # 名前だけを見る(値は読まない。Inkling 2 でも使える、inkling.py)
            ctx = self.probe_ctx(cap, need=len(ids))
        cap = ctx.capture
        prev = cap._wanted
        cap.set_wanted(lambda n: False)
        cap.seen, cap.record_names = {}, True
        try:
            self.clear_memory(ctx)
            self.set_cvec(ctx, None)
            self.prefill(ctx, [ids])
        finally:
            cap.record_names = False
            cap.set_wanted(prev)
        names = set(cap.seen)
        if layer is not None:
            names = {n for n in names if n.endswith(f"-{layer}")}
        return names

    # --- misc -----------------------------------------------------------------------------------

    def system_info(self) -> str:
        return C.llama_print_system_info().decode("utf-8", "replace")

    @staticmethod
    def llama_cpp_version() -> str:
        return llama_cpp.__version__


# --- chat template ------------------------------------------------------------------------------

def _raise_exception(msg: str):
    raise jinja2.exceptions.TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class _GenerationTag(jinja2.ext.Extension):
    """HF transformers の {% generation %}…{% endgeneration %}(アシスタントの発話の範囲の印、LFM3 など)。中身をそのまま出す。"""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


IN_PROGRESS = "in_progress"     # reverse.turns が付ける印: この assistant の発話は書きかけの返事
THINK_OPEN = "<think>"


def render_template(template: str, messages: list[dict], *, enable_thinking: bool = False,
                    add_generation_prompt: bool = True, bos_token: str = "", eos_token: str = "",
                    **extra) -> str:
    """GGUF の tokenizer.chat_template(HF 形式の jinja2)を描画する。

    最後の発話に IN_PROGRESS の印があれば書きかけの返事として、それまでの会話の生成プロンプトの続きに、
    閉じずにそのまま置く。<think> で始まる文は thinking の途中として読む(テンプレートが開いた <think> と
    重ねない)。それ以外は返事の本文の途中(thinking なしなら空の think 欄の後ろ)。
    生成プロンプトなしの描画は、書きかけより前の会話だけを返す(書きかけは返事の区間に入る)。"""
    from .think import _hy_think_tokens
    hy_toks = _hy_think_tokens(template)
    think_open = hy_toks[0] if hy_toks is not None else THINK_OPEN
    if not enable_thinking and "reasoning_effort" not in extra and ("'no_think'" in template or '"no_think"' in template):
        extra = {**extra, "reasoning_effort": "no_think"}
    if messages and messages[-1].get(IN_PROGRESS):
        text = messages[-1]["content"]
        thinking = text.startswith(think_open)
        head = render_template(template, messages[:-1], enable_thinking=enable_thinking or thinking,
                               add_generation_prompt=add_generation_prompt, bos_token=bos_token,
                               eos_token=eos_token, **extra)
        if not add_generation_prompt:
            return head
        if thinking and head.rstrip().endswith(think_open):
            head = head.rstrip()[:-len(think_open)]
        return head + text
    return template_env().from_string(template).render(
        messages=messages, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
        bos_token=bos_token, eos_token=eos_token, **extra)


def template_env() -> "jinja2.Environment":
    """チャットテンプレートを描く jinja2 の環境(HF のテンプレートが使う tojson・raise_exception・strftime_now・generation)。"""
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                      extensions=["jinja2.ext.loopcontrols", _GenerationTag])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env
