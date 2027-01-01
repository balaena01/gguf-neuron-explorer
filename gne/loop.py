"""同じ層を 2 回実行するモデル(arch sensenova_loop、SenseNova-Loop-9B)の、実行順の層と保存されている層の対応。docs/sensenova_loop.md。

SenseNova-Loop は、保存されている 32 層のうち 4〜27 を 2 回続けて実行する(1 回の計算で 56 層分)。GGUF は実行順の 56 層で
宣言し(公式の GGUF は block_count = 57。最後の 1 つは MTP の層)、重みは 1 回目の層(blk.0〜27)と最後の 4 層(blk.52〜55)
だけを持つ。2 回目の層(blk.28〜51)は、
llama.cpp が読み込むときに 1 回目と同じテンソル(同じ名前)を指す。gne の層の番号は実行順(0〜55)で、グラフの捕捉の名前・
control vector の番号と同じ。2 回目の層 L の重みは、保存されている層 L − 24 の重み。

各回の中では残差が 2 本の流れになり(mHC: manifold-constrained hyper-connections)、層ごとのルーターが、どちらの流れを
どれだけ読むか・書くか・混ぜるかを決める。gne は 2 本の平均を残差として読む(回の出口で平均されるので、最終の出力に直結する)。

ここにあるのは GGUF のメタデータ(公式の {arch}.loop.* / {arch}.mhc.*、GuideboardLabs 版の {arch}.mhc.layer_kinds)だけで
決まる対応。重みの読み替えは weights.py、捕捉の名前は
capture.py、LoRA のテンソル名の写し替えは to_stored(下)。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .steer import GneError

ENTER, LEAVE, INSIDE = 1, 2, 4            # {arch}.mhc.layer_kinds の値(0 = 流れ 1 本の層、3 = 入って出る層)


@dataclass(frozen=True)
class LoopPlan:
    kinds: tuple[int, ...]                 # 層ごと: 0 = 流れ 1 本、1 = 2 本に入る、2 = 出る、4 = 2 本の中
    lo1: int                               # 1 回目の最初の層(実行順)
    lo2: int                               # 2 回目の最初の層
    shift: int                             # 2 回目の層 − 保存されている層(= lo2 − lo1)

    @property
    def hi1(self) -> int:
        """1 回目の最後の段(出口、27)。"""
        return self.lo2 - 1

    @property
    def hi2(self) -> int:
        return self.lo2 + self.shift

    @property
    def n_layer(self) -> int:
        return len(self.kinds)

    @property
    def has_mhc(self) -> bool:
        """2 本の流れ(mHC)を持つか。sensenova_loop は True、nanbeige(num_loops)の 1 本の流れのループは False。"""
        return any(self.kinds)

    def second(self, L: int) -> bool:
        """L が 2 回目の層(重みを 1 回目の層と共有する)か。"""
        return self.lo2 <= int(L) < self.hi2

    def stored(self, L: int) -> int:
        """L の重みを持つ層の番号(1 回目の層の実行順の番号。GGUF の blk.N の N)。"""
        L = int(L)
        return L - self.shift if self.second(L) else L

    def visit(self, L: int) -> int:
        """0 = 繰り返しの外、1 = 1 回目、2 = 2 回目。"""
        L = int(L)
        if self.lo1 <= L < self.lo2:
            return 1
        return 2 if self.second(L) else 0

    def twin(self, L: int) -> int | None:
        """同じ重みで実行されるもう一方の回の層(繰り返しの外なら None)。"""
        v = self.visit(L)
        return None if v == 0 else (int(L) + self.shift if v == 1 else int(L) - self.shift)

    def visits(self, L: int) -> list[int]:
        """保存されている層 stored(L) が実行される層(実行順)。繰り返しの外なら [L]。"""
        s = self.stored(L)
        return [s, s + self.shift] if self.visit(s) == 1 else [s]

    def inner(self, L: int) -> bool:
        """2 本の流れの中の層(入る層・中の層)。出る層は 2 本を平均した後に control vector が足されるので含めない。
        MTP の層(実行順の層の後ろに付く nextn の層)は含めない。"""
        L = int(L)
        return 0 <= L < len(self.kinds) and self.kinds[L] in (ENTER, INSIDE)

    def label(self, L: int) -> str:
        """表示: 'L30 = 層 6 の 2 回目'。繰り返しの外なら 'L3'。"""
        L, v = int(L), self.visit(L)
        if v == 0:
            return f"L{L}"
        return f"L{L} = 層 {self.stored(L)} の {v} 回目"

    def stored_name(self, name: str) -> str:
        """テンソル名 blk.<2 回目の層>.… を、重みを持つ層の名前 blk.<L − shift>.… にする(ほかはそのまま)。"""
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if not m or not self.second(int(m.group(1))):
            return name
        return f"blk.{int(m.group(1)) - self.shift}.{m.group(2)}"

    def to_dict(self) -> dict:
        return {"lo1": self.lo1, "lo2": self.lo2, "shift": self.shift, "hi2": self.hi2, "n_layer": self.n_layer,
                "kinds": list(self.kinds)}


def plan_from_kinds(kinds) -> LoopPlan | None:
    """{arch}.mhc.layer_kinds → LoopPlan。2 本の流れに入る層が 2 つ(1 回目と 2 回目の入口)でなければ None。"""
    if kinds is None:
        return None
    ks = tuple(int(x) for x in kinds)
    enters = [i for i, k in enumerate(ks) if k == ENTER]
    if len(enters) != 2:
        return None
    lo1, lo2 = enters
    shift = lo2 - lo1
    if lo2 + shift > len(ks):
        raise GneError("BAD_MODEL", f"mhc.layer_kinds の繰り返し(入口 {lo1}・{lo2})が層の数 {len(ks)} に収まりません")
    return LoopPlan(ks, lo1, lo2, shift)


def kinds_from_loop_keys(get, arch: str) -> list[int] | None:
    """公式の GGUF(OpenSenseNova/llama.cpp の変換)の {arch}.loop.start / end / count と {arch}.mhc.start / end から、
    実行順の層ごとの種類(layer_kinds と同じ 0 / 1 / 2 / 4)を作る。MTP の層({arch}.nextn_predict_layers)は数えない。
    鍵が無ければ None。2 回の繰り返しで、2 本の流れの範囲が繰り返しの範囲と同じものだけを扱う。"""
    start, end, count = (get(f"{arch}.loop.{k}") for k in ("start", "end", "count"))
    if start is None or end is None or count is None:
        return None
    start, end, count = int(start), int(end), int(count)
    m0, m1 = int(get(f"{arch}.mhc.start", start)), int(get(f"{arch}.mhc.end", end))
    n_exec = int(get(f"{arch}.block_count", 0) or 0) - int(get(f"{arch}.nextn_predict_layers", 0) or 0)
    if count != 2 or (m0, m1) != (start, end) or not 0 <= start < end <= n_exec - (end - start):
        raise GneError("BAD_MODEL", f"繰り返しの形(loop {start}〜{end} × {count}、mhc {m0}〜{m1}、層 {n_exec})は、gne が扱う形"
                       "(2 回、2 本の流れの範囲 = 繰り返しの範囲)ではありません")
    width = end - start
    kinds = []
    for il in range(n_exec):
        p = il if il < start else (start + (il - start) % width if il < end + width else il - width)
        inside = start <= il < end + width
        kinds.append(0 if not inside else ENTER if p == start else LEAVE if p == end - 1 else INSIDE)
    return kinds


def plan_from_num_loops(get, arch: str) -> LoopPlan | None:
    """全層をそのまま繰り返すモデル(nanbeige の {arch}.num_loops = 2。mHC なし・流れ 1 本)。
    GGUF の {arch}.block_count が物理層数で、実行順の層数は block_count × num_loops。"""
    n_loops = get(f"{arch}.num_loops")
    if n_loops is None or int(n_loops) != 2:
        return None
    n_phys = int(get(f"{arch}.block_count", 0) or 0) - int(get(f"{arch}.nextn_predict_layers", 0) or 0)
    if n_phys <= 0:
        return None
    return LoopPlan((0,) * (n_phys * 2), 0, n_phys, n_phys)


def plan_of(get, arch: str) -> LoopPlan | None:
    """GGUF のメタデータを読む関数 get(key) から。同じ層を 2 回実行する arch でなければ None。公式の GGUF の
    loop.* / mhc.* の鍵を先に見て、無ければ GuideboardLabs 版の GGUF の {arch}.mhc.layer_kinds、
    それも無ければ全層ループの {arch}.num_loops(nanbeige)を読む。"""
    if not arch:
        return None
    from .inkling import is_inkling
    if is_inkling(arch):                   # Inkling 2 の繰り返しは形が違う(inkling.py。gne はまだ中を扱わない)
        return None
    kinds = kinds_from_loop_keys(get, arch)
    plan = plan_from_kinds(kinds if kinds is not None else get(f"{arch}.mhc.layer_kinds"))
    return plan if plan is not None else plan_from_num_loops(get, arch)


def stored_tensor_name(weights, name: str) -> str:
    """LoRA に書くテンソル名: 2 回目の層の名前を、重みを持つ層の名前にする(回ごとの名前を持つ llama.cpp なら、そのまま)。"""
    plan = getattr(weights, "loop", None)
    if plan is None or getattr(weights, "per_visit_names", False):
        return name
    return plan.stored_name(name)


def to_stored(weights, tensors: dict[str, tuple[np.ndarray, np.ndarray]], *, warn=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """LoRA のテンソル {名前: (A, B)} の、2 回目の層の名前を重みを持つ層の名前に写す(llama.cpp の 2 回目の層は 1 回目と同じ
    テンソル名なので、2 回目の名前のままでは LoRA を読み込めない)。2 回目の名前を持つ llama.cpp(回ごとの名前、
    weights.per_visit_names)なら何もしない。同じテンソルに 2 つの編集が重なったら、同じ中身なら 1 つにし、違えば連結する
    (B₁A₁ + B₂A₂。足し合わせになるので、射影のように重ねがけの意味が違う編集は、作る側で保存されている層ごとにまとめておく)。"""
    plan = getattr(weights, "loop", None)
    if plan is None or getattr(weights, "per_visit_names", False):
        return tensors
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (A, B) in tensors.items():
        sname = plan.stored_name(name)
        if sname not in out:
            out[sname] = (A, B)
            continue
        A0, B0 = out[sname]
        if A0.shape == A.shape and B0.shape == B.shape and np.array_equal(A0, A) and np.array_equal(B0, B):
            continue
        from .headproj import merge_tensors
        out.update(merge_tensors({sname: (A0, B0)}, {sname: (A, B)}))
        if warn is not None:
            warn(f"{name} と {sname} は同じ重み(2 回の実行で共有)なので、2 つの編集を足し合わせて 1 つにしました")
    return out


def lora_both_visits(src, dst, plan: LoopPlan) -> int:
    """LoRA のファイル src の、1 回目の層のテンソル(blk.<1 回目の層>.*.lora_a / lora_b)を、2 回目の層の名前にも写したファイルを
    dst に書く(2 回目の層に別の名前を持つ llama.cpp で、重みの書き換えを両方の回に当てるため)。写したテンソルの数を返す。"""
    from gguf import GGUFReader, GGUFValueType, GGUFWriter
    r = GGUFReader(str(src))
    arch_f = r.fields["general.architecture"]
    w = GGUFWriter(str(dst), arch=bytes(arch_f.parts[arch_f.data[0]]).decode())
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture" or not f.types:
            continue
        t = f.types[0]
        if t == GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode(), GGUFValueType.STRING)
        elif t in (GGUFValueType.FLOAT32, GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.BOOL):
            w.add_key_value(f.name, f.parts[f.data[0]][0].item(), t)
    names = {t.name for t in r.tensors}
    n = 0
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data))
    for t in r.tensors:
        m = re.match(r"blk\.(\d+)\.(.+)$", t.name)
        if m and plan.visit(int(m.group(1))) == 1:
            twin = f"blk.{int(m.group(1)) + plan.shift}.{m.group(2)}"
            if twin not in names:
                w.add_tensor(twin, np.array(t.data))
                n += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return n


# --- 当て方の記録(shared = 両方の回に当てる / per_visit = 1 回目と 2 回目を別々に当てる) -------------------------------------
# レシピは loop_edits、LoRA のファイルは gne.loop_edits に記録する。記録の無い古いレシピ・LoRA は shared として読む。
# メモリの上だけで作ったレシピ(記録なし)は、そのときのセッションの当て方に従い、保存するときにそれを記録する。

LOOP_EDITS = ("shared", "per_visit")
LORA_KEY = "gne.loop_edits"
_SESSION = {"mode": None}


def set_session_mode(mode: str | None) -> None:
    """いまのセッションの当て方(同じ層を 2 回実行するモデルのときだけ。ほかは None)。レシピを保存するときの記録に使う。"""
    _SESSION["mode"] = mode


def session_mode() -> str | None:
    return _SESSION["mode"]


def lora_loop_edits(path) -> str | None:
    """LoRA のファイルに記録された当て方(無ければ None = shared として読む)。"""
    from gguf import GGUFReader
    try:
        f = GGUFReader(str(path)).fields.get(LORA_KEY)
    except Exception:
        return None
    if f is None or not f.data:
        return None
    v = bytes(f.parts[f.data[0]]).decode()
    return v if v in LOOP_EDITS else None


def per_visit_refusal(what: str) -> str:
    """回ごとに当てる指定を、2 回目の層に別の名前が無い llama.cpp で断るときの文。"""
    return (f"{what}は、1 回目と 2 回目に別々に当てる形(per_visit)ですが、この llama.cpp は 2 回目の層が 1 回目と同じテンソル名なので、"
            "片方の回だけに当てられません。")


INNER_RESID_WHY = ("この llama.cpp(公式の改造版 OpenSenseNova/llama.cpp、手を入れていないもの)は、2 本の流れの中の層"
                   "(繰り返しの各回の入口から出口の手前まで。実行順で 4〜26・28〜50)の残差をグラフに残さないので、そこを読む処理"
                   "(全部の層で方向を作る・基準層を探す・その層に FiSH を書くなど)はできません。")
INNER_RESID_FIX = ("gne の third_party/sensenova-loop/official/0001 を当ててビルドした llama.cpp を使ってください(残差と MLP の入力に名前を付けて"
                   "グラフに残すだけで、計算の結果は変わりません)。手を入れない llama.cpp で読めるのは、繰り返しの外の層"
                   "(0〜3・52〜55)と各回の出口(27・51)です(例: --score-layers loop)。GuideboardLabs 版の llama.cpp と GGUF なら、手を入れなくても読めます")

PER_VISIT_FIX = ("回ごとに探した結果は gne heads loop-merge で両方の回に当てる形(shared)のレシピに直すと、0002 を当てない llama.cpp で"
                 "使えます。回ごとに当てるには、使っている改造版に合う third_party/sensenova-loop/official か guideboardlabs の 0002 を"
                 "当ててビルドした llama.cpp が要ります。"
                 "回ごとに測る(--score-layers loop、--select-layer)のは、0002 が無くてもできます")


def twin_effect(s1: float, s2: float, c: float) -> tuple[float, float]:
    """同じヘッドの 2 つの射影 (I − s₂ r₂r₂ᵀ)(I − s₁ r₁r₁ᵀ) を続けて掛けたときの実効の強さ(r₁ 方向・r₂ 方向)。
    c = r₁·r₂。r₁ に沿った出力は (1 − s₁)(1 − s₂c²) 倍、r₂ に沿った出力は (1 − s₂)(1 − s₁c²) 倍になるので、
    実効の強さは 1 からそれを引いたもの(c = 1 なら どちらも s₁ + s₂ − s₁s₂)。"""
    return 1.0 - (1.0 - s1) * (1.0 - s2 * c * c), 1.0 - (1.0 - s2) * (1.0 - s1 * c * c)


# --- 弾性 K-loop モデル (arch dory2 / Nemotron-Labs Dory2.0 など) ------------------------------------------
# GGUF には保存層 (n_input + n_recurrent + n_output、Dory2.0-4B なら 14 + 24 + 14 = 52 層) がそのまま blk.0..51 として
# 並び、推論時に中央の recurrent ブロックを可変回数 K (例: 1..4) だけ繰り返す。
# 実行段数 n_exec(K) = n_input + K * n_recurrent + n_output (Dory2.0-4B: K=1→52, K=2→76, K=3→100, K=4→124)。
# LoRA / 焼き込みは保存層 blk.L に対する 1 回の編集で全 K ループへ同時に効く。

PATTERN_KIND = {
    "M": "deltaproduct",
    "*": "attention",
    "-": "ffn",
}


@dataclass(frozen=True)
class ElasticLoopPlan:
    arch: str
    n_input: int
    n_recurrent: int
    n_output: int
    max_loops: int
    default_loops: int
    layer_pattern: str = ""
    kv_cache_mode: str = ""
    has_input_mixing: bool = False
    adapter_rank: int = 0

    @property
    def n_stored(self) -> int:
        return self.n_input + self.n_recurrent + self.n_output

    @property
    def rec_start(self) -> int:
        return self.n_input

    @property
    def rec_end(self) -> int:
        return self.n_input + self.n_recurrent

    def _check_k(self, k: int | None) -> int:
        kk = self.default_loops if k is None else int(k)
        if not 1 <= kk <= self.max_loops:
            raise GneError("BAD_ARGS", f"{self.arch}: ループ回数 K={kk} は 1..{self.max_loops} の範囲です")
        return kk

    def n_exec(self, k: int | None = None) -> int:
        kk = self._check_k(k)
        return self.n_input + kk * self.n_recurrent + self.n_output

    def segment(self, stored_L: int) -> str:
        L = int(stored_L)
        if not 0 <= L < self.n_stored:
            raise GneError("BAD_ARGS", f"{self.arch}: 保存層 {L} は範囲外です (0..{self.n_stored - 1})")
        if L < self.n_input:
            return "input"
        if L < self.rec_end:
            return "recurrent"
        return "output"

    def is_recurrent(self, stored_L: int) -> bool:
        L = int(stored_L)
        return self.n_input <= L < self.rec_end

    def layer_kind(self, stored_L: int) -> str:
        L = int(stored_L)
        if self.layer_pattern and 0 <= L < len(self.layer_pattern):
            return PATTERN_KIND.get(self.layer_pattern[L], self.layer_pattern[L])
        return ""

    def stored_of_step(self, step: int, k: int | None = None) -> int:
        kk = self._check_k(k)
        s = int(step)
        ne = self.n_exec(kk)
        if not 0 <= s < ne:
            raise GneError("BAD_ARGS", f"{self.arch}: 実行段 {s} は範囲外です (K={kk}: 0..{ne - 1})")
        if s < self.n_input:
            return s
        rec_total = kk * self.n_recurrent
        if s < self.n_input + rec_total:
            return self.n_input + ((s - self.n_input) % self.n_recurrent)
        return self.rec_end + (s - self.n_input - rec_total)

    def loop_of_step(self, step: int, k: int | None = None) -> int:
        """実行段が何回目のループか (input/output は 0、recurrent は 1..K)。"""
        kk = self._check_k(k)
        s = int(step)
        ne = self.n_exec(kk)
        if not 0 <= s < ne:
            raise GneError("BAD_ARGS", f"{self.arch}: 実行段 {s} は範囲外です (K={kk}: 0..{ne - 1})")
        if s < self.n_input or s >= self.n_input + kk * self.n_recurrent:
            return 0
        return (s - self.n_input) // self.n_recurrent + 1

    def steps_of(self, stored_L: int, k: int | None = None) -> list[int]:
        """保存層 stored_L が K ループ実行で通過する実行段番号の並び。"""
        kk = self._check_k(k)
        L = int(stored_L)
        seg = self.segment(L)
        if seg == "input":
            return [L]
        if seg == "recurrent":
            off = L - self.n_input
            return [self.n_input + j * self.n_recurrent + off for j in range(kk)]
        return [self.n_input + kk * self.n_recurrent + (L - self.rec_end)]

    def schedule(self, k: int | None = None) -> list[dict]:
        kk = self._check_k(k)
        out = []
        for s in range(self.n_exec(kk)):
            st = self.stored_of_step(s, kk)
            out.append({
                "step": s,
                "stored": st,
                "segment": self.segment(st),
                "loop": self.loop_of_step(s, kk),
                "kind": self.layer_kind(st),
            })
        return out

    def label(self, step: int, k: int | None = None) -> str:
        kk = self._check_k(k)
        st = self.stored_of_step(step, kk)
        lp = self.loop_of_step(step, kk)
        if lp == 0:
            return f"S{step} = blk.{st} ({self.segment(st)})"
        return f"S{step} = blk.{st} (loop {lp}/{kk})"

    def summary(self) -> str:
        return (
            f"{self.arch} (弾性 K-loop): 入力 {self.n_input} 層 (blk.0..{self.n_input - 1}) + "
            f"繰り返し {self.n_recurrent} 層 (blk.{self.rec_start}..{self.rec_end - 1}) × K(1〜{self.max_loops}, 既定 {self.default_loops}) + "
            f"出力 {self.n_output} 層 (blk.{self.rec_end}..{self.n_stored - 1}) = "
            f"保存 {self.n_stored} 層 / 実行 {self.n_exec(1)}〜{self.n_exec(self.max_loops)} 段"
        )

    def to_dict(self, k: int | None = None) -> dict:
        kk = self._check_k(k)
        return {
            "arch": self.arch,
            "n_input": self.n_input,
            "n_recurrent": self.n_recurrent,
            "n_output": self.n_output,
            "n_stored": self.n_stored,
            "rec_start": self.rec_start,
            "rec_end": self.rec_end,
            "default_loops": self.default_loops,
            "max_loops": self.max_loops,
            "n_exec": self.n_exec(kk),
            "layer_pattern": self.layer_pattern,
            "kv_cache_mode": self.kv_cache_mode,
            "has_input_mixing": self.has_input_mixing,
            "adapter_rank": self.adapter_rank,
        }


def elastic_plan_of(get, arch: str) -> ElasticLoopPlan | None:
    """GGUF メタデータから弾性 K-loop 構造 (dory2 など) を検出して ElasticLoopPlan を返す。該当しなければ None。"""
    if not arch:
        return None
    n_in = get(f"{arch}.input_layer_count")
    n_rec = get(f"{arch}.recurrent_layer_count")
    n_out = get(f"{arch}.output_layer_count")
    if n_in is None or n_rec is None or n_out is None:
        return None
    n_in, n_rec, n_out = int(n_in), int(n_rec), int(n_out)
    if n_rec <= 0 or n_in < 0 or n_out < 0:
        return None
    block_count = get(f"{arch}.block_count")
    if block_count is not None and (n_in + n_rec + n_out) != int(block_count):
        raise GneError(
            "BAD_MODEL",
            f"{arch}: input({n_in}) + recurrent({n_rec}) + output({n_out}) != block_count({block_count})",
        )
    default_loops = int(get(f"{arch}.num_loops", 1) or 1)
    max_loops = int(get(f"{arch}.loop_conditioning.max_loops", default_loops) or default_loops)
    max_loops = max(max_loops, default_loops, 1)
    return ElasticLoopPlan(
        arch=str(arch),
        n_input=n_in,
        n_recurrent=n_rec,
        n_output=n_out,
        max_loops=max_loops,
        default_loops=default_loops,
        layer_pattern=str(get(f"{arch}.layer_pattern", "") or ""),
        kv_cache_mode=str(get(f"{arch}.recurrent_kv_cache_mode", "") or ""),
        has_input_mixing=bool(get(f"{arch}.loop_input_mixing", False)),
        adapter_rank=int(get(f"{arch}.loop_adapter_rank", 0) or 0),
    )
