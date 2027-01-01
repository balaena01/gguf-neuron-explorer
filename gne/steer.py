"""dose → ベクトル、レシピ、control vector / 他形式の書き出し、焼き付け(bake)。設計書 §2.2, §5.1, §6.5。

層番号の約束(§5.1):
- 本ツールの層 L = GGUF の blk.L = グラフの l_out-L(0 始まり)。
- control vector GGUF の direction.N はブロック N の出力に足される(N ≥ 1)。本ツールの層 L は direction.L に書く。
- llama_set_adapter_cvec の data は「layer 1 at [0]」: 層 L は data[(L-1)*n_embd : L*n_embd]。
- ブロック 0 は control vector で操作できない(bake なら可)。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter

from .store import CONFIGS
from .yamlio import write_yaml

DoseUnit = Literal["rel", "absmax", "raw"]


class GneError(Exception):
    """--json の error.code に載せる例外。"""

    def __init__(self, code: str, message: str, hint: str | None = None):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


# --- レシピ -------------------------------------------------------------------------------------------

KEYED_KINDS = ("ffn", "attn", "shared", "expert")     # keyed(CHANGE-07)の書き込み先: ffn_down・attn_output・ffn_down_shexp・ffn_down_exps の専門家 e


@dataclass
class Unit:
    layer: int
    neuron: int | None
    dose: float
    kind: Literal["neuron", "random", "direction", "head", "expert_neuron", "expert", "shared", "ffn", "attn", "shexp", "latent", "map"] = "neuron"
    seed: int | None = None          # random 用
    mode: Literal["add", "gain", "query", "route", "proj", "keyed", "nw"] = "add"   # nw = ニューロンを計算した重みで上書きする(docs/fish.md)。§6.16: add = 活性に定数を足す(dose)、gain = 出力を k 倍、query = ヘッドの条件付きクエリ操作、route = 専門家のルーターバイアスに dose を足す(CHANGE-05)、proj = ヘッドの書き込みの方向成分だけを s 倍ぶん引く(CHANGE-06)、keyed = 入力活性に鍵が反応するときだけ方向を α 倍で書き込む(CHANGE-07)
    k: float | None = None           # gain の倍率(0 で消去、負で反転)。proj では強さ s(YAML は s)、keyed では α(YAML は alpha)
    direction: str | None = None     # direction 用: gne direction(§6.17)で作った方向の名前。その層の r_L を足す
    head: int | None = None          # head 用(CHANGE-04): attention ヘッドの番号。gain(W_O の列ブロックを k 倍)か query
    seek: str | None = None          # query 用(CHANGE-04 E、実験的): 探しに行く語(triggers)を持つ対照集合。k が scale
    expert: int | None = None        # MoE(CHANGE-05): expert_neuron = 専門家 e のニューロン、expert = 専門家 e 全体。shared は shared expert のニューロン
    key: str | None = None           # keyed 用(CHANGE-07): gne direction key で作った鍵の名前。比較用の鍵(ランダム対照)は NAME~j
    # nw 用(計算で作るニューロン): key = ゲートの行に入れる鍵(MLP の入力の空間、target mlpin)。key2 = 入力の行に入れる鍵
    # (省くと key と同じ = 鍵 1 つの形。pair があるときは「どの位置でもほぼ 1 を返す鍵」)。pair = 上限つきの形で組にする 2 個目の
    # ニューロン。s = ゲートの倍率(省くと 4、pair つきは 16)。cap = 上限つきの形のしきい値 "a-b"(省くと 0.4-0.8)
    key2: str | None = None
    pair: int | None = None
    s: float | None = None
    cap: str | None = None
    # nw 用: kscale = 入力の行を 1/k、出力の列を k 倍にする倍率(式は同じで、活性だけが 1/k になる。量子化の丸めで同じブロックの
    # ほかのニューロンを潰さないため)。数か "auto"(層の活性の大きさから決める)。省くと 1(今までと同じ)。
    # remove = 成分を読み取って取り除く形(pair つきだけ): "part" = 開いた場面で、その位置の方向の成分を alpha の割合だけ取り除く。
    # "excess" = 中立の文での成分の平均(基準値)を超えた分だけを取り除く
    kscale: str | None = None
    remove: str | None = None
    # take = 取り除く量を当てる鍵(MLP の入力の空間)。pair つきだけ。入力の行 = その鍵、出力の列 = −alpha·r̂(gne nw heads が作る)
    take: str | None = None
    # nw 用(FiSH+、kind map): direction = 写像の名前(gne nw map で作る)、k = 強さ α、rank = 使う階数(省くと写像の全部)。
    # 上書きするニューロン・鍵は写像のファイルが持つ(docs/fish-plus.md)
    rank: int | None = None

    def label(self) -> str:
        who = {"neuron": f"N{self.neuron}", "random": f"random{self.seed}", "direction": f"dir:{self.direction}",
               "head": f"H{self.head}", "expert_neuron": f"E{self.expert} N{self.neuron}", "expert": f"E{self.expert}",
               "shared": "S" if self.neuron is None else f"S N{self.neuron}",
               "ffn": "ffn", "attn": "attn", "shexp": "shexp", "latent": "latent"}.get(self.kind, str(self.kind))
        if self.mode == "nw" and self.kind == "map":  # L12 map nw a1 @tensai r64
            a = "a?" if self.k is None else f"a{self.k:g}"
            return (f"L{self.layer} map nw {a}" + (f" @{self.direction}" if self.direction else "") + (f" r{self.rank}" if self.rank else "")
                    + (f" k{self.kscale}" if self.kscale else ""))
        if self.mode == "nw":                        # L11 N2045 nw a1 @tsun.seg0 #scene&pos0
            a = "a?" if self.k is None else f"a{self.k:g}"
            return (f"L{self.layer} N{self.neuron}" + (f"+N{self.pair}" if self.pair is not None else "") + f" nw {a}"
                    + (f" @{self.direction}" if self.direction else "") + (f" #{self.key}" if self.key else "")
                    + (f"&{self.key2}" if self.key2 else "") + (f" k{self.kscale}" if self.kscale else "")
                    + ({"part": " rm", "excess": " rmbase"}.get(self.remove or "", "")) + (f" take {self.take}" if self.take else ""))
        if self.mode == "keyed":                     # CHANGE-07: L19 ffn keyed a1.25 @zundamon_r #zundamon_k
            a = "a?" if self.k is None else f"a{self.k:g}"
            return (f"L{self.layer} {who} keyed {a}" + (f" @{self.direction}" if self.direction else "")
                    + (f" #{self.key}" if self.key else ""))
        if self.mode == "route":
            return f"L{self.layer} {who} route {self.dose:+g}"
        if self.mode == "gain":
            return f"L{self.layer} {who} ×{self.k:g}"
        if self.mode == "query":
            return f"L{self.layer} {who} query {self.direction}→{Path(self.seek or '').stem} ×{self.k:g}"
        if self.mode == "proj":
            return f"L{self.layer} {who} s{self.k:g}" + (f" @{self.direction}" if self.direction else "")
        return f"L{self.layer} {who} {self.dose:+g}"


SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "presence_penalty",
                 "dry_multiplier", "dry_base", "dry_allowed_length")     # dry_* は省けば切る(llama.cpp と同じ名前)
# llama-server の既定(llama.cpp の common の既定値)と、性格のレシピを試すときによく使う設定
SAMPLING_PRESETS = {
    "llama_server": {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "presence_penalty": 0.0},
    "common": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05, "presence_penalty": 0.9},
}


def sampling_values(d: dict | None, *, base: dict | None = None, seed: bool = True) -> dict:
    """サンプリングの値を確かめ、足りない値を base(既定は llama-server の既定)で埋めた dict を返す。
    seed=True なら seed も受け付ける(レシピには seed を持たせない)。"""
    allowed = set(SAMPLING_KEYS) | ({"seed"} if seed else set())
    extra = sorted(set(d or {}) - allowed)
    if extra:
        raise GneError("BAD_ARGS", f"サンプリングに {', '.join(extra)} は使えません(使えるのは {', '.join(sorted(allowed))})")
    out = dict(base or SAMPLING_PRESETS["llama_server"])
    try:
        for k, v in (d or {}).items():
            if v is not None:
                out[k] = int(v) if k in ("top_k", "seed", "dry_allowed_length") else float(v)
    except (TypeError, ValueError) as e:
        raise GneError("BAD_ARGS", f"サンプリングの値が読めません: {e}") from e
    if not (0 <= out.get("dry_multiplier", 0) <= 5 and 1 <= out.get("dry_base", 1.75) <= 4 and out.get("dry_allowed_length", 2) >= 1):
        raise GneError("BAD_ARGS", "dry_multiplier は 0〜5、dry_base は 1〜4、dry_allowed_length は 1 以上です")
    if not (0 <= out["temperature"] <= 5 and 0 < out["top_p"] <= 1 and 0 <= out["min_p"] < 1 and out["top_k"] >= 0
            and -2 <= out["presence_penalty"] <= 2):
        raise GneError("BAD_ARGS", "temperature は 0〜5、top_p は 0〜1、min_p は 0〜1、top_k は 0 以上、"
                                   "presence_penalty は −2〜2 です")
    return out


def llama_server_args(sp: dict) -> str:
    """サンプリングの値 → llama-server / llama-cli の引数(cvec には入らないので、使う側で合わせる)。"""
    out = (f"--temp {sp['temperature']:g} --top-k {sp['top_k']} --top-p {sp['top_p']:g} --min-p {sp['min_p']:g} "
           f"--presence-penalty {sp['presence_penalty']:g}")
    if sp.get("dry_multiplier"):
        out += (f" --dry-multiplier {sp['dry_multiplier']:g} --dry-base {sp.get('dry_base', 1.75):g}"
                f" --dry-allowed-length {int(sp.get('dry_allowed_length', 2))}")
    return out


@dataclass
class AblateSpec:
    """方向の射影消去(§6.17)。direction の r(from_layer の層で測ったもの。既定は gne direction --select で選んだ層)を
    layers のライターから scale だけ消す。scale < 0 はその方向を強める(3 列チャットの − 列)。"""
    direction: str
    scale: float = 1.0
    layers: str = "all"
    from_layer: int | None = None

    def label(self) -> str:
        at = f"@{self.from_layer}" if self.from_layer is not None else ""
        return f"ablate {self.direction}{at}" + (f" ×{self.scale:g}" if self.scale != 1.0 else "") + \
            (f" L{self.layers}" if self.layers != "all" else "")

    def to_dict(self) -> dict:
        return {"direction": self.direction, "scale": self.scale, "layers": self.layers, "from_layer": self.from_layer}

    @classmethod
    def from_dict(cls, d: dict | str | None) -> AblateSpec | None:
        if d is None or isinstance(d, AblateSpec):
            return d
        if isinstance(d, str):
            return parse_ablate(d)
        return cls(str(d["direction"]), float(d.get("scale", 1.0)), str(d.get("layers") or "all"),
                   None if d.get("from_layer") is None else int(d["from_layer"]))


_ABLATE_RE = re.compile(r"^([\w.\-]+)(?:@(\d+))?(?::([+-]?[\d.]+))?$")


def parse_ablate(spec: str) -> AblateSpec:
    """"NAME"、"NAME@L"(L の層で測った r)、"NAME:0.5"(半分だけ消す)、"NAME@10:0.5"。"""
    m = _ABLATE_RE.match((spec or "").strip())
    if not m:
        raise GneError("BAD_ARGS", f"--ablate {spec!r} を読めません", "NAME、NAME@層、NAME:倍率、NAME@層:倍率(例 evil@10:0.5)")
    name, L, sc = m.groups()
    return AblateSpec(name, float(sc) if sc else 1.0, "all", int(L) if L else None)


@dataclass
class Recipe:
    units: list[Unit]
    model_id: str | None = None
    dose_unit: DoseUnit = "rel"
    name: str | None = None
    when: str = "all"               # §6.15 位置別ステアリング: all / gen / assistant / skip-replies / after:<text> / ramp:<a>-<b>
    ablate: AblateSpec | None = None   # §6.17 方向の射影消去(LoRA で当てる)
    sampling: dict | None = None       # このレシピを試すときのサンプリング(SAMPLING_KEYS、seed なし)。無ければ呼ぶ側の既定
    default_direction: str | None = None   # CHANGE-06: direction を省いた proj のユニットが使う方向
    direction_layer: str = "own"           # CHANGE-06: proj のユニットに当てる方向の層。own = そのヘッドの層の r_L、base = 方向セットの基準層の r
    default_key: str | None = None         # CHANGE-07: key を省いた keyed のユニットが使う鍵
    # 同じ層を 2 回実行するモデル(sensenova_loop): shared = 層の番号の重みを両方の回に当てる、per_visit = 1 回目(段 4〜27)と
    # 2 回目(段 28〜51)を別々に当てる(2 回目の層に別の名前がある llama.cpp が要る)。None = メモリの上だけのレシピで、
    # そのときのセッションの当て方に従う。ファイルに記録が無ければ shared
    loop_edits: str | None = None
    loop_visits: dict | None = None        # ヘッドごとに、どちらの回で選んだか({"21:H20": [1, 2]}、gne heads loop-merge が書く)
    # v0.9.0: 出力のあとに正規化がある層の射影(proj)と ablate を補正するか。postnorm = 補正つき(v̂ = normalize(γ⊙r̂))、
    # none = 補正なし(v0.8.x までと同じ計算)。None = 記録の無いレシピ(v0.8.x までに保存したもの。補正つきで当てて知らせる)。
    # 保存するときは必ず書く(記録が無ければ、いま当てている補正つき = postnorm)
    proj_correction: str | None = None
    # 思考のあるモデル(<think> の形のテンプレート)で、このレシピを作ったときの描き方 {"on": bool, "effort": 名前か None}。
    # None = 記録なし(前の版のレシピ、思考の切り替えの無いモデル)。保存するときは、作った段の描き方(think.recording)を書く
    thinking: dict | None = None
    # CHiPS v2 (b_orth / subspace_rank > 1) で生成した事前計算済み LoRA ファイルへの参照と倍率。
    # None なら従来どおり units から通常の rank-1 射影 LoRA を組み立てる(完全互換)。
    proj_lora: str | None = None
    proj_lora_scale: float = 1.0

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(d, fallback_name=Path(path).stem)

    @classmethod
    def from_dict(cls, d: dict, *, fallback_name: str | None = None) -> Recipe:
        """保存用の YAML と同じ項目をメモリから検査して読み込む。"""
        units = [_unit_from_yaml(u) for u in d.get("units", [])]
        r = cls(units, d.get("model_id"), d.get("dose_unit", "rel"), d.get("name") or fallback_name, d.get("when") or "all",
                AblateSpec.from_dict(d.get("ablate")), d.get("sampling") or None, d.get("default_direction") or None,
                str(d.get("direction_layer") or "own"),
                None if d.get("default_key") in (None, "") else str(d["default_key"]),
                str(d.get("loop_edits") or "shared"), d.get("loop_visits") or None,
                None if d.get("proj_correction") in (None, "") else str(d["proj_correction"]),
                dict(d["thinking"]) if isinstance(d.get("thinking"), dict) else None,
                None if d.get("proj_lora") in (None, "") else str(d["proj_lora"]),
                float(d.get("proj_lora_scale", 1.0)))
        r.validate()
        return r

    def save(self, path: str | Path) -> None:
        d = {"name": self.name, "model_id": self.model_id, "dose_unit": self.dose_unit,
             **({"when": self.when} if self.when != "all" else {}),
             **({"ablate": {k: v for k, v in self.ablate.to_dict().items() if v is not None}} if self.ablate else {}),
             **({"sampling": dict(self.sampling)} if self.sampling else {}),
             **({"default_direction": self.default_direction} if self.default_direction else {}),
             **({"direction_layer": self.direction_layer} if self.direction_layer != "own" else {}),
             **({"default_key": self.default_key} if self.default_key else {}),
             **self._loop_fields(save=True),
             "proj_correction": self.proj_correction or "postnorm",
             **self._think_field(),
             **({"proj_lora": str(self.proj_lora)} if self.proj_lora else {}),
             **({"proj_lora_scale": float(self.proj_lora_scale)} if self.proj_lora and abs(float(self.proj_lora_scale) - 1.0) > 1e-9 else {}),
             "units": [_unit_yaml(u) for u in self.units]}
        write_yaml(path, d, code="BAD_RECIPE")           # 読み戻して同じ文字になるか確かめてから書く(U+0085 なども)

    def to_dict(self) -> dict:
        return {"name": self.name, "model_id": self.model_id, "dose_unit": self.dose_unit, "when": self.when,
                # key(CHANGE-07)は keyed のときだけ載せる(他のユニットの記録・名前のハッシュを前と同じにする)
                "units": [{f: v for f, v in asdict(u).items() if not (f in ("key", "key2", "pair", "s", "cap", "kscale", "remove", "take", "rank") and v is None)}
                          for u in self.units],
                "ablate": self.ablate.to_dict() if self.ablate else None,
                "sampling": self.sampling,
                **({"default_direction": self.default_direction} if self.default_direction else {}),
                **({"direction_layer": self.direction_layer} if self.direction_layer != "own" else {}),
                **({"default_key": self.default_key} if self.default_key else {}),
                **self._loop_fields(),
                **({"proj_correction": self.proj_correction} if self.proj_correction else {}),
                **({"thinking": dict(self.thinking)} if self.thinking else {}),
                **({"proj_lora": str(self.proj_lora)} if self.proj_lora else {}),
                **({"proj_lora_scale": float(self.proj_lora_scale)} if self.proj_lora else {})}

    def _think_field(self) -> dict:
        """保存する思考の記録: レシピの記録か、いま作っている段の描き方(engine.thinking の中、思考の切り替えのあるモデルだけ)。"""
        from .think import recording
        th = self.thinking or recording()
        return {"thinking": {"on": bool(th.get("on")), "effort": th.get("effort")}} if th else {}

    def _loop_fields(self, save: bool = False) -> dict:
        """当て方の記録。shared(と記録なし)は書かない(今までのレシピと同じ文字・同じハッシュにする)。保存のときは、
        記録の無いレシピに、そのときのセッションの当て方を記録する。"""
        from .loop import session_mode
        le = self.loop_edits or (session_mode() if save else None)
        return {**({"loop_edits": le} if le == "per_visit" else {}),
                **({"loop_visits": dict(self.loop_visits)} if self.loop_visits else {})}

    def like(self, units: list[Unit], **over) -> Recipe:
        """同じ設定(model_id・dose_unit・名前・when・ablate・sampling・方向と鍵の既定)で、ユニットだけ替えたレシピ。"""
        kw = {"model_id": self.model_id, "dose_unit": self.dose_unit, "name": self.name, "when": self.when,
              "ablate": self.ablate, "sampling": self.sampling, "default_direction": self.default_direction,
              "direction_layer": self.direction_layer, "default_key": self.default_key, "loop_edits": self.loop_edits,
              "loop_visits": self.loop_visits, "proj_correction": self.proj_correction, "thinking": self.thinking,
              "proj_lora": self.proj_lora, "proj_lora_scale": self.proj_lora_scale}
        kw.update(over)
        return Recipe(list(units), **kw)

    def scaled(self, k: float) -> Recipe:
        # add は dose を k 倍、gain は倍率を「1(何もしない)から k_unit へ」の間で k の割合だけ動かす(eval の倍率列で 0 が無介入になるように)
        # query と proj(CHANGE-06)と keyed(CHANGE-07)は強さ(s・α)をそのまま k 倍(どれも LoRA の中で線形)
        # dataclasses.replace で作り直すので、ユニットの他の項目(鍵・方向・専門家など)は落ちない
        def one(u: Unit) -> Unit:
            return replace(u, dose=u.dose * k if u.mode in ("add", "route") else u.dose,
                           k=None if u.k is None else (u.k * k if u.mode in ("query", "proj", "keyed", "nw") else 1 + (u.k - 1) * k))
        return self.like([one(u) for u in self.units],
                         ablate=None if self.ablate is None else AblateSpec(self.ablate.direction, self.ablate.scale * k,
                                                                            self.ablate.layers, self.ablate.from_layer),
                         proj_lora_scale=float(self.proj_lora_scale) * float(k))

    @property
    def add_units(self) -> list[Unit]:
        return [u for u in self.units if u.mode == "add"]

    @property
    def gain_units(self) -> list[Unit]:
        """gain のユニット(ニューロン・ヘッド・専門家のニューロン・専門家・shared expert のニューロン)。"""
        return [u for u in self.units if u.mode == "gain"]

    @property
    def moe_units(self) -> list[Unit]:
        """MoE の単位(CHANGE-05): 専門家のニューロン・専門家・shared expert のニューロン。"""
        return [u for u in self.units if u.kind in ("expert_neuron", "expert", "shared")]

    @property
    def head_units(self) -> list[Unit]:
        return [u for u in self.units if u.kind == "head"]

    @property
    def query_units(self) -> list[Unit]:
        return [u for u in self.units if u.mode == "query"]

    @property
    def proj_units(self) -> list[Unit]:
        """ヘッドの方向成分の射影(CHANGE-06)。"""
        return [u for u in self.units if u.mode == "proj"]

    @property
    def keyed_units(self) -> list[Unit]:
        """鍵つきの書き込み(CHANGE-07): ffn_down・attn_output・shared expert・専門家 e に α·d·κᵀ を足す。"""
        return [u for u in self.units if u.mode == "keyed"]

    @property
    def nw_units(self) -> list[Unit]:
        """計算で作るニューロン(mode nw): ffn_gate・ffn_up の行と ffn_down の列を差し替える。"""
        return [u for u in self.units if u.mode == "nw"]

    def validate(self) -> None:
        if self.dose_unit not in ("rel", "absmax", "raw"):
            raise GneError("BAD_RECIPE", f"dose_unit={self.dose_unit!r} は rel / absmax / raw のどれかです")
        if self.proj_correction not in (None, "postnorm", "none"):
            raise GneError("BAD_RECIPE", f"proj_correction={self.proj_correction!r} は postnorm(補正つき)か none(補正なし)です")
        if not self.units and self.ablate is None:
            raise GneError("BAD_RECIPE", "ユニットがありません")
        if self.ablate is not None:
            if not re.fullmatch(r"[\w.\-@]+", self.ablate.direction or ""):
                raise GneError("BAD_RECIPE", f"ablate の方向の名前 {self.ablate.direction!r} が不正です")
            if not -1.5 <= self.ablate.scale <= 1.5:
                raise GneError("BAD_RECIPE", "ablate の scale は −1.5〜1.5 です(1 で全部消す、負はその方向を強める)")
        if self.loop_edits not in (None, "shared", "per_visit"):
            raise GneError("BAD_RECIPE", f"loop_edits={self.loop_edits!r} は shared か per_visit です")
        from .when import parse_when
        parse_when(self.when)                      # 書き方の誤りはここで返す
        if self.sampling is not None:
            if not isinstance(self.sampling, dict):
                raise GneError("BAD_RECIPE", "sampling は {temperature, top_k, top_p, min_p, presence_penalty} の表です")
            self.sampling = sampling_values(self.sampling, seed=False)
        if self.direction_layer not in ("own", "base"):
            raise GneError("BAD_RECIPE", f"direction_layer={self.direction_layer!r} は own か base です")
        if self.default_direction is not None and not re.fullmatch(r"[\w.\-]+", str(self.default_direction)):
            raise GneError("BAD_RECIPE", f"default_direction の名前 {self.default_direction!r} が不正です")
        if self.default_key is not None and not _KEY_NAME_RE.fullmatch(str(self.default_key)):
            raise GneError("BAD_RECIPE", f"default_key の名前 {self.default_key!r} が不正です(英数字・._- と、比較用の鍵は NAME~j)")
        for u in self.units:
            if u.mode not in ("add", "gain", "query", "route", "proj", "keyed", "nw"):
                raise GneError("BAD_RECIPE", f"{u}: mode は add / gain / query / route / proj / keyed / nw です")
            if u.mode == "nw":
                self._validate_nw(u)
                continue
            if u.mode == "keyed":                                         # CHANGE-07
                self._validate_keyed(u)
                continue
            if u.kind in ("ffn", "attn", "shexp", "latent") and u.mode != "proj":
                raise GneError("BAD_RECIPE", f"{u}: kind {u.kind} は keyed か proj だけです(例 {u.layer}:{u.kind}:keyed:a1@NAME#KEY、"
                                             f"{u.layer}:{u.kind}:s1@NAME)")
            if u.mode == "proj":                                          # CHANGE-06(ニューロンは v0.8.0、層全体は v0.8.1)
                if not ((u.kind == "head" and u.head is not None) or (u.kind == "neuron" and u.neuron is not None)
                        or (u.kind == "expert_neuron" and u.neuron is not None and u.expert is not None)   # Inkling 2 だけ
                        or (u.kind in ("attn", "ffn", "shexp", "latent") and u.head is None and u.neuron is None)) or u.k is None:
                    raise GneError("BAD_RECIPE", f"{u}: proj はヘッド(head)・ニューロン(neuron)か、層の書き込み全体(attn・ffn・shexp・latent)で、"
                                                 "s が要ります(例 {layer: 33, kind: head, head: 16, mode: proj, direction: NAME, s: 6}、"
                                                 "{layer: 20, neuron: 4096, mode: proj, direction: NAME, s: 1}、"
                                                 "{layer: 20, kind: ffn, mode: proj, direction: NAME, s: 1})")
                if not (u.direction or self.default_direction):
                    raise GneError("BAD_RECIPE", f"{u.label()}: proj には方向が要ります(ユニットの direction かレシピの default_direction)")
                if u.direction is not None and not re.fullmatch(r"[\w.\-]+", u.direction):
                    raise GneError("BAD_RECIPE", f"{u.label()}: 方向の名前 {u.direction!r} が不正です")
                if not -100 <= u.k <= 100:
                    raise GneError("BAD_RECIPE", f"{u.label()}: s は −100〜100 です(1 で方向成分が消え、2 で反転)")
                continue
            if u.kind in ("expert_neuron", "expert", "shared"):           # MoE(CHANGE-05)
                if u.kind != "shared" and u.expert is None:
                    raise GneError("BAD_RECIPE", f"{u}: 専門家の番号(expert)が要ります(例 12:E37:N511:+0.8)")
                if u.kind in ("expert_neuron", "shared") and (u.neuron is None or u.mode not in ("add", "gain")):
                    raise GneError("BAD_RECIPE", f"{u}: 専門家のニューロンは neuron が要り、add か gain です(例 12:E37:N511:x0)")
                if u.kind == "expert" and u.mode not in ("gain", "route"):
                    raise GneError("BAD_RECIPE", f"{u}: 専門家全体は gain(12:E37:x0)か route(12:E37:route:+2)です")
                if u.mode == "gain" and u.k is None:
                    raise GneError("BAD_RECIPE", f"{u}: gain には倍率 k が要ります")
                if u.mode == "add" and self.dose_unit == "absmax":
                    raise GneError("BAD_RECIPE", "専門家のニューロンの add は dose_unit=rel か raw で使います(absmax は未対応)")
                continue
            if u.mode == "query":
                if u.kind != "head" or u.head is None or not u.direction or not u.seek or u.k is None:
                    raise GneError("BAD_RECIPE", f"{u}: query はヘッドだけで、head・direction・seek・scale が要ります"
                                                 "(例 {layer: 15, kind: head, head: 2, mode: query, direction: yandere, seek: yandere_react, scale: 1})")
                continue
            if u.kind == "head" and (u.head is None or u.mode != "gain" or u.k is None):
                raise GneError("BAD_RECIPE", f"{u}: ヘッドは gain か proj で、head と k(proj は s)が要ります(例 {u.layer}:H7:x0、"
                                             f"{u.layer}:H7:s6@NAME)。ヘッドは向きを持たないので add はできません(方向を足すなら L:dir:NAME:dose)")
            if u.mode == "gain" and (u.kind not in ("neuron", "head") or u.k is None):
                raise GneError("BAD_RECIPE", f"{u}: gain は neuron(またはヘッド)と k が要ります(例 {u.layer}:{u.neuron}:x2)")
            if u.kind == "neuron" and u.neuron is None:
                raise GneError("BAD_RECIPE", f"{u}: neuron がありません")
            if u.kind == "random" and u.seed is None:
                raise GneError("BAD_RECIPE", f"{u}: random には seed が要ります")
            if u.kind == "random" and self.dose_unit != "rel":
                raise GneError("BAD_RECIPE", "ランダム方向のユニットは dose_unit=rel でだけ使えます")
            if u.kind == "direction" and (not u.direction or u.mode != "add"):
                raise GneError("BAD_RECIPE", f"{u}: direction には方向の名前が要り、gain にはできません(例 {u.layer}:dir:yandere:+0.5)")
            if u.kind == "direction" and self.dose_unit == "absmax":
                raise GneError("BAD_RECIPE", "方向のユニットは dose_unit=rel か raw で使います(absmax はニューロン用)")
            if u.kind not in ("neuron", "random", "direction", "head"):
                raise GneError("BAD_RECIPE", f"{u}: kind は neuron / random / direction / head / expert_neuron / expert / shared"
                                             " / ffn / attn です(ffn・attn は keyed だけ)")

    def _validate_nw(self, u: Unit) -> None:
        if u.kind == "map":                        # FiSH+: 写像のユニット。鍵・ニューロンは写像のファイルが持つ
            ex = "(例 {layer: 12, kind: map, mode: nw, direction: 写像の名前, alpha: 1})"
            if u.k is None or not u.direction:
                raise GneError("BAD_RECIPE", f"{u.label()}: 写像のユニットには、写像の名前(direction)と強さ alpha が要ります" + ex)
            if not re.fullmatch(r"[\w.][\w.\-]*", str(u.direction)):
                raise GneError("BAD_RECIPE", f"{u.label()}: 写像の名前 {u.direction!r} が不正です(英数字・_・.・-)")
            if u.rank is not None and int(u.rank) < 1:
                raise GneError("BAD_RECIPE", f"{u.label()}: rank は 1 以上です({u.rank!r})")
            if any(v is not None for v in (u.neuron, u.pair, u.key, u.key2, u.s, u.cap, u.remove, u.take)):
                raise GneError("BAD_RECIPE", f"{u.label()}: 写像のユニットに書けるのは layer・direction・alpha・rank・kscale だけです" + ex)
            if u.kscale is not None and u.kscale != "auto":
                try:
                    ok = float(u.kscale) > 0
                except ValueError:
                    ok = False
                if not ok:
                    raise GneError("BAD_RECIPE", f"{u.label()}: kscale は正の数か auto です({u.kscale!r})")
            return
        ex = "(例 {layer: 11, neuron: 2045, mode: nw, direction: NAME, key: SCENE, key2: POS, alpha: 1})"
        if u.kind != "neuron" or u.neuron is None:
            raise GneError("BAD_RECIPE", f"{u.label()}: nw は dense の層のニューロンだけです" + ex)
        if u.k is None:
            raise GneError("BAD_RECIPE", f"{u.label()}: nw には強さ alpha が要ります" + ex)
        if not (u.direction or self.default_direction):
            raise GneError("BAD_RECIPE", f"{u.label()}: nw には書く方向(direction か、レシピの default_direction)が要ります")
        for nm, v in (("direction", u.direction), ("key", u.key), ("key2", u.key2)):
            if v is not None and not (_KEY_NAME_RE.fullmatch(str(v)) if nm != "direction" else re.fullmatch(r"[\w.][\w.\-]*", str(v))):
                raise GneError("BAD_RECIPE", f"{u.label()}: {nm} の名前 {v!r} が不正です(英数字・_・.・-。方向を打ち消すなら alpha を負に)")
        if not (u.key or self.default_key):
            raise GneError("BAD_RECIPE", f"{u.label()}: nw にはゲートの行に入れる鍵(key か、レシピの default_key)が要ります")
        if u.kscale is not None and u.kscale != "auto":
            try:
                ok = float(u.kscale) > 0
            except ValueError:
                ok = False
            if not ok:
                raise GneError("BAD_RECIPE", f"{u.label()}: kscale は正の数か auto です({u.kscale!r})")
        if u.remove is not None:
            if u.remove not in ("part", "excess"):
                raise GneError("BAD_RECIPE", f"{u.label()}: remove は part / excess です({u.remove!r})")
            if u.pair is None:
                raise GneError("BAD_RECIPE", f"{u.label()}: 成分を取り除く形(remove)は上限つきの形(pair と key2)だけです",
                               "例 11:N2045+N3001:nw:a1@NAME#SCENE&ONE!rm")
        if u.take is not None:
            if u.pair is None or u.remove is not None:
                raise GneError("BAD_RECIPE", f"{u.label()}: 量を当てる鍵(take)は上限つきの形(pair と key2)だけで、remove とは一緒に使えません")
            if not _KEY_NAME_RE.fullmatch(str(u.take)):
                raise GneError("BAD_RECIPE", f"{u.label()}: take の鍵の名前 {u.take!r} が不正です")
        if u.pair is not None:
            if u.pair == u.neuron:
                raise GneError("BAD_RECIPE", f"{u.label()}: 組にする 2 個目のニューロン(pair)は別の番号にしてください")
            if not u.key2:
                raise GneError("BAD_RECIPE", f"{u.label()}: 上限つきの形(pair)には、どの位置でもほぼ 1 を返す鍵(key2)が要ります",
                               "gne direction key --target mlpin --role one で作ります")
        if u.s is not None and not u.s > 0:
            raise GneError("BAD_RECIPE", f"{u.label()}: ゲートの倍率 s は正の数です")
        if u.cap is not None:
            m = re.fullmatch(r"([\d.]+)-([\d.]+)", str(u.cap))
            if not m or not 0 <= float(m.group(1)) < float(m.group(2)):
                raise GneError("BAD_RECIPE", f"{u.label()}: cap は a-b(0 ≤ a < b、例 0.4-0.8)です")

    def _validate_keyed(self, u: Unit) -> None:
        """keyed のユニット(CHANGE-07)の確かめ。方向と鍵の中身(ファイルがあるか・層・形)は読み込んだモデルの側(api)で見る。"""
        if u.kind not in KEYED_KINDS:
            raise GneError("BAD_RECIPE", f"{u}: keyed は kind ffn / attn / shared / expert(と expert の番号)だけです"
                                         "(例 {layer: 19, kind: ffn, mode: keyed, direction: NAME, key: KEY, alpha: 1.25})")
        if u.kind == "expert" and u.expert is None:
            raise GneError("BAD_RECIPE", f"{u}: kind expert の keyed には専門家の番号(expert)が要ります(例 12:E37:keyed:a1@NAME#KEY)")
        if u.k is None:
            raise GneError("BAD_RECIPE", f"{u.label()}: keyed には強さ alpha が要ります(例 {u.layer}:{u.kind}:keyed:a1.25@NAME#KEY)")
        if not -100 <= u.k <= 100:
            raise GneError("BAD_RECIPE", f"{u.label()}: alpha は −100〜100 です(1 で観測した平均差をそのまま書く、負で打ち消す)")
        dname = u.direction or self.default_direction
        if not dname:
            raise GneError("BAD_RECIPE", f"{u.label()}: keyed には方向が要ります(ユニットの direction かレシピの default_direction)")
        if not re.fullmatch(r"[\w.\-]+", str(dname)):
            raise GneError("BAD_RECIPE", f"{u.label()}: 方向の名前 {dname!r} が不正です")
        if str(dname).startswith("-"):
            raise GneError("BAD_RECIPE", f"{u.label()}: 方向の名前の先頭の - は alpha の符号に畳みます(方向 {dname!r})",
                           "ユニットの方向なら -NAME と書いたまま読み込めば畳みます。default_direction のときは alpha を負にしてください")
        kname = u.key or self.default_key
        if not kname:
            raise GneError("BAD_RECIPE", f"{u.label()}: keyed には鍵が要ります(ユニットの key かレシピの default_key。gne direction key で作る)")
        if not _KEY_NAME_RE.fullmatch(str(kname)):
            raise GneError("BAD_RECIPE", f"{u.label()}: 鍵の名前 {kname!r} が不正です(英数字・._- と、比較用の鍵は NAME~j。"
                                         "符号は付けられないので、打ち消すなら alpha を負に)")


_UNIT_RE = re.compile(r"^(\d+):(?:(\d+)|random:(\d+)|dir:([\w.\-@]+)|[Hh](\d+)):(x?)([+-]?[\d.]+(?:e[+-]?\d+)?)$", re.I)


_PROJ_RE = re.compile(r"^(\d+):[Hh](\d+):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$", re.I)
_PROJN_RE = re.compile(r"^(\d+):N(\d+):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$", re.I)   # ニューロンの射影(v0.8.0)
# 層の書き込み全体の射影(v0.8.1): attn = その層の注意の出力全体(attn_output、線形注意の層は ssm_out)、ffn = MLP の出力全体(ffn_down)
# 専門家のニューロンの射影(Inkling 2 だけ。ffn_down_exps の専門家 e の列から方向成分を引く)
_PROJE_RE = re.compile(r"^(\d+):E(\d+):N(\d+):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$", re.I)
_PROJW_RE = re.compile(r"^(\d+):(attn|ffn|shexp|latent):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$", re.I)


_MOE_RE = re.compile(r"^(\d+):(?:E(\d+)|(S)):(?:N(\d+):(x?)|(x)|(route):)([+-]?[\d.]+(?:e[+-]?\d+)?)$", re.I)


# CHANGE-07: 鍵つきの書き込み。L:ffn:keyed:aα[@[-]DIR][#KEY]、L:attn:keyed:...、L:S:keyed:...、L:Ee:keyed:...
_KEYED_RE = re.compile(r"^(\d+):(ffn|attn|S|E(\d+)):keyed:a([+-]?[\d.]+(?:e[+-]?\d+)?)"
                       r"(?:@([\w.\-]+))?(?:#([\w.\-]+(?:~\d+)?))?$", re.I)
_NUM = r"[+-]?[\d.]+(?:e[+-]?\d+)?"
_NW_RE = re.compile(r"^(\d+):N(\d+)(?:\+N(\d+))?:nw:a(" + _NUM + r")(?:@(-?[\w.][\w.\-]*))?"
                    r"(?:#([\w.][\w.\-]*(?:~\d+)?)(?:&([\w.][\w.\-]*(?:~\d+)?))?)?"
                    r"(?:!s([\d.]+))?(?:!cap([\d.]+-[\d.]+))?(?:!k(auto|[\d.]+))?(?:!(rmbase|rm))?(?:!take([\w.][\w.\-]*))?$", re.I)
_NW_MAP_RE = re.compile(r"^(\d+):map:nw:a(" + _NUM + r")@(-?[\w.][\w.\-]*)(?:!r(\d+))?(?:!k(auto|[\d.]+))?$", re.I)   # FiSH+: L:map:nw:aα@写像[!r階数][!k倍率]
_KEY_NAME_RE = re.compile(r"[\w.][\w.\-]*(?:~\d+)?")      # 鍵の名前。比較用の鍵(ランダム対照)は NAME~j。先頭の - は不可(符号は alpha に)


def fold_sign(name: str | None, alpha: float | None) -> tuple[str | None, float | None]:
    """方向の名前の先頭の - を α の符号に畳む(CHANGE-07)。"-r" と α=1.25 → ("r", -1.25)。- が 2 つなら元の符号。
    名前が無いか - で始まらなければそのまま返す。"""
    if not name:
        return name, alpha
    name, neg = str(name), False
    while name.startswith("-"):
        name, neg = name[1:], not neg
    if neg and alpha is not None:
        alpha = -alpha
    return name, alpha


def parse_unit(spec: str) -> Unit:
    """"L:N:dose"(例 14:8949:+1.0)、"L:random:SEED:dose"、gain は "L:N:x2"(x の後が倍率 k、§6.16)、
    方向は "L:dir:NAME:dose"(gne direction で作った方向 NAME の r_L を層 L に足す、§6.17)、
    attention ヘッドの gain は "L:Hh:xk"(例 21:H7:x0、CHANGE-04)。
    MoE(CHANGE-05): 専門家のニューロンは "L:Ee:Nn:dose" / "L:Ee:Nn:xk"、専門家全体は "L:Ee:xk"(x0 で消す)、
    ルーターバイアスは "L:Ee:route:delta"、shared expert のニューロンは "L:S:Nn:dose" / "L:S:Nn:xk"。
    ヘッドの方向成分の射影(CHANGE-06)は "L:Hh:sS@NAME"(例 33:H16:s15.4@tsundere_r)。@NAME を省くとレシピの default_direction。
    ニューロンの方向成分の射影(ffn_down の列から方向成分を引く)は "L:Nn:sS@NAME"(例 20:N4096:s1@evil)。
    層の書き込み全体の射影は "L:attn:sS@NAME"(注意の出力全体: attn_output、線形注意の層は ssm_out)と "L:ffn:sS@NAME"
    (MLP の出力全体: ffn_down)。行列全体から方向成分を引く(W ← W − s r̂ (r̂ᵀW))。
    鍵つきの書き込み(CHANGE-07)は "L:ffn:keyed:aα@DIR#KEY"(例 19:ffn:keyed:a1.25@zundamon_r#zundamon_k)。
    書き込み先は ffn(ffn_down)・attn(attn_output)・S(shared expert)・Ee(専門家 e)。@DIR / #KEY を省くとレシピの
    default_direction / default_key。@-DIR は α の符号に畳む(打ち消し)。KEY は比較用の鍵 NAME~j も可。"""
    mm = _NW_MAP_RE.match(spec.strip())
    if mm:
        L, av, mname, rk, ks = mm.groups()
        mname, alpha = fold_sign(mname, float(av))
        return Unit(int(L), None, 0.0, "map", mode="nw", k=alpha, direction=mname, rank=None if rk is None else int(rk),
                    kscale=None if ks is None else ks.lower())
    mn = _NW_RE.match(spec.strip())
    if mn:
        L, n, pair, av, dname, key, key2, sv, cap, ks, rm, take = mn.groups()
        dname, alpha = fold_sign(dname, float(av))
        return Unit(int(L), int(n), 0.0, "neuron", mode="nw", k=alpha, direction=dname, key=key, key2=key2,
                    pair=None if pair is None else int(pair), s=None if sv is None else float(sv), cap=cap,
                    kscale=None if ks is None else ks.lower(), remove=None if rm is None else {"rm": "part", "rmbase": "excess"}[rm.lower()],
                    take=take)
    if ":nw:" in spec.lower():
        raise GneError("BAD_UNIT", f"nw のユニット {spec!r} を読めません",
                       "L:Nn:nw:aα@方向#鍵(鍵 1 つ)、L:Nn:nw:aα@方向#場面の鍵&位置の鍵(鍵 2 つ)、"
                       "L:Nn+Nm:nw:aα@方向#鍵&1を返す鍵(上限つき、2 個を組)。後ろに !s4・!cap0.4-0.8・!k4(か !kauto)・"
                       "!rm(成分を取り除く)・!rmbase(基準値を超えた分だけ取り除く)・!takeKEY(取り除く量を鍵で当てる)をこの順で付けられます。"
                       "FiSH+ の写像は L:map:nw:aα@写像の名前(後ろに !r階数)")
    mk = _KEYED_RE.match(spec.strip())
    if mk:
        L, where, e, av, dname, key = mk.groups()
        dname, alpha = fold_sign(dname, float(av))
        kind = "expert" if e is not None else "shared" if where.upper() == "S" else where.lower()
        return Unit(int(L), None, 0.0, kind, mode="keyed", k=alpha, direction=dname,
                    expert=None if e is None else int(e), key=key)
    if ":keyed" in spec.lower():
        raise GneError("BAD_UNIT", f"keyed のユニット {spec!r} を読めません",
                       "L:ffn:keyed:aα@方向#鍵(例 19:ffn:keyed:a1.25@zundamon_r#zundamon_k)。書き込み先は ffn / attn / S / Ee、"
                       "@方向・#鍵は省くとレシピの既定、@-方向で打ち消し、比較用の鍵は #NAME~j")
    mp = _PROJ_RE.match(spec.strip())
    if mp:
        L, h, sv, dname = mp.groups()
        return Unit(int(L), None, 0.0, "head", mode="proj", k=float(sv), direction=dname, head=int(h))
    mpn = _PROJN_RE.match(spec.strip())
    if mpn:
        L, n, sv, dname = mpn.groups()
        return Unit(int(L), int(n), 0.0, "neuron", mode="proj", k=float(sv), direction=dname)
    mpe = _PROJE_RE.match(spec.strip())
    if mpe:
        L, e, n, sv, dname = mpe.groups()
        return Unit(int(L), int(n), 0.0, "expert_neuron", mode="proj", k=float(sv), direction=dname, expert=int(e))
    mpw = _PROJW_RE.match(spec.strip())
    if mpw:
        L, where, sv, dname = mpw.groups()
        return Unit(int(L), None, 0.0, where.lower(), mode="proj", k=float(sv), direction=dname)
    mm = _MOE_RE.match(spec.strip())
    if mm:
        L, e, shared, n, ngain, egain, route, val = mm.groups()
        if shared:
            if n is None:
                raise GneError("BAD_UNIT", f"{spec!r}: shared expert はニューロンだけです(例 12:S:N511:+0.8)")
            return Unit(int(L), int(n), 0.0 if ngain else float(val), "shared",
                        mode="gain" if ngain else "add", k=float(val) if ngain else None)
        if n is not None:
            return Unit(int(L), int(n), 0.0 if ngain else float(val), "expert_neuron",
                        mode="gain" if ngain else "add", k=float(val) if ngain else None, expert=int(e))
        if route:
            return Unit(int(L), None, float(val), "expert", mode="route", expert=int(e))
        return Unit(int(L), None, 0.0, "expert", mode="gain", k=float(val), expert=int(e))
    m = _UNIT_RE.match(spec.strip())
    if not m:
        raise GneError("BAD_UNIT", f"ユニット指定 {spec!r} を読めません",
                       "L:N:dose(例 14:8949:+1.0)、L:random:SEED:dose、gain は L:N:x2(倍率)、方向は L:dir:NAME:dose、"
                       "ヘッドは L:Hh:xk(例 21:H7:x0)・方向成分の射影 L:Hh:sS@NAME(例 33:H16:s6@NAME)、"
                       "ニューロンの方向成分の射影 L:Nn:sS@NAME(例 20:N4096:s1@NAME)、"
                       "層の書き込み全体の射影 L:attn:sS@NAME・L:ffn:sS@NAME、"
                       "MoE は L:Ee:Nn:dose・L:Ee:xk・L:Ee:route:delta・L:S:Nn:dose、"
                       "鍵つきの書き込みは L:ffn:keyed:aα@方向#鍵(attn・S・Ee も)")
    L, n, seed, dname, head, gain, val = m.groups()
    if head is not None:
        if not gain:
            raise GneError("BAD_UNIT", f"{spec!r}: ヘッドは gain(L:Hh:xk)だけです。ヘッドは向きを持たないので add はできません")
        return Unit(int(L), None, 0.0, "head", mode="gain", k=float(val), head=int(head))
    if gain:
        if n is None:
            raise GneError("BAD_UNIT", f"{spec!r}: gain はニューロンとヘッドにだけ使えます")
        return Unit(int(L), int(n), 0.0, mode="gain", k=float(val))
    if seed is not None:
        return Unit(int(L), None, float(val), "random", int(seed))
    if dname is not None:
        return Unit(int(L), None, float(val), "direction", direction=dname)
    return Unit(int(L), int(n), float(val))


def _unit_from_yaml(u: dict) -> Unit:
    """レシピの YAML の 1 ユニット → Unit。強さは k(gain)・scale(query)・s(proj)・alpha(keyed)のどれでも読む。
    keyed は方向の名前の先頭の - を alpha の符号に畳む(CHANGE-07)。"""
    kv = next((u[x] for x in (("alpha", "k") if u.get("mode") == "nw" else ("k", "scale", "s", "alpha")) if x in u), None)
    unit = Unit(layer=int(u["layer"]), neuron=None if u.get("neuron") is None else int(u["neuron"]),
                dose=float(u.get("dose", u.get("delta", 0.0))), kind=u.get("kind", "neuron"), seed=u.get("seed"),
                mode=u.get("mode", "add"), k=None if kv is None else float(kv),
                direction=u.get("direction"), head=None if u.get("head") is None else int(u["head"]),
                seek=u.get("seek"), expert=None if u.get("expert") is None else int(u["expert"]),
                key=None if u.get("key") in (None, "") else str(u["key"]),
                key2=None if u.get("key2") in (None, "") else str(u["key2"]),
                pair=None if u.get("pair") is None else int(u["pair"]),
                s=None if u.get("s") is None or u.get("mode") != "nw" else float(u["s"]),
                cap=None if u.get("cap") in (None, "") else str(u["cap"]),
                kscale=None if u.get("kscale") in (None, "") else str(u["kscale"]).lower(),
                remove=None if u.get("remove") in (None, "") else str(u["remove"]),
                take=None if u.get("take") in (None, "") else str(u["take"]),
                rank=None if u.get("rank") in (None, "") else int(u["rank"]))
    if unit.mode == "nw":
        unit.k = None if u.get("alpha", u.get("k")) is None else float(u.get("alpha", u.get("k")))
    if unit.mode in ("keyed", "nw") and unit.direction:
        unit.direction, unit.k = fold_sign(str(unit.direction), unit.k)
    return unit


def _unit_yaml(u: Unit) -> dict:
    d = {k: v for k, v in asdict(u).items() if v is not None and not (k == "kind" and v == "neuron")
         and not (k == "mode" and v == "add")}
    if u.mode in ("gain", "query", "proj", "keyed", "nw"):
        d.pop("dose", None)
    if u.mode == "query":
        d["scale"] = d.pop("k")
    if u.mode == "proj":
        d["s"] = d.pop("k")
    if u.mode in ("keyed", "nw") and "k" in d:      # CHANGE-07: α は YAML では alpha(nw も同じ)
        d["alpha"] = d.pop("k")
    if u.mode == "route":
        d["delta"] = d.pop("dose")
    return d


# --- dose → ベクトル(§2.2, §13.3) ------------------------------------------------------------------

def random_direction(n_embd: int, seed: int, layer: int) -> np.ndarray:
    """一様ランダムな単位ベクトル(同じ seed・層なら同じ向き)。"""
    r = np.random.default_rng([seed, layer]).standard_normal(n_embd).astype(np.float32)
    return r / np.linalg.norm(r)


def _down_scale(weights, L: int) -> float:
    return (weights.meta.ffn_down_scale or {}).get(L, 1.0)


DirLoader = Callable[[str, int], np.ndarray]


def unit_vector(weights, stats, unit: Unit, dose_unit: DoseUnit = "rel", dirs: DirLoader | None = None) -> np.ndarray:
    """層 L の出力残差に足すベクトル v。
    rel:    dose · ρ_L · u_n           (u_n = W_down[:, n] / ‖W_down[:, n]‖)
    absmax: dose · absmax_n · s · W_down[:, n]
    raw:    dose · s · W_down[:, n]     (s = ffn_down.scale、無ければ 1)
    absmax と raw は「活性 a_n に定数を足す」量なので、ffn_down.scale があれば s を掛ける。
    方向(kind=direction)は d_L = dirs(名前, L)(対照の平均差 mean_A − mean_B)について
    rel: dose · ρ_L · d_L / ‖d_L‖、raw: dose · d_L(1.0 で平均差そのもの)。"""
    L = unit.layer
    if unit.kind == "direction":
        if dirs is None:
            raise GneError("BAD_RECIPE", "方向のユニットには方向の読み込み先が要ります(Session.vectors を使ってください)")
        d = np.asarray(dirs(unit.direction, L), dtype=np.float32)
        if dose_unit == "rel":
            nrm = float(np.linalg.norm(d))
            return (unit.dose * stats.rho(L) * d / nrm).astype(np.float32) if nrm > 0 else np.zeros_like(d)
        if dose_unit == "raw":
            return (unit.dose * d).astype(np.float32)
        raise GneError("BAD_RECIPE", "方向のユニットは dose_unit=rel か raw で使います")
    if unit.kind == "random":
        if dose_unit != "rel":
            raise GneError("BAD_RECIPE", "ランダム方向のユニットは dose_unit=rel でだけ使えます")
        return (unit.dose * stats.rho(L) * random_direction(weights.meta.n_embd, int(unit.seed), L)).astype(np.float32)
    if unit.kind in ("expert_neuron", "shared"):
        # MoE(CHANGE-05 §C): 書き込み方向の押し。専門家が選ばれたかどうかに関係なく全トークンに足す(ニューロン押しではない)
        col = (weights.expert_down(L, unit.expert) if unit.kind == "expert_neuron" else weights.shexp_down(L))[:, unit.neuron].copy()
        if dose_unit == "rel":
            return (unit.dose * stats.rho(L) * col / np.linalg.norm(col)).astype(np.float32)
        if dose_unit == "raw":
            return (unit.dose * col).astype(np.float32)
        raise GneError("BAD_RECIPE", "専門家のニューロンの add は dose_unit=rel か raw で使います")
    col = weights.down_column(L, unit.neuron)
    if dose_unit == "rel":
        nrm = float(np.linalg.norm(col))
        return (unit.dose * stats.rho(L) * col / nrm).astype(np.float32) if nrm > 0 else np.zeros_like(col)
    s = _down_scale(weights, L)
    if dose_unit == "absmax":
        return (unit.dose * stats.absmax(L, unit.neuron) * s * col).astype(np.float32)
    if dose_unit == "raw":
        return (unit.dose * s * col).astype(np.float32)
    raise GneError("BAD_RECIPE", f"dose_unit={dose_unit!r}")


def recipe_vectors(weights, stats, recipe: Recipe, dirs: DirLoader | None = None) -> dict[int, np.ndarray]:
    """レシピの各ユニットのベクトルを層ごとに合計する(§2.3)。"""
    out: dict[int, np.ndarray] = {}
    for u in recipe.add_units:                 # gain は control vector ではなく LoRA で当てる(§6.16)
        v = unit_vector(weights, stats, u, recipe.dose_unit, dirs)
        out[u.layer] = out[u.layer] + v if u.layer in out else v
    return out


def unit_details(weights, stats, recipe: Recipe, dirs: DirLoader | None = None) -> list[dict]:
    """各ユニットの大きさ。rel_push = ‖v‖ / ρ_L、add = 活性 a_n に足した相当量(符号つき)。
    方向のユニットは diff_rel = ‖平均差‖ / ρ_L(rel dose がこの値なら平均差と同じ大きさ)も返す。
    keyed(CHANGE-07)は方向・鍵・α と、鍵が反応した位置(ρ = 1)で足す大きさ norm = |α|·‖r_L‖・rel_push = |α|·‖r_L‖ / ρ_L・
    diff_rel = ‖r_L‖ / ρ_L(d_L は方向セットの生の平均差 r_L、その層のもの)。方向の読み込み先か ρ_L が無ければ None。"""
    rows = []
    for u in recipe.units:
        if u.mode == "keyed":
            rows.append(_keyed_detail(stats, recipe, u, dirs))
            continue
        if u.mode == "nw":
            rows.append({"layer": u.layer, "neuron": u.neuron, "kind": u.kind, "seed": None, "dose": 0.0, "norm": 0.0,
                         "rel_push": None, "rho": None, "add": None, "down_norm": None, "mode": "nw", "k": u.k, "alpha": u.k,
                         "direction": u.direction or recipe.default_direction, "key": u.key or recipe.default_key,
                         "key2": u.key2, "pair": u.pair, "s": u.s, "cap": u.cap, **({"rank": u.rank} if u.kind == "map" else {})})
            continue
        if u.mode in ("gain", "query", "route", "proj"):
            rows.append({"layer": u.layer, "neuron": u.neuron, "kind": u.kind, "seed": None,
                         "dose": u.dose if u.mode == "route" else 0.0, "norm": 0.0,
                         "rel_push": None, "rho": None, "add": None, "down_norm": None, "mode": u.mode, "k": u.k,
                         **({"head": u.head} if u.kind == "head" else {}),
                         **({"expert": u.expert} if u.expert is not None else {}),
                         **({"direction": u.direction, "seek": u.seek} if u.mode == "query" else {}),
                         **({"direction": u.direction or recipe.default_direction} if u.mode == "proj" else {})})
            continue
        v = unit_vector(weights, stats, u, recipe.dose_unit, dirs)
        norm = float(np.linalg.norm(v))
        try:
            rho = stats.rho(u.layer)
        except KeyError:
            rho = None
        d = {"layer": u.layer, "neuron": u.neuron, "kind": u.kind, "seed": u.seed, "dose": u.dose,
             "norm": norm, "rel_push": norm / rho if rho else None, "rho": rho, "add": None, "down_norm": None}
        if u.kind == "direction":
            d["direction"] = u.direction
            d["diff_rel"] = float(np.linalg.norm(dirs(u.direction, u.layer))) / rho if rho else None
        if u.kind == "neuron":
            dn = float(weights.down_norms(u.layer)[u.neuron])
            d["down_norm"] = dn
            d["add"] = float(np.sign(u.dose)) * norm / (dn * _down_scale(weights, u.layer))
        if u.kind in ("expert_neuron", "shared"):
            if u.expert is not None:
                d["expert"] = u.expert
            d["semantics"] = "direction"                     # MoE では書き込み方向の押し(CHANGE-05 §C、V22)
        rows.append(d)
    return rows


def _keyed_detail(stats, recipe: Recipe, u: Unit, dirs: DirLoader | None) -> dict:
    """unit_details の keyed の行(CHANGE-07)。α は raw(d_L = r_L、レシピの dose_unit とは独立)。
    norm = |α|·‖r_L‖ は direction_layer が own で方向の読み込み先があれば埋め、比べる数 |α|·‖r_L‖ / ρ_L はさらに ρ_L が
    あるときだけ埋める(base のときの r と、post-norm の補正・ffn_down.scale を入れた実際の書き込みは鍵の側で計算する)。"""
    dname = u.direction or recipe.default_direction
    d = {"layer": u.layer, "neuron": None, "kind": u.kind, "seed": None, "dose": 0.0, "norm": 0.0,
         "rel_push": None, "rho": None, "add": None, "down_norm": None, "mode": "keyed", "k": u.k, "alpha": u.k,
         "direction": dname, "key": u.key or recipe.default_key, "diff_rel": None,
         **({"expert": u.expert} if u.expert is not None else {})}
    if dirs is None or not dname or u.k is None or recipe.direction_layer != "own":
        return d
    try:
        rn = float(np.linalg.norm(np.asarray(dirs(dname, u.layer), dtype=np.float32)))
    except KeyError:
        return d
    d["norm"] = abs(u.k) * rn                         # ρ_L が無くても出せる
    if stats is None:
        return d
    try:
        rho = stats.rho(u.layer)
    except KeyError:
        return d
    d["rho"] = rho
    if rho:
        d["rel_push"], d["diff_rel"] = abs(u.k) * rn / rho, rn / rho
    return d


def cvec_buffer(n_layer: int, n_embd: int, vectors: dict[int, np.ndarray]) -> tuple[np.ndarray, int, int]:
    """ゼロ埋め (n_layer-1)*n_embd のバッファに vectors[L] を [(L-1)*n_embd : L*n_embd] へ置く。
    戻り値 (buf, il_start, il_end)。il_start/il_end は vectors に含まれる層の最小・最大。"""
    if not vectors:
        raise ValueError("vectors が空です")
    buf = np.zeros((n_layer - 1) * n_embd, dtype=np.float32)
    for L, v in vectors.items():
        L = int(L)
        if L == 0:
            raise ValueError("層 0 は control vector で操作できません(llama.cpp の仕様、§5.1)")
        if not 1 <= L < n_layer:
            raise ValueError(f"層 {L} は範囲外です(1..{n_layer - 1})")
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        if v.size != n_embd:
            raise ValueError(f"層 {L} のベクトル長 {v.size} が n_embd={n_embd} と違います")
        buf[(L - 1) * n_embd:L * n_embd] += v
    layers = sorted(int(L) for L in vectors)
    return buf, layers[0], layers[-1]


def export_cvec_gguf(vectors: dict[int, np.ndarray], path: str | Path, *, model_hint: str, n_layer: int,
                     extra: dict[str, str] | None = None) -> None:
    """cvector-generator の export_gguf と同じ形式で書く:
    general.architecture="controlvector", controlvector.model_hint, controlvector.layer_count,
    テンソル direction.{1..n_layer-1}(F32, 1D)。vectors に無い層はゼロ。"""
    n_embd = None
    for L, v in vectors.items():
        if int(L) == 0:
            raise ValueError("層 0 は control vector で操作できません")
        n_embd = np.asarray(v).size if n_embd is None else n_embd
        if np.asarray(v).size != n_embd:
            raise ValueError("層ごとのベクトル長がそろっていません")
    if n_embd is None:
        raise ValueError("vectors が空です")
    buf, _, _ = cvec_buffer(n_layer, n_embd, vectors)
    w = GGUFWriter(str(path), arch="controlvector")
    w.add_string("controlvector.model_hint", model_hint)
    w.add_int32("controlvector.layer_count", n_layer - 1)
    for k, val in (extra or {}).items():
        w.add_string(k, val)
    for L in range(1, n_layer):
        w.add_tensor(f"direction.{L}", buf[(L - 1) * n_embd:L * n_embd].copy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def load_cvec_like_common(paths_strengths: list[tuple[str | Path, float]]) -> tuple[int, np.ndarray]:
    """common/common.cpp の common_control_vector_load と同じ規則で読む(llama-cli の --control-vector 相当)。
    戻り値 (n_embd, data)。data は「layer 1 at [0]」、長さは最大の層番号 × n_embd。"""
    n_embd, data = -1, np.zeros(0, dtype=np.float32)
    for path, strength in paths_strengths:
        r = GGUFReader(str(path))
        cur_embd, cur = -1, np.zeros(0, dtype=np.float32)
        for t in r.tensors:
            head, _, idx = t.name.partition(".")
            if head != "direction" or not idx.lstrip("-").isdigit() or int(idx) < 0:
                raise ValueError(f"{path}: invalid/unparsable direction tensor layer index ({t.name})")
            layer = int(idx)
            if layer == 0:
                raise ValueError(f"{path}: invalid (zero) direction tensor layer index")
            if t.tensor_type != GGMLQuantizationType.F32:
                raise ValueError(f"{path}: invalid (non-F32) direction tensor type ({t.name})")
            if len(t.shape) != 1:
                raise ValueError(f"{path}: invalid (non-1D) direction tensor shape ({t.name})")
            vec = np.asarray(t.data, dtype=np.float32).reshape(-1)
            if cur_embd == -1:
                cur_embd = vec.size
            elif vec.size != cur_embd:
                raise ValueError(f"{path}: direction tensor does not match previous dimensions")
            if cur.size < cur_embd * layer:
                cur = np.concatenate([cur, np.zeros(cur_embd * layer - cur.size, dtype=np.float32)])
            cur[cur_embd * (layer - 1):cur_embd * layer] += vec * strength
        if n_embd != -1 and cur_embd != n_embd:
            raise ValueError(f"{path}: control vectors does not match previous dimensions")
        n_embd = cur_embd
        if data.size < cur.size:
            data = np.concatenate([data, np.zeros(cur.size - data.size, dtype=np.float32)])
        data[:cur.size] += cur
    return n_embd, data


def import_cvec_gguf(path: str | Path, *, source: Literal["exact", "generator"] = "exact") -> dict[int, np.ndarray]:
    """control vector GGUF → {層 L: ベクトル}。
    exact: direction.N を層 N の値として扱う。
    generator: llama-cvector-generator の 1 ずれ(l_out-il で測って direction.(il+1) に書く、§5.2)を補正し、
               direction.N を層 N-1 の測定値として扱う。"""
    n_embd, data = load_cvec_like_common([(path, 1.0)])
    out: dict[int, np.ndarray] = {}
    for i in range(data.size // n_embd):
        v = data[i * n_embd:(i + 1) * n_embd]
        if not np.any(v):
            continue
        N = i + 1
        out[N - 1 if source == "generator" else N] = v.copy()
    return out


# --- 他形式の書き出し(§6.5 export_vectors) -----------------------------------------------------------

LAYER_SEMANTICS = ("vectors[L] は層 L(0 始まり、GGUF の blk.L、HF の model.layers[L])の出力の残差に"
                   "全トークン位置で足すベクトル。llama.cpp の control vector では direction.L に当たる")


def export_vectors(vectors: dict[int, np.ndarray], path: str | Path, *,
                   fmt: Literal["cvec", "npz", "json", "safetensors"], n_layer: int, model_hint: str,
                   meta: dict | None = None) -> None:
    """cvec 以外は他ツール(HF の forward hook、repeng 等)向け。どの形式にも meta(model_id、レシピ等)を付ける。"""
    meta = {"layer_semantics": LAYER_SEMANTICS, "n_layer": n_layer, "model_hint": model_hint, **(meta or {})}
    vecs = {int(L): np.asarray(v, dtype=np.float32).reshape(-1) for L, v in sorted(vectors.items())}
    if fmt == "cvec":
        export_cvec_gguf(vecs, path, model_hint=model_hint, n_layer=n_layer,
                         extra={"gne.meta": json.dumps(meta, ensure_ascii=False)})
    elif fmt == "npz":
        np.savez(path, layers=np.array(list(vecs), dtype=np.int32),
                 **{f"layer_{L}": v for L, v in vecs.items()}, meta=json.dumps(meta, ensure_ascii=False))
    elif fmt == "json":
        Path(path).write_text(json.dumps({"meta": meta, "vectors": {str(L): v.tolist() for L, v in vecs.items()}},
                                         ensure_ascii=False))
    elif fmt == "safetensors":
        from safetensors.numpy import save_file
        save_file({f"direction.{L}": v for L, v in vecs.items()}, str(path),
                  metadata={k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for k, v in meta.items()})
    else:
        raise GneError("BAD_FORMAT", f"形式 {fmt!r} は cvec / npz / json / safetensors のどれかです")


# --- 焼き付け(§6.5.1) ------------------------------------------------------------------------------------

def bias_support(arch: str, table_path: str | Path | None = None) -> tuple[str | None, str, str]:
    """(mode, 理由, 確認した llama.cpp)。mode は "add"(新しい bias を足す)/ "existing"(既存 bias に加算)/ None。"""
    t = yaml.safe_load(Path(table_path or CONFIGS / "arch" / "bias_support.yaml").read_text(encoding="utf-8"))
    checked = t.get("checked_llama_cpp", "?")
    if arch in (t.get("optional") or []):
        return "add", "ローダが ffn_down.bias を任意テンソルとして作り、build_ffn に渡す", checked
    if arch in (t.get("required") or []):
        return "existing", "ローダが ffn_down.bias を必須で作る(既存の bias に加算する)", checked
    if arch in (t.get("ignored") or []):
        return None, "ローダは ffn_down.bias を受け付けるが、グラフが使わない(焼いても効かない)", checked
    return None, "ローダが ffn_down.bias を作らないので、足したテンソルで読み込みが拒否される(wrong number of tensors)", checked


@dataclass
class BakeReport:
    src: str
    dst: str
    arch: str
    mode: str
    layers: list[int]
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    n_tensors: int = 0


def copy_gguf_header(weights, dst: str | Path, *, tag: str, recipe: Recipe | None, strip: bool = False) -> GGUFWriter:
    """元の GGUF のメタデータを写した GGUFWriter を作る(general.name に tag を付け、gne.recipe にレシピを残す)。
    テンソルは呼び出し側が add_tensor_info → write_* で書く。bake(§6.5.1)と gain の書き換え(§6.16)で共用。
    strip なら gne の記録を残さない(元の gne.* も写さず、名前に印も付けない。人に渡すファイル用)。"""
    m = weights.meta
    r: GGUFReader = weights.reader
    w = GGUFWriter(str(dst), arch=m.arch, endianess=r.endianess)
    align = r.fields.get("general.alignment")
    if align is not None:
        w.data_alignment = int(align.contents())
    if strip:
        tag = ""
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF.") or (strip and f.name.startswith("gne.")):
            continue
        vtype = f.types[0]
        sub = f.types[-1] if vtype == GGUFValueType.ARRAY else None
        val = f.contents()
        if f.name == "general.name":
            val = f"{val}{tag}"
        w.add_key_value(f.name, val, vtype, sub_type=sub)
    if "general.name" not in r.fields:
        w.add_key_value("general.name", f"{m.name}{tag}", GGUFValueType.STRING)
    if not strip:
        w.add_key_value("gne.recipe", json.dumps(recipe.to_dict() if recipe else {}, ensure_ascii=False), GGUFValueType.STRING)
        w.add_key_value("gne.source_model_id", m.model_id, GGUFValueType.STRING)
    return w


def bake_bias_gguf(weights, vectors: dict[int, np.ndarray], src: str | Path, dst: str | Path, *,
                   recipe: Recipe | None = None) -> BakeReport:
    """v を blk.L.ffn_down.bias として書き込んだ派生 GGUF を作る。他のテンソルとメタデータは生バイトのまま写す。"""
    m = weights.meta
    pn = [li.index for li in weights.arch.layers if li.post_norm_ffn or li.has_post_ffn_norm]
    if pn:
        raise GneError("ARCH_UNSUPPORTED", f"arch {m.arch!r} は MLP の出力のあとに正規化があるので(層 {', '.join(map(str, pn[:6]))}{' …' if len(pn) > 6 else ''})、"
                       "bake は実行しません。理由: ffn_down.bias は正規化の前に足されるので、残差に足す control vector と等価にならないためです",
                       "代わりに control vector GGUF(gne export-cvec)を llama-cli / llama-server の --control-vector で使ってください")
    mode, reason, checked = bias_support(m.arch)
    if mode is None:
        raise GneError("ARCH_UNSUPPORTED", f"arch {m.arch!r} には bake できません: {reason}(表は llama.cpp {checked} のソースを読んで作った。"
                       "いま使っている llama.cpp が別の版なら、違うことがあります)",
                       "control vector GGUF(gne export-cvec)を llama-cli / llama-server の --control-vector で使ってください")
    if m.n_expert:
        raise GneError("ARCH_UNSUPPORTED", "MoE の専門家別 bias には対応していません")
    if Path(src).resolve() == Path(dst).resolve():
        raise GneError("BAD_ARGS", "--in と --out が同じファイルです")
    vecs = {int(L): np.asarray(v, dtype=np.float32).reshape(-1) for L, v in vectors.items()}
    for L, v in vecs.items():
        if not 0 <= L < m.n_layer or v.size != m.n_embd:
            raise GneError("BAD_RECIPE", f"層 {L} のベクトルが不正です(n_layer={m.n_layer}, n_embd={m.n_embd})")

    r: GGUFReader = weights.reader
    tag = f" +recipe:{recipe.name}" if recipe and recipe.name else " +recipe"
    w = copy_gguf_header(weights, dst, tag=tag, recipe=recipe)

    report = BakeReport(str(src), str(dst), m.arch, mode, sorted(vecs))
    plan: list[tuple[str, np.ndarray, GGMLQuantizationType]] = []   # (name, data, type)
    names = {t.name for t in r.tensors}
    for t in r.tensors:
        hit = re.fullmatch(r"blk\.(\d+)\.ffn_down\.bias", t.name)
        if hit and int(hit.group(1)) in vecs:
            L = int(hit.group(1))
            if t.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
                raise GneError("ARCH_UNSUPPORTED", f"{t.name} の型 {t.tensor_type.name} には加算できません")
            base = np.asarray(t.data, dtype=np.float32).reshape(-1)
            data = (base + vecs[L]).astype(np.float16 if t.tensor_type == GGMLQuantizationType.F16 else np.float32)
            plan.append((t.name, data, t.tensor_type))
            report.modified.append(t.name)
            continue
        plan.append((t.name, t.data, t.tensor_type))
        hit = re.fullmatch(r"blk\.(\d+)\.ffn_down\.weight", t.name)
        if hit and int(hit.group(1)) in vecs:
            L = int(hit.group(1))
            bname = f"blk.{L}.ffn_down.bias"
            if bname in names:
                continue                         # 既存 bias は上で加算する
            if mode != "add":
                raise GneError("ARCH_UNSUPPORTED", f"{bname} が必須の arch なのにファイルにありません")
            plan.append((bname, vecs[L].copy(), GGMLQuantizationType.F32))
            report.added.append(bname)
    for name, data, qtype in plan:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, data, _ in plan:
        w.write_tensor_data(data, tensor_endianess=r.endianess)
    w.close()
    report.n_tensors = len(plan)
    return report


# 足したユニットの数(候補の表の値)は、その部品だけを当てて測ったもの(レシピの欄・CLI・画面で同じ文、v0.10.1)
ADD_NOTE = ("足した部品の候補の表の数は、その部品だけを当てて測った値です。ほかの部品と合わせると効き方が変わるので、"
            "返事を確かめて強さを調整してください")
_DIRECTED = ("proj", "keyed", "nw")


# 強さを省いた射影のユニット(L:Hh・L:Nn・L:Ee:Nn・L:attn・L:ffn に @NAME だけ)。gne recipe-add とレシピの欄の「ユニットを足す」だけが
# 受け付け、強さ 1 で足す(ほかのコマンドの --unit は今までどおり :sS が要る)
_PROJ_NO_S_RE = re.compile(r"^(\d+):((?:[Hh]\d+)|(?:N\d+)|(?:E\d+:N\d+)|attn|ffn)(@[\w.\-]+)?$", re.I)
WEAK_NOTE = "1 は始めの値で、返事に出ないことが多い弱さです。強さを上げて、3 列チャット(CLI では gne chat --recipe)で確かめてください"


def default_proj_strength(spec: str) -> tuple[str, bool]:
    """強さ(:sS)を省いた射影のユニットに :s1 を入れる(v0.10.1)。戻り値は (書き方, 省いていたか)。ほかの書き方はそのまま。"""
    m = _PROJ_NO_S_RE.match(str(spec).strip())
    if not m:
        return str(spec).strip(), False
    return f"{m.group(1)}:{m.group(2)}:s1{m.group(3) or ''}", True


def unit_identity(u: Unit, default_direction: str | None = None, default_key: str | None = None) -> tuple:
    """同じユニットかを決める鍵(レシピに 2 度入れない判定、v0.10.1)。層・種類・mode・番号(ヘッド・ニューロン・専門家・組の相手)と、
    方向・鍵(省いたものはレシピの既定で埋める)。強さ(dose・k)は含めない。同じ部品でも方向が違えば別のユニット。"""
    d = u.direction or (default_direction if u.mode in _DIRECTED else None)
    k = u.key or (default_key if u.mode in ("keyed", "nw") else None)
    if u.kind == "map":                             # FiSH+: 鍵は写像が持つ(レシピの既定の鍵は関係しない)
        k = None
    return (u.layer, u.kind, u.mode, u.head, u.neuron, u.expert, u.seed, u.pair, d, k, u.key2, u.seek)


def add_units(recipe: Recipe, units: list[Unit], *, replace: bool = False) -> tuple[Recipe, list[dict]]:
    """recipe にユニットを足したレシピ(元は変えない、v0.10.1)。同じユニット(unit_identity)がもうあれば、replace なら
    その行を新しい強さで置き換え(並びはそのまま)、そうでなければ GneError。方向を省いた proj・keyed・nw のユニットはレシピの
    既定の方向を使い(省いたまま書く)、既定も無ければ止める。戻り値は (新しいレシピ, [{label, action: added | replaced}])。"""
    import dataclasses
    dd, dk = recipe.default_direction, recipe.default_key
    out = [dataclasses.replace(u) for u in recipe.units]
    done = []
    for u in units:
        if u.mode in _DIRECTED and not (u.direction or dd):
            raise GneError("BAD_RECIPE", f"{u.label()}: 方向がありません",
                           "ユニットの最後に @方向の名前 を付けるか、既定の方向(default_direction)のあるレシピに足してください")
        if u.mode in ("keyed", "nw") and u.kind != "map" and not (u.key or dk):
            raise GneError("BAD_RECIPE", f"{u.label()}: 鍵がありません",
                           "ユニットに #鍵の名前 を付けるか、既定の鍵(default_key)のあるレシピに足してください")
        key = unit_identity(u, dd, dk)
        i = next((j for j, x in enumerate(out) if unit_identity(x, dd, dk) == key), None)
        if i is not None and not replace:
            raise GneError("BAD_RECIPE", f"{u.label()} はもうレシピにあります({out[i].label()})",
                           "強さを変えるなら --replace を付けてください(その行の強さを置き換えます)")
        if i is not None:
            was = out[i].label()
            out[i] = dataclasses.replace(u)
            done.append({"label": u.label(), "action": "replaced", "was": was})
        else:
            out.append(dataclasses.replace(u))
            done.append({"label": u.label(), "action": "added"})
    r = recipe.like(out)
    r.validate()
    return r, done


def combine_recipes(recipes: list[Recipe], name: str | None = None) -> Recipe:
    """複数のレシピのユニットを 1 つにまとめる。方向を省いた proj・keyed のユニットには元のレシピの既定の方向を、
    鍵を省いた keyed のユニットには既定の鍵を書き込むので、別の方向・鍵で作った組を重ねられる
    (LoRA は層と方向ごと、keyed は層と鍵ごとに 1 本にまとまる)。"""
    import dataclasses
    if not recipes:
        raise GneError("BAD_ARGS", "レシピがありません")
    for key, label in (("model_id", "モデル"), ("dose_unit", "dose_unit"), ("when", "when"), ("direction_layer", "direction_layer")):
        vals = {getattr(r, key) for r in recipes if getattr(r, key) is not None}
        if len(vals) > 1:
            raise GneError("BAD_RECIPE", f"{label} が違うレシピは重ねられません({', '.join(map(str, sorted(vals)))})")
    ablates = [r.ablate for r in recipes if r.ablate is not None]
    if len(ablates) > 1:
        raise GneError("BAD_RECIPE", "方向の射影消去(ablate)を持つレシピは 1 つまでです")
    units = []
    for r in recipes:
        for u in r.units:
            u = dataclasses.replace(u)
            if u.mode in ("proj", "keyed", "nw") and not u.direction:
                u.direction = r.default_direction
            if u.mode in ("keyed", "nw") and u.kind != "map" and not u.key:
                u.key = r.default_key
            units.append(u)
    first = recipes[0]
    return Recipe(units, first.model_id, dose_unit=first.dose_unit, name=name, when=first.when,
                  ablate=ablates[0] if ablates else None, sampling=next((r.sampling for r in recipes if r.sampling), None),
                  default_direction=first.default_direction, direction_layer=first.direction_layer,
                  default_key=first.default_key)
