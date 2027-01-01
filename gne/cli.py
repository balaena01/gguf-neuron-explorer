"""gne CLI。設計書 §7。gne.api の薄い皮。

共通オプション(--model, --root, --n-gpu-layers, --n-ctx, --n-seq-max, --seed, -v, --json)は
`gne --model X steer ...` と `gne steer --model X ...` のどちらの位置でも受け付ける。
--json のとき stdout には JSON だけを出す(§6.13 (a))。人向けの表示は stderr。
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import sys
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from .schemas import SCHEMA_VERSION
from .steer import GneError

app = typer.Typer(add_completion=False, no_args_is_help=True, help="GGUF の MLP ニューロンを調べて押す")
stats_app = typer.Typer(no_args_is_help=True, help="統計(残差ノルム ρ_L・ニューロン活性)")
app.add_typer(stats_app, name="stats")
lens_app = typer.Typer(no_args_is_help=True, help="一次ふるい(logit lens・steer lens)")
app.add_typer(lens_app, name="lens")
heads_app = typer.Typer(no_args_is_help=True, help="attention ヘッド(対照分析・注目先・調書、CHANGE-04)")
app.add_typer(heads_app, name="heads")
experts_app = typer.Typer(no_args_is_help=True, help="MoE の専門家(対照分析・調書、CHANGE-05)")
app.add_typer(experts_app, name="experts")
# gne direction(方向を作る)は、サブコマンドが無ければ従来どおり動くグループ。gne direction score は速い指標(CHANGE-06 B)
direction_app = typer.Typer(no_args_is_help=False, invoke_without_command=True)
app.add_typer(direction_app, name="direction")
nw_app = typer.Typer(no_args_is_help=True, help="FiSH(Formula-instantiated Scene-gated Hidden units): 計算で作るニューロン(mode: nw。ニューロンを学習なしで計算した重みで上書きする、docs/fish.md)")
app.add_typer(nw_app, name="nw")
from .modal_cli import modal_app  # noqa: E402
app.add_typer(modal_app, name="modal")
headproj_app = typer.Typer(no_args_is_help=True, help="ヘッドの方向成分の射影(mode: proj)の書き出し(CHANGE-06 E)")
app.add_typer(headproj_app, name="headproj")
inkling_app = typer.Typer(no_args_is_help=True, help="Inkling 2(inkling2_loop)専用: 中を読むだけの道具(docs/inkling2.md)")
app.add_typer(inkling_app, name="inkling")
chips_v2_app = typer.Typer(no_args_is_help=True, help="CHiPS v2: 反復・同一質問ペア(within)による段階的ステアリング、統合、同サイズ焼き込み")
app.add_typer(chips_v2_app, name="chips-v2")


@dataclass
class Common:
    model: Optional[Path] = None
    root: Optional[Path] = None
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    n_seq_max: int = 8
    seed: int = 0
    verbose: bool = False
    json: bool = False
    mmproj: Optional[Path] = None
    no_proj_correction: bool = False      # v0.9.0: 出力のあとに正規化がある層の射影・ablate を補正しない(v0.8.x と同じ計算)

    def merged(self, over: dict) -> Common:
        kw = {k: v for k, v in over.items() if v is not None and k not in ("verbose", "json", "no_proj_correction")}
        return replace(self, **kw, verbose=self.verbose or bool(over.get("verbose")),
                       json=self.json or bool(over.get("json")),
                       no_proj_correction=self.no_proj_correction or bool(over.get("no_proj_correction")))

    def session(self, model: Optional[Path] = None):
        from .api import Session
        path = model or self.model
        if path is None:
            raise GneError("BAD_ARGS", "GGUF を指定してください", "--model か環境変数 GNE_MODEL")
        s = Session(path, root=self.root, n_gpu_layers=self.n_gpu_layers, n_ctx=self.n_ctx,
                    n_seq_max=self.n_seq_max, seed=self.seed, verbose=self.verbose, progress=self.progress,
                    mmproj=self.mmproj)
        s.proj_correction = not self.no_proj_correction
        if s.weights.inkling is not None:            # Inkling 2: 使えるコマンドだけ通す(ほかは読み込む前に止める。inkling.py)
            from .inkling import check_command
            try:
                check_command(s.weights.inkling, getattr(self, "command", None))
            except GneError:
                s.close()
                raise
        return s

    def progress(self, done: int, total: int, stage: str) -> None:
        now = time.monotonic()
        if done != total and now - getattr(self, "_last_progress", 0.0) < 0.5:   # 0.5 秒ごとに間引く
            return
        self._last_progress = now
        if self.json:
            _emit({"progress": {"stage": stage, "done": done, "total": total}})
        else:
            print(f"\r{stage}: {done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)

    def human(self, text: str) -> None:
        print(text, file=sys.stderr if self.json else sys.stdout, flush=True)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")
    sys.stdout.flush()


def _json_default(x):
    import numpy as np
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


def _common_params() -> list[inspect.Parameter]:
    """各コマンドにも付ける共通オプション。既定値 None で受け、グループ側(gne --model X ...)の値に重ねる。"""
    K = inspect.Parameter.KEYWORD_ONLY
    return [
        inspect.Parameter("model", K, annotation=Optional[Path],
                          default=typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF ファイル")),
        inspect.Parameter("root", K, annotation=Optional[Path],
                          default=typer.Option(None, "--root", envvar="GNE_ROOT", help="保存先(既定 ~/.gne)")),
        inspect.Parameter("n_gpu_layers", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-gpu-layers", help="GPU に載せる層数(-1 = 全部)")),
        inspect.Parameter("n_ctx", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-ctx", help="コンテキスト長(シーケンス間で共有)")),
        inspect.Parameter("n_seq_max", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-seq-max", help="1 バッチの最大シーケンス数")),
        inspect.Parameter("seed", K, annotation=Optional[int], default=typer.Option(None, "--seed")),
        inspect.Parameter("mmproj", K, annotation=Optional[Path],
                          default=typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                               help="音声の入力に使う mmproj(既定はモデルと同じフォルダの mmproj*.gguf)")),
        inspect.Parameter("verbose", K, annotation=bool,
                          default=typer.Option(False, "--verbose", "-v", help="llama.cpp のログを出す")),
        inspect.Parameter("json", K, annotation=bool,
                          default=typer.Option(False, "--json", help="stdout に JSON だけを出す")),
        inspect.Parameter("no_proj_correction", K, annotation=bool,
                          default=typer.Option(False, "--no-proj-correction",
                                               help="出力のあとに正規化があるモデルで、射影(proj)と ablate を補正しない"
                                                    "(v0.8.x と同じ計算。記録の無い古いレシピを前と同じ効き方で当てるとき)")),
    ]


_COMMON_NAMES = [p.name for p in _common_params()]


def gne_command(typer_app: typer.Typer, name: str, schema_name: str | None = None):
    """本体 f(c: Common, holder: dict, ...) -> (payload, human_text, exit_code) をコマンドとして登録する。
    holder["session"] に Session を入れておくと、エンベロープの model_id と後始末に使う。"""

    def deco(f: Callable):
        sig = inspect.signature(f, eval_str=True)
        own = list(sig.parameters.values())[2:]                       # c と holder を除く
        ctx_param = inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=typer.Context)

        @functools.wraps(f)
        def wrapper(ctx: typer.Context, **kwargs):
            over = {k: kwargs.pop(k) for k in _COMMON_NAMES}
            c = (ctx.obj or Common()).merged(over)
            _run(c, schema_name or name, f, kwargs)

        wrapper.__signature__ = sig.replace(parameters=[ctx_param, *own, *_common_params()])
        wrapper.__annotations__ = {}
        typer_app.command(name)(wrapper)
        return f

    return deco


def gne_callback(typer_app: typer.Typer, name: str):
    """gne_command と同じ形の本体を、サブコマンドを持つグループの callback として登録する(サブコマンドが無いときだけ動く)。"""

    def deco(f: Callable):
        sig = inspect.signature(f, eval_str=True)
        own = list(sig.parameters.values())[2:]
        ctx_param = inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=typer.Context)

        @functools.wraps(f)
        def wrapper(ctx: typer.Context, **kwargs):
            if ctx.invoked_subcommand is not None:
                return
            over = {k: kwargs.pop(k) for k in _COMMON_NAMES}
            c = (ctx.obj or Common()).merged(over)
            _run(c, name, f, kwargs)

        wrapper.__signature__ = sig.replace(parameters=[ctx_param, *own, *_common_params()])
        wrapper.__annotations__ = {}
        typer_app.callback(invoke_without_command=True)(wrapper)
        return f

    return deco


def _envelope(command: str, c: Common, session=None) -> dict:
    if session is not None:
        return session.envelope(command)
    from .engine import Engine
    return {"schema_version": SCHEMA_VERSION, "command": command, "model_id": None,
            "llama_cpp_version": Engine.llama_cpp_version(), "seed": c.seed,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": []}


def _run(c: Common, command: str, f: Callable, kwargs: dict) -> None:
    holder: dict = {}
    code = 0
    c.command = command                              # c.session() が、Inkling 2 で使えるコマンドかを確かめる
    try:
        payload, human, code = f(c, holder, **kwargs)
        s = holder.get("session")
        if c.json:
            _emit({**_envelope(command, c, s), **payload})
        else:
            if human:
                c.human(human)
            for w in (s.warnings if s else []):
                print(f"警告: {w}", file=sys.stderr)
    except GneError as e:
        _fail(c, command, holder.get("session"), e.code, e.message, e.hint)
        code = 1
    except Exception as e:  # noqa: BLE001
        if c.verbose:
            import traceback
            traceback.print_exc()
        _fail(c, command, holder.get("session"), "INTERNAL", f"{type(e).__name__}: {e}", None)
        code = 1
    finally:
        s = holder.get("session")
        if s is not None:
            s.close()
    if code:
        raise typer.Exit(code)


def _fail(c: Common, command: str, session, code: str, message: str, hint: str | None) -> None:
    if c.json:
        _emit({**_envelope(command, c, session), "error": {"code": code, "message": message, "hint": hint}})
    else:
        print(f"エラー[{code}]: {message}" + (f"\nヒント: {hint}" if hint else ""), file=sys.stderr)


@app.callback()
def main(ctx: typer.Context,
         model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF ファイル"),
         root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT", help="保存先(既定 ~/.gne)"),
         n_gpu_layers: int = typer.Option(-1, "--n-gpu-layers", help="GPU に載せる層数(-1 = 全部)"),
         n_ctx: int = typer.Option(4096, "--n-ctx", help="コンテキスト長(シーケンス間で共有)"),
         n_seq_max: int = typer.Option(8, "--n-seq-max", help="1 バッチの最大シーケンス数"),
         seed: int = typer.Option(0, "--seed"),
         verbose: bool = typer.Option(False, "--verbose", "-v", help="llama.cpp のログを出す"),
         json_: bool = typer.Option(False, "--json", help="stdout に JSON だけを出す"),
         mmproj: Optional[Path] = typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                               help="音声の入力に使う mmproj(既定はモデルと同じフォルダの mmproj*.gguf)"),
         no_proj_correction: bool = typer.Option(False, "--no-proj-correction",
                                                 help="出力のあとに正規化があるモデルで、射影(proj)と ablate を補正しない(v0.8.x と同じ計算)")):
    ctx.obj = Common(model, root, n_gpu_layers, n_ctx, n_seq_max, seed, verbose, json_, mmproj, no_proj_correction)


# --- 表示の補助 ------------------------------------------------------------------------------------------

def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _table(rows: list[tuple[str, str]]) -> str:
    w = max(_width(k) for k, _ in rows)
    return "\n".join(f"{k}{' ' * (w - _width(k))}  {v}" for k, v in rows)


def parse_layers(spec: Optional[str]) -> Optional[list[int]]:
    """"all" / "10-16" / "1,5,9-12" → 層のリスト(all は None)。数の間は、コンマの代わりに空白でもよい("11 18 23")。
    層の指定を文字列で受ける所(--layers・--stack-layers、ジョブ・MCP・UI の layers / stack_layers)は、どれもこの関数で読む。"""
    if spec is None or spec.strip() == "all":
        return None
    out: list[int] = []
    parts = [x for x in re.sub(r"(?<=\d)\s+(?=\d)", ",", spec.strip()).split(",") if x.strip()]
    if not parts:
        raise GneError("BAD_ARGS", f"層の指定 {spec!r} を読めません", "all / 10-16 / 1,5,9-12")
    for part in parts:
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not m or (m.group(2) is not None and int(m.group(2)) < int(m.group(1))):
            raise GneError("BAD_ARGS", f"層の指定 {spec!r} を読めません", "all / 10-16 / 1,5,9-12")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out.extend(range(a, b + 1))
    return sorted(set(out))


def _keyed_who(kind: str, expert=None) -> str:
    """keyed の書き込み先の短い書き方(ユニットの記法と同じ: ffn / attn / S / Ee)。"""
    return {"ffn": "ffn", "attn": "attn", "shared": "S"}.get(kind, f"E{expert}")


def _units_text(units: list[dict]) -> str:
    rows = []
    for u in units:
        if u.get("mode") == "keyed":                         # CHANGE-07: α は raw(d = r_L)
            a = u.get("alpha", u.get("k"))
            size = ""
            if u.get("norm"):
                size = f"、鍵が反応する位置で |α|‖r_L‖={u['norm']:.2f}" + (
                    f"(残差ノルム ρ_L の {u['rel_push']:.2f} 倍)" if u.get("rel_push") is not None else "")
            rows.append(f"  L{u['layer']} {_keyed_who(u['kind'], u.get('expert'))} keyed α={a:+g} @{u.get('direction')} "
                        f"#{u.get('key')}(鍵 κ が反応する状態だけ方向を書く、LoRA で当てる{size})")
            continue
        who = {"neuron": f"N{u['neuron']}", "random": f"random{u['seed']}", "head": f"H{u.get('head')}"}.get(
            u["kind"], f"dir:{u.get('direction')}")
        if u.get("mode") == "proj":                          # CHANGE-06(ニューロンは ffn_down の列)
            rows.append(f"  L{u['layer']} {who} s{u['k']:g} @{u.get('direction')}"
                        f"(書き込みの方向成分を {u['k']:g} 倍ぶん引く、LoRA で当てる)")
            continue
        if u.get("mode") == "query":
            rows.append(f"  L{u['layer']} {who} query {u.get('direction')} ×{u['k']:g}")
            continue
        if u.get("mode") == "route":
            rows.append(f"  L{u['layer']} E{u.get('expert')} route {u['dose']:+g}")
            continue
        if u.get("mode") == "gain":
            rows.append(f"  L{u['layer']} {who} ×{u['k']:g}(gain: 出力を {u['k']:g} 倍、LoRA で当てる)")
            continue
        rp = f"rel_push {u['rel_push']:.2f}、ρ={u['rho']:.2f}" if u.get("rel_push") is not None else "ρ 不明"
        add = f"、活性に {u['add']:+.3g} 相当" if u.get("add") is not None else ""
        if u.get("diff_rel") is not None:
            add += f"、平均差の {u['norm'] / (u['diff_rel'] * u['rho']):.2f} 倍"
        rows.append(f"  L{u['layer']} {who} dose {u['dose']:+g}: ‖v‖={u['norm']:.2f}({rp}{add})")
    return "\n".join(rows)


# --- info / probe / verify / bench ---------------------------------------------------------------------

def _span(a: int, b: int) -> str:
    return f"{a}" if a == b else f"{a}〜{b}"


def _inkling_rows(ink: dict) -> list[tuple[str, str]]:
    """gne info の Inkling 2 の行(層の並び・段の表・attention・専門家・gne の対応)。"""
    rows = []
    if ink["n_passes"] > 1:
        a, b = ink["core_start"], ink["core_end"] - 1
        rows.append(("繰り返し", f"層 {a}〜{b} を {ink['n_passes']} 回続けて実行(実行順の段 {ink['n_steps']}。2 回目以降は層 {a - 1} の"
                     f"出力からやり直し、前の回の流れをランク {ink['gate_rank']} のゲートで混ぜる"
                     + (")" if not ink.get("varying") else "。回数を変えて学習したモデル)")))
    starts = "・".join(str(L) for L in range(0, ink["n_stored"], ink["block"]))
    rows.append(("残差の流れ", f"層 {starts} で新しい流れが始まる(各副層は、それまでの流れと今の流れを RMS 正規化して、"
                 "学習された問いで重みづけして足したものを読む。深さ方向の注意)"))
    nh, nkv = ink.get("n_head"), ink.get("n_head_kv")
    nh = nh[0] if isinstance(nh, list) and len(set(nh)) == 1 else nh
    nkv = nkv[0] if isinstance(nkv, list) and len(set(nkv)) == 1 else nkv
    full = ink["full_layers"]
    rows.append(("attention", f"ヘッド {nh}(KV {nkv})、幅 {ink.get('head_dim')}、RoPE なし(相対位置のバイアス)。窓つき(sliding window、"
                 f"{ink['window']} トークン){len(ink['swa']) - len(full)} 層、全体を見る層 {', '.join(map(str, full))}"))
    ex = ink.get("experts") or {}
    types = "、".join(f"{k}: " + "・".join(f"{q} {len(Ls)} 層" for q, Ls in v.items()) for k, v in (ex.get("types") or {}).items())
    sc = ex.get("scaled_layers") or {}
    scaled = sorted({L for Ls in sc.values() for L in Ls})
    rows.append(("専門家", f"1 トークンで {ink.get('expert_used')} 個、幅 {ink.get('expert_width')}(ゲートとアップが 1 つのテンソル)、"
                 f"sigmoid で選び、選んだ重みを正規化して {ink.get('expert_weights_scale')} 倍"))
    rows.append(("専門家の重みの型", types + (f"。専門家ごとの倍率(.scale)がある層 {len(scaled)}: {', '.join(map(str, scaled))}" if scaled else "")))
    for g in ink["step_groups"]:
        p = g["pass"]
        what = f"層 {_span(*g['layers'])} の {p} 回目" if p else f"層 {_span(*g['layers'])}"
        full = f"、全体を見る層 {', '.join(map(str, g['full']))}" if g["full"] else ""
        rows.append((f"段 {_span(*g['steps'])}", f"{what}(llama.cpp の番号 {_span(*g['slots'])}、流れ {', '.join(map(str, g['streams']))}{full})"))
    rows.append(("gne の対応", "読み込み・情報・マップ・会話だけ。中を測る・書き換える機能は、理由を書いて止める"))
    return rows


@gne_command(app, "info")
def info(c: Common, holder: dict,
         load: bool = typer.Option(True, "--load/--no-load", help="llama.cpp で読み込めるか確かめる(R6)")):
    """GGUF メタデータ、arch 判定、警告、dequantize 可否、chat template、bake の可否。"""
    s = holder["session"] = c.session()
    d = s.info(load=load)
    m = d["meta"]
    b = d["bake"]
    rows = [
        ("file", f"{m['path']} ({m['file_size'] / 2**30:.2f} GiB)"),
        ("model_id", m["model_id"]),
        ("name / arch", f"{m['name']} / {m['arch']}"),
        ("n_layer / n_embd / n_ff", f"{m['n_layer']} / {m['n_embd']} / {m['n_ff']}"
         + (" (層ごとに異なる)" if m["n_ff_per_layer"] and len(set(m["n_ff_per_layer"])) > 1 else "")),
        ("n_vocab / n_expert", f"{m['n_vocab']} / {m['n_expert']}"),
        ("ffn_down 量子化型", m["ffn_down_qtype"]),
        ("output", "token_embd を共有(tied)" if m["tied_output"] else "output.weight"),
        ("post_ffw_norm / ffn_down.scale",
         f"{'あり' if m['has_post_ffn_norm'] else 'なし'} / {'あり' if m['ffn_down_scale'] else 'なし'}"),
        ("chat template", "あり" if m["has_chat_template"] else "なし"),
        # 足す押し方(add)を ffn_down.bias に焼く gne bake の可否。CHiPS の射影の焼き込み(headproj export --bake)とは別
        ("bake(add を bias に)", (f"可({b['mode']})" if b["supported"] else "不可") + f": {b['reason']}(表: {b['checked_llama_cpp']})"),
        ("統計", f"resid {'あり' if d['stats']['resid'] else 'なし'}、act の層 {d['stats']['act_layers'] or 'なし'}"),
    ]
    rw = d.get("residual_writers")
    if rw:
        rows.append(("残差ライター", ", ".join(f"{k} {n}" for k, n in rw["counts"].items())
                     + ("(グラフで確認済み)" if rw["verified"] else "(テンソル名で推定)")))
    ink = m.get("inkling")
    if ink:                                          # Inkling 2(docs/inkling2.md)
        rows += _inkling_rows(ink)
    lc = d["llama_cpp"]
    if lc is not None:
        rows.append(("llama.cpp", f"読み込み可(n_layer {lc['n_layer']}{'(実行順の段の数)' if ink else ''}, n_embd {lc['n_embd']}, "
                     f"n_vocab {lc['n_vocab']})"
                     if lc["ok"] else f"読み込めません: {lc['error']}(新しい llama.cpp でのビルドが必要かもしれません、R6)"))
        lp = lc.get("loop") if lc["ok"] else None
        if lp:                                       # 同じ層を 2 回実行するモデル(docs/sensenova_loop.md)
            kind = {"official": "公式の改造版", "guideboardlabs": "GuideboardLabs 版"}.get(lp.get("flavor"), "不明な改造版")
            rows.append(("2 回実行する層", f"{kind}。"
                         + ("2 本の流れの中の層の残差: 読める" if lp.get("inner_resid", True)
                            else "2 本の流れの中の層の残差: 読めない(third_party/sensenova-loop/official の 0001 で読める)")
                         + "、control vector: " + ("全部の層に届く" if lp["cvec_inner"]
                                                   else "2 本の流れの中の層には届かない(層 0〜3・出口の層・繰り返しの後の層だけ。third_party/sensenova-loop/guideboardlabs の 0001 で届く)")
                         + "、2 回目の層の名前: " + ("ある" if lp["per_visit_names"] else "無い(使っている改造版のフォルダの 0002 で付く)")
                         + "、書き換え: " + ("ユニットの回だけ" if lp["edits"] == "per_visit" else "両方の回")))
    sp = d.get("speed")
    if sp:
        rows.append(("GPU / CPU の層", f"GPU {sp['gpu_layers']} / CPU {sp['cpu_layers']}、推定の生成 {sp['decode_tok_s']:.0f} tok/s(1 本)"
                     + ("、gne bench の実測から" if sp["source"] == "bench" else "、既定の係数から")))
    ds = (d.get("stats") or {}).get("dose_spread")
    if ds:
        rows.append(("残差の偏り", "統計が v0.9.0 より前のものなので入っていません(gne stats resid で作り直すと出ます)" if ds.get("old")
                     else f"rel の強さ 1 = 大きい {ds['top']} 成分を除いた大きさの約 {ds['median']:.1f} 倍(層 3 以降の中央値。最大 "
                          f"{ds['max']:.1f} 倍、層 {ds['max_layer']})"))
    text = _table(rows)
    text += "".join(f"\n警告: {w}" for w in d["arch_warnings"]) or "\n警告なし: dense FFN、ニューロン押しは control vector と等価です"
    if d.get("workflow"):
        from .estimate import fmt_seconds
        text += "\n大型モデルの手順(全数の lens・sweep は重いので、逆引きから絞る):" + "".join(
            f"\n  {i}. {w['step']}(約 {fmt_seconds(w['seconds'])})" for i, w in enumerate(d["workflow"], 1))
    if rw and rw["warnings"]:
        text += "".join(f"\n射影消去: {w}" for w in rw["warnings"])
    return d, text, 0


@gne_command(app, "probe")
def probe(c: Common, holder: dict,
          list_names: bool = typer.Option(False, "--list-names", help="cb_eval で観測できるテンソル名の一覧"),
          layer: Optional[int] = typer.Option(None, "--layer", help="この層の名前だけ表示"),
          prompt: str = typer.Option("Who are you?", "--prompt")):
    """cb_eval で観測できるテンソル名(1 回 prefill)。"""
    from .capture import pick_act_name
    if not list_names:
        raise GneError("BAD_ARGS", "--list-names を付けてください")
    s = holder["session"] = c.session()
    e = s.engine
    e.allow_names = True                             # 名前だけを見る(Inkling 2 でも使える。値は読まない)
    names = e.list_names(e.tokenize_prompt(e.render_chat([{"role": "user", "content": prompt}])))
    groups: dict[str, set[int]] = {}
    other = []
    for n in names:
        mt = re.fullmatch(r"(.+)-(\d+)", n)
        if mt:
            groups.setdefault(mt.group(1), set()).add(int(mt.group(2)))
        elif not re.fullmatch(r"node_\d+", n) and " (" not in n:
            other.append(n)
    act_layer = layer if layer is not None else e.n_layer // 2
    act = pick_act_name(names, act_layer)
    shown = sorted(x for x in names if layer is None or x.endswith(f"-{layer}"))
    payload = {"layer": layer, "names": shown, "groups": {k: sorted(v) for k, v in sorted(groups.items())},
               "act_name": act}
    if layer is not None:
        return payload, "\n".join(shown) + f"\n→ ffn_down の入力: {act or '見つかりません'}", 0
    lines = [f"層ごとの名前(層の範囲、{e.n_layer} 層):"]
    for base in sorted(groups):
        ls = sorted(groups[base])
        rng = f"{ls[0]}..{ls[-1]}" if ls == list(range(ls[0], ls[-1] + 1)) else ",".join(map(str, ls))
        lines.append(f"  {base:<24} {rng}")
    lines.append("層に属さない名前: " + ", ".join(sorted(other)))
    lines.append(f"→ ffn_down の入力(層 {act_layer}): {act or '見つかりません'}")
    return payload, "\n".join(lines), 0


@gne_command(app, "verify")
def verify(c: Common, holder: dict,
           layer: Optional[int] = typer.Option(None, "--layer", help="検証する層(既定 n_layer/2)"),
           llama_completion: Optional[str] = typer.Option(None, "--llama-completion",
                                                          help="V4 の生成比較に使う llama-completion(既定: build/ か PATH)"),
           hf_model: Optional[str] = typer.Option(None, "--hf-model", help="V5: HF 形式のモデルディレクトリ"),
           hf_python: Optional[str] = typer.Option(None, "--hf-python", help="V5: torch と transformers がある python"),
           bench: bool = typer.Option(True, "--bench/--no-bench", help="V7 のベンチも回す"),
           markdown: Optional[Path] = typer.Option(None, "--markdown", help="結果の表を Markdown で保存")):
    """Phase 0 の等価性・層対応テスト一式(V1〜V8)。"""
    from dataclasses import asdict
    from .bench import bench_markdown, run_bench
    from .verify import VResult, Verifier, find_llama_completion
    s = holder["session"] = c.session()
    lc = llama_completion or find_llama_completion()
    v = Verifier(s.engine, s.weights, layer=layer, seed=c.seed)
    steps = [("V1", v.v1_shapes), ("V2", v.v2_ffn_linearity), ("V3", v.v3_cvec_layer),
             ("V4", lambda: v.v4_direction_file(lc)), ("V5", lambda: v.v5_neuron_push(hf_model, hf_python)),
             ("V6", v.v6_attention_sink), ("V11", v.v11_gain), ("V12", v.v12_when_gen)]
    small = s.meta.file_size < 2 * 2**30                         # bake を 2 つ作るので、大きいモデルでは LoRA だけ
    steps += [("V13", lambda: v.v13_ablation(bake=small)),
              ("V14", v.v14_lora_vs_bake if small else
               lambda: VResult("V14", "射影消去の LoRA と bake の一致", "skip",
                               "2 GiB 以上のモデルは省きます(gne ablate --bake --verify で確かめられます)"))]
    results, bench_result = [], None
    # 確かめる対象が無い検査は省く(失敗ではない)。MoE の検査は tests/test_change05.py と gne experts、残差の流れは V26
    why = {}
    if not s.engine.cvec_supported:
        why |= dict.fromkeys(("V3", "V4", "V12"), f"{s.meta.arch} のグラフは control vector を読みません")
    lp = s.engine.loop                               # 同じ層を 2 回実行するモデル: 2 本の流れの中の層の control vector が届くか
    if lp is not None and not s.engine.loop_inner_resid() and any(lp.inner(x) for x in (v.L, v.L + 1, v.L + 2)):
        from .loop import INNER_RESID_FIX, INNER_RESID_WHY
        raise GneError("ARCH_UNSUPPORTED", INNER_RESID_WHY + f"(--layer {v.L} は、その後の 2 層まで残差を読みます)",
                       INNER_RESID_FIX + "。--layer に 0、51、52 などを渡すと、手を入れない llama.cpp でも確かめられます")
    if lp is not None and not s.engine.loop_cvec_reaches():
        hint = ("(--layer に繰り返しの外の層か出口の層を渡すか、2 本の流れの両方に足す llama.cpp を使ってください: GuideboardLabs 版なら "
                "third_party/sensenova-loop/guideboardlabs の 0001。公式版は最初から両方に足す)")
        if lp.inner(v.L):
            why |= dict.fromkeys(("V4", "V12"), f"層 {v.L} は残差が 2 本の流れの中の層で、この llama.cpp では control vector が次の層に届きません{hint}")
        if any(lp.inner(x) for x in (v.L, v.L + 1, v.L + 2) if x < lp.n_layer):
            why["V3"] = f"層 {v.L}〜{v.L + 2} に 2 本の流れの中の層があり、この llama.cpp では control vector が次の層に届きません{hint}"
    if s.meta.n_expert:
        why |= dict.fromkeys(("V2", "V11", "V13", "V14"), "全層 MoE です。この検査は dense の ffn_down が前提です(MoE は V24 と gne experts で確かめます)")
    ink = s.weights.inkling is not None
    if ink:                                          # Inkling 2: 中を読む・書き換える検査は省く(トークン化の V8 だけ流す。docs/inkling2.md)
        why |= dict.fromkeys([vid for vid, _ in steps], "Inkling 2 は中を測る・書き換える機能にまだ対応していないので、この検査は省きます")
    steps = [(vid, (lambda vid=vid, fn=fn: VResult(vid, "省略", "skip", why[vid]) if vid in why else fn())) for vid, fn in steps]
    if s.engine.hc_streams:
        steps.append(("V26", v.v26_hc_streams))
    from .postnorm import entry, writer_layers, writer_sums_vresult
    if writer_layers(s.weights) or (entry(s.meta.arch) or {}).get("mixer_out"):   # 捕捉の表を使うモデル: 名前と式の検算(v0.9.0)
        steps.append(("V27", lambda: writer_sums_vresult(s)))

    def show(r):
        results.append(r)
        c.human(f"[{r.status.upper():4}] {r.id} {r.title}: {r.detail}")

    for vid, fn in steps:
        try:
            show(fn())
        except Exception as ex:  # noqa: BLE001
            show(VResult(vid, "例外", "fail", repr(ex)))
    if bench and ink:
        show(VResult("V7", "ベンチ", "skip", "Inkling 2 は control vector に対応していないので省きます"))
    elif bench and not s.engine.cvec_supported:
        show(VResult("V7", "ベンチ", "skip", "control vector を読まない arch です"))
    elif bench:
        bench_result = run_bench(s.engine, layer=v.L, reps=5)
        show(VResult("V7", "ベンチ", "info",
                     f"set_cvec+prefill {bench_result['set_plus_prefill_ms']:.1f} ms(うち再予約 {bench_result['reserve_ms']:.1f} ms)、"
                     f"prefill {bench_result['prefill_ms']:.1f} ms、decode 1 step {bench_result['decode_step_ms']:.1f} ms、"
                     f"生成 128 tok×4 {bench_result['gen']['batch']['ms']:.0f} ms", bench_result))
    else:
        show(VResult("V7", "ベンチ", "skip", "--no-bench"))
    show(v.v8_tokenize())
    n_fail = sum(not r.ok for r in results)
    if markdown:
        md = ["| ID | 結果 | 内容 |", "|---|---|---|"] + [f"| {r.id} | {r.status} | {r.detail.replace('|', '/')} |"
                                                       for r in results]
        markdown.write_text("\n".join(md) + "\n" + ("\n" + bench_markdown(bench_result) if bench_result else ""))
    payload = {"layer": v.L, "results": [json.loads(json.dumps(asdict(r), default=_json_default)) for r in results],
               "n_pass": len(results) - n_fail, "n_fail": n_fail}
    text = (f"\n{s.meta.name}({s.meta.model_id}): {len(results) - n_fail}/{len(results)} 合格"
            + (f"、{n_fail} 件不合格" if n_fail else ""))
    return payload, text, 1 if n_fail else 0


@gne_command(app, "bench")
def bench(c: Common, holder: dict,
          layer: Optional[int] = typer.Option(None, "--layer"),
          reps: int = typer.Option(10, "--reps"),
          gen_tokens: int = typer.Option(128, "--gen-tokens"),
          markdown: Optional[Path] = typer.Option(None, "--markdown", help="Markdown の表をこのファイルに追記")):
    """set_cvec / prefill / decode / 生成の実測(docs/measurements.md 向け)。結果は <root>/bench/<model_id>.json にも保存し、
    ジョブの時間の見積もりに使う。"""
    from .bench import bench_markdown, run_bench
    s = holder["session"] = c.session()
    r = run_bench(s.engine, layer=layer, reps=reps, gen_tokens=gen_tokens, seed=c.seed)
    bp = s.store.root / "bench" / f"{s.meta.model_id}.json"           # 見積もり(CHANGE-03 C)が実測を使う
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(json.dumps(r, default=_json_default, ensure_ascii=False, indent=1))
    md = bench_markdown(r)
    if markdown:
        with open(markdown, "a") as fh:
            fh.write(md + "\n")
    return {"bench": json.loads(json.dumps(r, default=_json_default))}, md, 0


# --- stats ------------------------------------------------------------------------------------------------

_CORPUS = typer.Option(None, "--corpus", help="テキストファイル(既定: configs/corpus/default.txt)")
_TOKENS = typer.Option(None, "--tokens", help="使うトークン数の上限(コーパス全体から等間隔に選ぶ)")
_LAYERS = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12")
_LAST = typer.Option(False, "--include-last-layer", help="最終層も含める(logits_all で全行を出す、R5)")
_CHUNK = typer.Option(512, "--chunk-tokens", help="1 シーケンスのトークン数")


@gne_command(stats_app, "resid", "stats resid")
def stats_resid(c: Common, holder: dict, corpus: Optional[Path] = _CORPUS, tokens: Optional[int] = _TOKENS,
                layers: str = _LAYERS, include_last_layer: bool = _LAST, chunk_tokens: int = _CHUNK):
    """残差ノルム ρ_L(position ≥ 1 の ‖l_out-L‖ の中央値など)を計算して保存する。"""
    s = holder["session"] = c.session()
    d = s.stats_resid(corpus=corpus, tokens=tokens, layers=parse_layers(layers),
                      include_last_layer=include_last_layer, chunk_tokens=chunk_tokens)
    st = d["stats"]
    rest = st.get("p50_rest") or [None] * len(st["layers"])
    rows = [f"  L{L:<3} p10 {a:8.2f}  p50 {b:8.2f}  p90 {q:8.2f}" + (f"  偏り {b / r:5.2f} 倍" if r else "")
            for L, a, b, q, r in zip(st["layers"], st["p10"], st["p50"], st["p90"], rest, strict=True)]
    text = (f"{d['path']}({st['n_tokens']} トークン/層、コーパス {d['corpus']['sha']}、{d['seconds']:.1f} 秒)\n"
            + "\n".join(rows)
            + "\n偏り = p50 ÷ 大きい 8 成分を除いた大きさの中央値(rel の強さ 1 が、偏りを除いた大きさの何倍にあたるか)")
    for w in s.warnings:
        if "偏って" in w:
            text += f"\n警告: {w}"
    ds = s.dose_spread()
    if ds and ds.get("warn"):
        text += (f"\n警告: このモデルでは強さ(rel)1 は、偏りを除いた大きさの約 {ds['median']:.1f} 倍にあたります(偏りの少ないモデルでは"
                 "約 1.3 倍)。弱めの強さから試してください")
    return d, text, 0


@gne_command(stats_app, "act", "stats act")
def stats_act(c: Common, holder: dict, corpus: Optional[Path] = _CORPUS, tokens: Optional[int] = _TOKENS,
              layers: str = _LAYERS, include_last_layer: bool = _LAST, chunk_tokens: int = _CHUNK):
    """ニューロン活性の統計(|a| の absmax・q50/q99/q999・RMS・平均)を計算して保存する。"""
    s = holder["session"] = c.session()
    d = s.stats_act(corpus=corpus, tokens=tokens, layers=parse_layers(layers),
                    include_last_layer=include_last_layer, chunk_tokens=chunk_tokens)
    rows = [f"  L{r['layer']:<3} {r['tensor_name']:<18} absmax 中央値 {r['absmax_median']:.3g}  "
            f"q999 中央値 {r['q999_median']:.3g}  rms 中央値 {r['rms_median']:.3g}" for r in d["layers"]]
    text = f"{len(d['layers'])} 層を保存(コーパス {d['corpus']['sha']}、{d['seconds']:.1f} 秒)\n" + "\n".join(rows)
    return d, text, 0


# --- steer / export / import / bake --------------------------------------------------------------------

_RECIPE = typer.Option(None, "--recipe", help="レシピ YAML")
_UNIT = typer.Option(None, "--unit", help="L:N:dose(例 14:8949:+1.0)、L:random:SEED:dose、gain は L:N:x2、方向は L:dir:NAME:dose、ヘッドは L:Hh:xk(例 21:H7:x0)、ヘッドの方向成分の射影は L:Hh:sS@NAME(例 33:H16:s6@evil)、鍵つきの書き込みは L:ffn:keyed:aα@NAME#KEY(例 19:ffn:keyed:a1@zundamon_endings#zundamon_endings、attention は L:attn:keyed:…)。複数可")
_WORKERS = typer.Option(None, "--workers", help="auto か名前のカンマ区切り: gne worker に分けて投げ、終わるまで待つ(CHANGE-03 B)")
_YES = typer.Option(False, "--yes", help="見積もりが 30 分を超えても走らせる")
_BUDGET = typer.Option(None, "--budget", help="時間の予算(30m・2h・90s)。収まるように候補や窓を絞る")
_DOSE_UNIT = typer.Option(None, "--dose-unit", help="rel / absmax / raw(既定はレシピの値、--unit なら rel)")
_SCALE = typer.Option(1.0, "--scale", help="全ユニットの dose に掛ける係数")
_ABLATE = typer.Option(None, "--ablate", help="方向の射影消去(§6.17): NAME、NAME@層、NAME:倍率(例 evil@10:0.5)。LoRA で当てる")
_LORA_WHEN = typer.Option("all", "--lora-when", help="LoRA(gain・proj・keyed・nw など)を当てる位置: all(既定、全位置)/ prompt(プロンプトを読む間だけ)/ reply(生成するトークンだけ)")
_WHEN = typer.Option(None, "--when", help="足す位置(§6.15): all / gen / assistant / skip-replies / after:<文字列> / ramp:<a>-<b>。既定はレシピの値(無ければ all)")
_TEMP = typer.Option(None, "--temperature", help="サンプリングの温度。サンプリングの値をどれか付けるか、レシピに sampling があればサンプリング"
                                                 "(足りない値はレシピの sampling、無ければ llama-server の既定)。0 だけなら greedy")
_TOP_K = typer.Option(None, "--top-k", help="サンプリングの top-k(0 で切らない)")
_TOP_P = typer.Option(None, "--top-p", help="サンプリングの top-p")
_MIN_P = typer.Option(None, "--min-p", help="サンプリングの min-p")
_PRES = typer.Option(None, "--presence-penalty", help="サンプリングの presence penalty(この返事で出たトークンのロジットから引く)")
_SSEED = typer.Option(None, "--sample-seed", help="サンプリングの乱数(既定は毎回ランダム)")
_GREEDY = typer.Option(False, "--greedy", help="レシピに sampling があっても greedy で生成する")


def _sampling(recipe, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed):
    """CLI の値とレシピの sampling → engine.Sampling(greedy なら None)。"""
    import random

    from .engine import Sampling
    from .steer import sampling_values
    given = {k: v for k, v in (("temperature", temperature), ("top_k", top_k), ("top_p", top_p), ("min_p", min_p),
                               ("presence_penalty", presence_penalty)) if v is not None}
    if greedy:
        if given or sample_seed is not None:
            raise GneError("BAD_ARGS", "--greedy とサンプリングの値は一緒に使えません")
        return None
    base = recipe.sampling if recipe is not None else None
    if not given and sample_seed is None and base is None:
        return None
    if set(given) == {"temperature"} and given["temperature"] <= 0:
        return None
    vals = sampling_values(given, base=base, seed=False)
    return Sampling(**vals, seed=sample_seed if sample_seed is not None else random.randrange(2 ** 31))


def _sampling_text(sp) -> str:
    if sp is None:
        return "greedy"
    return (f"サンプリング(温度 {sp.temperature:g}・top-k {sp.top_k}・top-p {sp.top_p:g}・min-p {sp.min_p:g}・"
            f"presence {sp.presence_penalty:g}・seed {sp.seed})")


@gne_command(app, "steer")
def steer(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
          dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
          prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="ユーザーの発話"),
          system: Optional[str] = typer.Option(None, "--system", help="system プロンプト"),
          max_tokens: int = typer.Option(128, "--max-tokens"),
          compare: bool = typer.Option(False, "--compare", help="無介入の生成も並べる(サンプリングなら同じ seed)"),
          when: Optional[str] = _WHEN, ablate: Optional[str] = _ABLATE,
          temperature: Optional[float] = _TEMP, top_k: Optional[int] = _TOP_K, top_p: Optional[float] = _TOP_P,
          min_p: Optional[float] = _MIN_P, presence_penalty: Optional[float] = _PRES,
          sample_seed: Optional[int] = _SSEED, greedy: bool = _GREEDY,
          contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合 YAML: その validate で効果を測り、ランダムな対照レシピと比べる(null_pct)"),
          random_controls: int = typer.Option(16, "--random-controls", help="--contrast: 対照レシピ(同じ大きさのランダムな向き)の本数"),
          contrast_sample: bool = typer.Option(False, "--contrast-sample", help="--contrast: greedy ではなくレシピのサンプリング(--temperature などで上書き)で生成する。乱数は無介入・レシピ・対照で同じ"),
          contrast_seeds: int = typer.Option(4, "--contrast-seeds", help="--contrast-sample: 1 プロンプトあたりの本数"),
          contrast_tokens: int = typer.Option(64, "--contrast-tokens", help="--contrast: 生成する長さ"),
          contrast_prompts: Optional[Path] = typer.Option(None, "--contrast-prompts", help="--contrast: 検証プロンプトを差し替える YAML(文字列のリスト、または対照集合なら reactivity の with か user_prompts)"),
          audio: Optional[list[Path]] = typer.Option(None, "--audio", help="音声ファイル(wav / mp3 / flac)をユーザーの発話にする。--prompt があれば音声の後に文を足す。mmproj が要る"),
          lora_when: str = _LORA_WHEN,
          first_token: Optional[str] = typer.Option(None, "--first-token", help="応答の最初をこのトークンに決めて続きを書かせる(文字か #<ID>。無介入・レシピの両方。例 '◇'。原因の切り分け用。出力は決めたトークンを含む)")):
    """レシピまたは単発指定でプロンプトに回答する(既定は greedy、1 本ずつ)。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale, when=when, ablate=ablate)
    sp = _sampling(r, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed)
    if prompt is None and contrast is None and not audio:
        raise GneError("BAD_ARGS", "--prompt か --audio か --contrast が要ります")
    if prompt is not None or audio:
        d = s.steer(r, prompt=prompt, system=system, max_tokens=max_tokens, compare=compare, sampling=sp, lora_when=lora_when,
                    audio=audio, first_token=first_token)
    else:                                       # --contrast だけ: 生成はせず、対照集合での効果だけを測る
        vecs, details = s.vectors(r)
        d = {"messages": [], "recipe": r.to_dict(), "units": details, "layer_norms": s._norms(vecs), "when": r.when,
             "sampling": None, "baseline": None, "steered": None, "differs": None}
    if contrast is not None:
        csp = None
        if contrast_sample:                       # レシピを詰めたときの条件に合わせる。seed は固定(既定 0)で、同じ乱数で比べる
            from .engine import Sampling
            from .steer import SAMPLING_PRESETS, sampling_values
            given = {k: v for k, v in (("temperature", temperature), ("top_k", top_k), ("top_p", top_p), ("min_p", min_p),
                                       ("presence_penalty", presence_penalty)) if v is not None}
            vals = sampling_values(given, base=r.sampling or SAMPLING_PRESETS["common"], seed=False)
            csp = Sampling(**vals, seed=sample_seed if sample_seed is not None else 0)
        d["behavior"] = s.behavior_null(r, contrast, random_controls=random_controls, max_tokens=contrast_tokens,
                                        sampling=csp, seeds=contrast_seeds, prompts=contrast_prompts)
    parts = [f"ユニット({r.dose_unit}、位置 {r.when}、{_sampling_text(sp)}):\n" + (_units_text(d["units"]) or "  なし")
             + (f"\n  {r.ablate.label()}(LoRA)" if r.ablate else "")]
    if d["baseline"] is not None:
        parts.append(f"── 無介入 ──({d['baseline']['finish']}, {d['baseline']['n_gen']} tok)\n{d['baseline']['text']}")
    label = ", ".join([u.label() for u in r.units] + ([r.ablate.label()] if r.ablate else []))
    if d["steered"] is not None:
        parts.append(f"── 介入: {label} ──({d['steered']['finish']}, {d['steered']['n_gen']} tok)\n{d['steered']['text']}")
    if d["differs"] is not None:
        parts.append("無介入との差: " + ("あり" if d["differs"] else "なし(同じ列)"))
    b = d.get("behavior")
    if b is not None:
        cs = b["ctrl"]
        how = (f"サンプリング(温度 {b['sampling']['temperature']:g}・seed {b['sampling']['seed']})× {b['seeds']} 本"
               if b.get("sampling") else "greedy")
        line = (f"対照集合での効果({b['mode']}、{b['n_prompts']} プロンプト × {how} = {b.get('n_samples', b['n_prompts'])} 本、"
                f"{b.get('max_tokens', 64)} トークン、位置 {b['when']}): 一致率 {b['base_rate']:.2f} → "
                f"{b['rate']:.2f}(効果 {b['effect']:+.2f})\n  例: {b['sample'][:160]!r}")
        if b["random_controls"]:
            line += (f"\n  ランダムな対照 {b['random_controls']} 本: 効果 p50 {cs['p50']:+.2f}・p95 {cs['p95']:+.2f}・"
                     f"最大 {cs['max']:+.2f} → null_pct {b['null_pct']:.2f}"
                     + ("" if b["null_pct"] is not None and b["null_pct"] >= 0.95 else "(0.95 未満: 対照と区別できない)"))
        else:
            line += "\n  対照なし(add ユニットも ablate も無いレシピ)"
        parts.append(line)
    return d, "\n\n".join(parts), 0


_EXT = {"cvec": ".cvec.gguf", "npz": ".npz", "json": ".json", "safetensors": ".safetensors"}


@gne_command(app, "export-cvec")
def export_cvec(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
                out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力ファイル(既定 <root>/export/<レシピ名>.*)"),
                fmt: str = typer.Option("cvec", "--format", help="cvec / npz / json / safetensors"),
                verify: bool = typer.Option(False, "--verify", help="llama-completion --control-vector で greedy 出力を比べる"),
                verify_prompt: str = typer.Option("Who are you?", "--verify-prompt"),
                llama_completion: Optional[str] = typer.Option(None, "--llama-completion")):
    """レシピ → control vector GGUF(llama-cli / llama-server の --control-vector 用)。他形式も可。"""
    if fmt not in _EXT:
        raise GneError("BAD_FORMAT", f"--format {fmt!r} は cvec / npz / json / safetensors のどれかです")
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale)
    path = out or s.store.export_dir() / f"{r.name or 'units'}{_EXT[fmt]}"
    d = s.export_cvec(r, path, fmt=fmt, verify=verify, verify_prompt=verify_prompt, llama_completion=llama_completion)
    text = f"{d['path']}({fmt}、層 {', '.join(d['layer_norms'])})\n" + _units_text(d["units"])
    if d.get("llama_server_args"):
        text += f"\nレシピのサンプリング(cvec には入らないので llama-server 側で付ける): {d['llama_server_args']}"
    v = d["verify"]
    if v:
        text += (f"\n本家での再現({Path(v['tool']).name}、greedy {v['n_tokens']} トークン): "
                 f"{'一致' if v['match'] else '不一致'}、無介入との差: {'あり' if v['differs_from_baseline'] else 'なし'}")
        if not v["match"]:
            text += f"\n  gne:   {v['ours']!r}\n  llama: {v['theirs']!r}"
    return d, text, 0 if not v or v["match"] else 1


@gne_command(app, "import-cvec")
def import_cvec(c: Common, holder: dict, file: Path = typer.Argument(..., help="control vector GGUF"),
                source: str = typer.Option("exact", "--source", help="exact / generator(llama-cvector-generator の 1 ずれ補正)"),
                name: Optional[str] = typer.Option(None, "--name", help="保存名(既定はファイル名)")):
    """既存の control vector GGUF を方向として取り込む(逆引き用、<root>/reverse/<model_id>/)。"""
    if source not in ("exact", "generator"):
        raise GneError("BAD_ARGS", "--source は exact か generator です")
    s = holder["session"] = c.session()
    d = s.import_cvec(file, source=source, name=name)
    text = f"{d['path']}(source={source})\n" + "\n".join(f"  L{L}: ‖v‖={n:.2f}" for L, n in d["layer_norms"].items())
    return d, text, 0


@gne_command(app, "bake")
def bake(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
         in_path: Optional[Path] = typer.Option(None, "--in", help="元の GGUF(既定 --model)"),
         out: Path = typer.Option(..., "--out", help="焼いた GGUF の出力先"),
         verify: bool = typer.Option(False, "--verify", help="焼いた GGUF と 元モデル + cvec の greedy 出力を比べる(V9)"),
         verify_prompt: str = typer.Option("Who are you?", "--verify-prompt")):
    """レシピを FFN バイアス(blk.L.ffn_down.bias)として焼き付けた GGUF を作る(対応 arch のみ)。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in と --model が違うファイルです")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale)
    d = s.bake(r, out, verify=verify, verify_prompt=verify_prompt)
    rep, v = d["report"], d["verify"]
    text = (f"{rep['dst']}({rep['arch']}、mode={rep['mode']}、追加 {rep['added'] or 'なし'}、加算 {rep['modified'] or 'なし'})\n"
            + _units_text(d["units"]))
    ok = True
    if v:
        verdict = "完全一致" if v["exact"] else ("合格(僅差の分岐)" if v["match"] else "不一致")
        text += (f"\n検証(greedy {v['n_tokens']} トークン): 元モデル + cvec と{verdict}"
                 + (f"、{v['summary']}、次トークン KL {v['kl_next']:.2e}" if v["kl_next"] is not None else "")
                 + f"、無介入との差: {'あり' if v['differs_from_baseline'] else 'なし'}")
        ok = v["differs_from_baseline"] and (v["match"] or not v["ours"])
    return d, text, 0 if ok else 1


@gne_command(app, "gain")
def gain(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         scale: float = _SCALE,
         out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力(既定 <root>/export/<レシピ名>.lora.gguf、--bake なら -gain.gguf)"),
         bake: bool = typer.Option(False, "--bake", help="LoRA ではなく、W_up を書き換えた GGUF を作る"),
         in_path: Optional[Path] = typer.Option(None, "--in", help="--bake の元の GGUF(既定 --model)"),
         requant: str = typer.Option("auto", "--requant", help="--bake の書き方: auto(パッチで書ければスケールパッチ、書けなければ q8_0。keyed を含むならテンソルごとに、元が Q8_0 なら Q8_0 のまま、それ以外は f16。Q8_0 のままでは編集の 1 割以上が丸めに消えるテンソルだけ f16)/ patch / q8_0 / f16 / keep(元が F32・F16・BF16 ならその型。専門家のテンソル ffn_down_exps は元の型を保ち、編集しない専門家はバイトのまま。K-quant・IQ の専門家は q8_0)"),
         key: Optional[str] = typer.Option(None, "--key", help="#KEY を省いた keyed のユニットの鍵(gne direction key で作ったもの)"),
         direction: Optional[str] = typer.Option(None, "--direction", help="@NAME を省いた proj・keyed のユニットの方向"),
         strip_meta: bool = typer.Option(False, "--strip-meta", help="人に渡す版: gne の記録(gne.* のメタデータ・レシピ・名前の印)を残さない。LoRA では元のモデルを特定できる値(元のモデルの識別子、名前の欄に入る元のモデルの名前・レシピの名前)も書かず、名前の欄は --name(省くと adapter)"),
         name: Optional[str] = typer.Option(None, "--name", help="LoRA の名前の欄(general.name)。省くと「<元のモデルの名前> gain <レシピの名前>」、--strip-meta では adapter。--bake では使えない")):
    """gain ユニット(L:N:x2 など、出力を k 倍。ヘッドは L:Hh:xk)を LoRA アダプタ GGUF か書き換え GGUF に書き出す(§6.16)。
    ヘッドの方向成分の射影(proj)と鍵つきの書き込み(keyed、CHANGE-07)も同じ LoRA・焼き込みに入る。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in と --model が違うファイルです")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, scale=scale, default_key=key, default_direction=direction)
    out = out or s.default_export_path(r, bake=bake, kind="gain")
    d = s.gain(r, out, bake=bake, requant=requant, strip_meta=strip_meta, name=name)
    if bake:
        text = f"{d['path']}({d['bytes'] / 1e6:.1f} MB)、書き換え: " + ", ".join(_mod_text(m) for m in d["modified"])
        if d.get("method") == "patch":
            text += f"\nスケールパッチ({d['patch_bytes'] / 1e3:.1f} KB、量子化はそのまま)。当てた操作は {d['path']}.patch.json"
        text += "".join("\n" + ln for ln in _keyed_export_lines(d))
    else:
        rows = ([f"  L{L}: " + ", ".join(f"N{int(n)} ×{k:g}" for n, k in nk) for L, nk in (d.get("layers") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"H{int(h)} ×{k:g}" for h, k in hk) for L, hk in (d.get("heads") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"H{int(h)} s{sv:g}@{dn}" for h, sv, dn in x["heads"])
                   + f"(方向成分の射影、階数 {x['rank']}{'' if x['folded'] else '、方向が混ざっているので 1 に畳めない'})"
                   for L, x in (d.get("proj_layers") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"N{int(n)} s{sv:g}@{dn}" for n, sv, dn in x["neurons"])
                   + f"(ニューロンの方向成分の射影、ffn_down の階数 {x['rank']}{'' if x['folded'] else '、方向が混ざっているので 1 に畳めない'})"
                   for L, x in (d.get("proj_neuron_layers") or {}).items()]
                + _keyed_export_lines(d)
                + [f"  クエリ操作: {p}" for p in (d.get("query_loras") or [])])
        text = (f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA)" + "".join("\n" + r for r in rows)
                + "\n使い方: llama-cli -m <model> --lora " + d["path"])
    return d, text, 0


def _mod_text(m) -> str:
    """焼き込みで書き換えたテンソル 1 つ(分割の焼き込みは名前だけ)。keyed・proj は量子化し直しで失った分も出す。"""
    if isinstance(m, str):
        return m
    s = f"{m['tensor']}({m.get('from', m.get('type', '?'))} → {m.get('to', '?')}"
    if m.get("experts") is not None:            # 専門家の 3 次元テンソル(keyed の expert:e、CHANGE-07)
        s += "、専門家 " + ",".join(f"E{e}" for e in m["experts"])
        s += "、ほかの専門家は" + ("バイトのまま" if m.get("untouched") == "raw" else f"変換({m.get('untouched')})")
        if m.get("bytes_to") is not None and int(m["bytes_to"]) != int(m.get("bytes_from", m["bytes_to"])):
            s += f"、{int(m['bytes_from']) / 1e6:.1f} → {int(m['bytes_to']) / 1e6:.1f} MB"
    if m.get("requant_error") is not None:
        s += f"、丸めで失った分は編集の {m['requant_error'] * 100:.1f}%"
    if m.get("edit_kept") is not None:
        s += f"、残った編集 {m['edit_kept'] * 100:.1f}%"
    if m.get("fallback"):
        s += "、Q8_0 では編集が埋もれるので F16"
    return s + ")"


def _keyed_export_lines(d: dict, *, requant_line: bool = True) -> list[str]:
    """gain・headproj export の結果の keyed の行(CHANGE-07): 層ごとの書き込み先と階数(= その層の鍵の数)・鍵・方向と、
    焼き込みなら量子化し直しで失った分の最大(requant_line)。"""
    lines = []
    for L, x in (d.get("keyed_layers") or {}).items():
        tens = ", ".join(f"{n} 階数 {r}" for n, r in x["tensors"].items())
        lines.append(f"  L{L}: 鍵つきの書き込み {tens}(鍵 {', '.join(x['keys'])}、方向 {', '.join(x['directions'])})")
    err, kept = d.get("requant_error_max"), d.get("edit_kept_min")
    if requant_line and d.get("keyed_layers") and err is not None:
        bad = (kept < 0.9) if kept is not None else err > 0.5     # 残った編集の割合で見る(無ければ丸めのずれ)
        lines.append(f"  量子化し直しで失った分は編集の大きさの最大 {err * 100:.1f}%"
                     + (f"、残った編集は最小 {kept * 100:.1f}%" if kept is not None else "")
                     + ("(編集が丸めに埋もれています。--requant f16 か auto、または LoRA で配ってください)" if bad else ""))
    return lines


def _doses(text: str) -> list[float]:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"--doses {text!r} はカンマ区切りの数です(例 0,0.5,1)") from e


@gne_command(app, "eval")
def eval_cmd(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
             dose_unit: Optional[str] = _DOSE_UNIT,
             doses: Optional[str] = typer.Option(None, "--doses", help="レシピ全体に掛ける倍率(0 = 無介入は必ず入る。既定 0,0.25,0.5,0.75,1、"
                                                                     "Inkling 2 は 0,1)"),
             suite: Optional[Path] = typer.Option(None, "--suite", help="タスク集 YAML(既定 configs/eval/default.yaml)"),
             items: Optional[str] = typer.Option(None, "--items", help="Inkling 2: 問題の数 exact,format,mix,persona(既定 8,4,4,4。all で全部。"
                                                                    "等間隔に間引く)"),
             reasoning_tokens: Optional[int] = typer.Option(None, "--reasoning-tokens",
                                                            help="Inkling 2・思考あり: 思考の上限(トークン、既定 512)。思考と回答を合わせて、上限 + 回答の長さまで書かせる"),
             thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="思考あり / なしで描く(<think> の形のモデル。省くとモデルの既定: チャットテンプレートが既定で思考する形(Qwen3.x・Bonsai 2.5)なら思考あり、それ以外は思考なし)"
                                                     "。思考ありでは Inkling 2 と同じく、返事を読む指標を </think> の後の答えで測る(問題の数・倍率の既定も同じ)"),
             reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考の量(チャットテンプレートの reasoning_effort。Bonsai 2.5 は xhigh / medium / low。省くとテンプレートの既定)"),
             when: Optional[str] = _WHEN, lora_when: str = _LORA_WHEN,
             judge_model: Optional[Path] = typer.Option(None, "--judge-model", help="性格の採点に使う別の GGUF(任意)"),
             judge_target: Optional[str] = typer.Option(None, "--judge-target", help="採点させる目標の性格(例 'a yandere anime girl')"),
             name: Optional[str] = typer.Option(None, "--name", help="保存名(既定はレシピ名)"),
             ablate: Optional[str] = _ABLATE,
             compare_ablation: Optional[str] = typer.Option(None, "--compare-ablation",
                                                            help="方向 NAME の「上位ニューロンの消去(gain ×0)」と「方向の消去」を並べる(§6.17)"),
             top_neurons: int = typer.Option(20, "--top-neurons", help="--compare-ablation で消すニューロンの数"),
             from_layer: Optional[int] = typer.Option(None, "--from-layer", help="--compare-ablation: どの層で測った r を消すか"),
             random_controls: int = typer.Option(0, "--random-controls", help="各倍率で同じ大きさのランダムな対照レシピ N 本も測る(0 = なし)"),
             reactivity: Optional[Path] = typer.Option(None, "--reactivity", help="反応性も測る対照集合 YAML(reactivity の対と validate.match)"),
             head_controls: int = typer.Option(0, "--head-controls", help="--reactivity: ヘッドを同じ k のランダムなヘッドに替えた対照の本数"),
             control_pool: str = typer.Option("before", "--control-pool", help="proj の対照のヘッドの母集団: before(射影の値を測る層より前の全ヘッド)/ same-layers(同じ層、厳しい対照)"),
             compare_methods: bool = typer.Option(False, "--compare-methods", help="proj のレシピと同じ方向で、全層射影・ヘッドの方向成分・ヘッドの丸ごと倍率・ニューロンの消去を、効果をそろえて比べる(CHANGE-06 F.3)"),
             match_effect: Optional[float] = typer.Option(None, "--match-effect", help="--compare-methods: そろえる A 側の射影の値(省くとこのレシピの水準)"),
             score_layer: Optional[int] = typer.Option(None, "--score-layer", help="--compare-methods: 射影の値を測る層"),
             alloc: Optional[str] = typer.Option(None, "--alloc", help="gne heads allocate の結果(名前かパス)の組を、ヘッド数ごとに評価する(CHANGE-06 F.4)"),
             n_heads: Optional[str] = typer.Option(None, "--n-heads", help="--alloc: 評価するヘッド数(例 6,5,4,3)"),
             direction_metrics: bool = typer.Option(True, "--direction-metrics/--no-direction-metrics",
                                                    help="方向を使うレシピで、方向の指標(射影の値の下がり方・ずれ・判定の一致率)も測る"),
             dir_max_examples: int = typer.Option(64, "--dir-max-examples", help="方向の指標で読む質問の数(A・B それぞれ。0 = 全部)"),
             keyed: bool = typer.Option(True, "--keyed/--no-keyed",
                                        help="keyed のユニットを持つレシピで、eval の選択性(書き込みたい位置・書き込みたくない位置の残差の変化)・方式の比較・"
                                             "比較用の鍵(ラベルをシャッフルして同じ手順で作った鍵)との比較も測る"),
             keyed_contrast: Optional[str] = typer.Option(None, "--keyed-contrast",
                                                          help="keyed: 鍵を作った対照集合(configs/contrast/ の名前かパス)。"
                                                               "省くと方向を作った対照集合が鍵と同じならそれ"),
             keyed_examples: int = typer.Option(8, "--keyed-examples", help="keyed: 会話の組ごとに読む数(0 = 全部)"),
             keyed_pseudo: int = typer.Option(8, "--keyed-pseudo", help="keyed: eval の選択性を比べる比較用の鍵の本数(鍵のファイルにある比較用の鍵の本数まで)"),
             keyed_subset: Optional[str] = typer.Option(None, "--keyed-subset",
                                                        help="keyed: 読む例 even / odd / all(既定は鍵の作成と反対側)"),
             keyed_match: bool = typer.Option(True, "--keyed-match/--no-keyed-match",
                                              help="keyed: 方式の比較で add・gain・proj の大きさを、書き込みたい位置で keyed にそろえる(省くと速い)"),
             kld: Optional[Path] = typer.Option(None, "--kld", help="4 分野 KLD。未編集 B 側の prompt_ids / replies JSON"),
             tool_probes: Optional[Path] = typer.Option(None, "--tool-probes", help="ツール終端確率。未使用の検証用 probe を含む JSON"),
             kld_max_len: int = typer.Option(512, "--kld-max-len"),
             baseline: Optional[Path] = typer.Option(None, "--baseline", help="KLD 用の元 GGUF。--model に編集済み GGUF"),
             candidate_lora: Optional[list[str]] = typer.Option(None, "--candidate-lora", help="--model の元 GGUF に当てる PATH[:SCALE]"),
             mini18: bool = typer.Option(False, "--mini18", help="Mini-18。プログラム実行 2 問は別途採点"),
             quality_items: Optional[Path] = typer.Option(None, "--quality-items", help="同一条件で生成する設問 JSON"),
             quality_limit: Optional[int] = typer.Option(None, "--quality-limit", help="Mini-18 は 6000、ほかは 8192"),
             quality_out: Optional[Path] = typer.Option(None, "--quality-out", help="比較・採点に使用する評価 JSON の出力先"),
             yes: bool = _YES):
    """副作用チェック: 倍率ごとに能力(exact / format)・ppl・言語の混入・性格の変化量を測り、配布可の倍率を示す(§6.14)。"""
    if mini18 or quality_items:
        if quality_limit is None:
            quality_limit = 6000 if mini18 else 8192
        if c.n_ctx == 4096 and quality_limit >= c.n_ctx:
            c.n_ctx = quality_limit + 2048
    s = holder["session"] = c.session()
    if kld or tool_probes or mini18 or quality_items:
        from .inplace_bake import parse_lora_specs
        from .chips_quality import generate_rows, quality_items as load_items
        from .chips_kld import screen, screen_baked
        if any((unit, recipe, ablate, compare_ablation, alloc, suite, items, doses, compare_methods, reasoning_tokens)):
            raise GneError("BAD_ARGS", "CHiPS の評価モードは通常の eval と別に実行してください")
        if int(bool(kld or tool_probes)) + int(mini18) + int(bool(quality_items)) != 1:
            raise GneError("BAD_ARGS", "KLD、Mini-18、設問 JSON は別に実行してください")
        if quality_out and quality_out.exists():
            raise GneError("BAD_ARGS", "評価出力が既に存在します")
        loras = [(str(p), v) for p, v in parse_lora_specs(candidate_lora)] if candidate_lora else None
        if kld or tool_probes:
            if bool(baseline) == bool(loras):
                raise GneError("BAD_ARGS", "--baseline または --candidate-lora の片方を指定してください")
            opts = dict(traces=_chips_doc(kld) if kld else None, tools=_chips_doc(tool_probes) if tool_probes else None,
                        max_len=kld_max_len, loras=loras)
            if baseline:
                with c.session(model=baseline) as base:
                    result = screen_baked(base, s, **opts)
            else:
                result = screen(s.engine, s.engine, **opts)
            return _chips_result(dict(domains=result), quality_out)
        if baseline:
            raise GneError("BAD_ARGS", "生成評価はモデル別に実行して chips-v2 compare で比較します")
        from .mini18 import questions
        tests = questions() if mini18 else load_items(_chips_doc(quality_items))
        rows = list(generate_rows(s, tests, limit=quality_limit, thinking=thinking, effort=reasoning_effort, loras=loras))
        result = dict(rows=rows)
        if mini18:
            pending = [r["id"] for r in rows if r["passed"] is None]
            result.update(passed=sum(r["passed"] is True for r in rows), graded=len(rows)-len(pending), pending=pending)
        return _chips_result(result, quality_out)
    if baseline or candidate_lora or quality_out:
        raise GneError("BAD_ARGS", "--kld / --tool-probes / --mini18 / --quality-items を指定してください")
    if compare_ablation:
        if unit or recipe or ablate:
            raise GneError("BAD_ARGS", "--compare-ablation はレシピ(--recipe / --unit / --ablate)と一緒には使えません")
        d = s.eval_compare_ablation(compare_ablation, top=top_neurons, from_layer=from_layer, doses=_doses(doses),
                                    suite=suite, when=when)
        lines = [f"消去の比較 {d['direction']}(r は L{d['from_layer']}、上位 {d['top']} ニューロン vs 方向、{d['seconds']:.0f} 秒)→ {d['path']}",
                 f"振る舞いの判定: {d['match'] or '—'}(無介入の一致率 {format(d['base_rate'], '.2f') if d['base_rate'] is not None else '—'})",
                 f"  {'方法':<9} {'倍率':>5} {'一致率':>6} {'減少':>6} {'KL(B)':>7} {'能力低下':>8} {'ppl悪化':>8} {'混入':>6}"]
        for r_ in d["rows"]:
            f2 = lambda x, fmt: "—" if x is None else format(x, fmt)  # noqa: E731
            lines.append(f"  {('ニューロン' if r_['method'] == 'neurons' else '方向'):<9} {r_['dose']:>5g} {f2(r_['rate'], '.2f'):>6} "
                         f"{f2(r_['rate_drop'], '+.2f'):>6} {f2(r_['kl_b'], '.3f'):>7} {r_['capability_drop_pt']:>7.1f}pt "
                         f"{r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}%" + ("  配布可" if r_["shippable"] else ""))
        lines.append("消したニューロン: " + ", ".join(f"L{x['layer']} N{x['neuron']}({x['cos']:+.2f})" for x in d["neurons"][:10])
                     + (" …" if len(d["neurons"]) > 10 else ""))
        return d, "\n".join(lines), 0
    if alloc:                                            # CHANGE-06 F.4: ヘッド数の削減曲線
        d = s.eval_alloc_curve(alloc, n_heads=_ints(n_heads), suite=suite, when=when, random_controls=random_controls,
                               name=name)
        lines = [f"ヘッド数の削減曲線 {d['name']}(方向 {d['direction']}、L{d['score_layer']}、目標 {d['target']:g}、"
                 f"{d['seconds']:.0f} 秒)→ {d['path']}",
                 f"  {'数':>3} {'最大s':>6} {'残る':>5} {'能力低下':>8} {'ppl悪化':>8} {'混入':>6} {'下がり':>7} {'B直交':>7} {'一致率':>6}"]
        for r_ in d["rows"]:
            lines.append(f"  {r_['n_heads']:>3} {r_['s_max']:>6.2f} {r_['remain']:>5} {r_['capability_drop_pt']:>7.1f}pt "
                         f"{r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}% {_f(r_.get('dir_drop_a'), '+7.2f')} "
                         f"{_f(r_.get('drift_orth_b'), '7.4f')} {_f(r_.get('rate'), '6.2f')}"
                         + ("  ← allocate の推し" if r_["recommended"] else ""))
        return d, "\n".join(lines), 0
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, ablate=ablate)
    if compare_methods:                                  # CHANGE-06 F.3
        d = s.eval_compare_methods(r, match_effect=match_effect, score_layer=score_layer, top_neurons=top_neurons,
                                   suite=suite, when=when, name=name)
        lines = [f"方式の比較 {d['name']}(方向 {d['direction']}、L{d['score_layer']} の A 側の射影の値を {d['target']:.2f} にそろえた。"
                 f"無介入 A {d['base_score_a']:.2f} / B {d['base_score_b']:.2f}、{d['seconds']:.0f} 秒)→ {d['path']}",
                 f"  {'方式':<10} {'α':>6} {'A射影':>7} {'B直交':>7} {'能力低下':>8} {'ppl悪化':>8} {'混入':>6} {'一致率':>6}"]
        for r_ in d["rows"]:
            if r_.get("excluded"):
                lines.append(f"  {r_['method']:<10} 除外: {r_['excluded']}")
                continue
            lines.append(f"  {r_['method']:<10} {r_['alpha']:>6.3f} {r_['score_a']:>7.2f} {r_['drift_orth_b']:>7.4f} "
                         f"{r_['capability_drop_pt']:>7.1f}pt {r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}% "
                         f"{_f(r_['rate'], '6.2f')}" + ("  配布可" if r_["shippable"] else ""))
        lines.append("同じ A 側の射影の値の水準で比べた副作用(A射影 = A 側の射影の値)。報告には判定の一致率(外から見える指標)を主にする")
        return d, "\n".join(lines), 0
    dz = _doses(doses) if doses else None
    _gate(s, "eval", {"doses": dz, "suite": suite, "when": when, "random_controls": random_controls, "items": items,
                      "reasoning_tokens": reasoning_tokens,
                      "recipe": r, "keyed_metrics": keyed, "keyed_contrast": keyed_contrast,      # keyed の選択性の分も見積もる
                      "keyed_examples": keyed_examples or None, "keyed_pseudo": keyed_pseudo, "keyed_match": keyed_match,
                      "keyed_subset": keyed_subset}, yes, None)
    d = s.eval(r, doses=dz, suite=suite, when=when, lora_when=lora_when, judge_model=judge_model, judge_target=judge_target,
               name=name, random_controls=random_controls, reactivity=reactivity, head_controls=head_controls,
               control_pool=control_pool, direction_metrics=direction_metrics, dir_max_examples=dir_max_examples or None,
               keyed_contrast=keyed_contrast, keyed_metrics=keyed, keyed_examples=keyed_examples or None,
               keyed_match=keyed_match, keyed_pseudo=keyed_pseudo, keyed_subset=keyed_subset,
               **({"items": items, "reasoning_tokens": reasoning_tokens} if items is not None or reasoning_tokens is not None else {}),
               **({"thinking": thinking} if thinking is not None else {}),
               **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}))
    th = d["suite"]["thresholds"]
    nc = d.get("random_controls") or 0
    head = f"{'倍率':>5} {'能力':>6} {'低下pt':>6} {'ppl':>8} {'悪化%':>7} {'混入':>6} {'新語':>5} {'d4':>5} {'打切':>4}"
    if d["judge"]:
        head += f" {'judge':>5}"
    if nc:
        head += f" │ {'対照新語p95':>10} {'null':>5} {'対照低下p50':>10} {'対照悪化p50':>10}"
    rcd = d.get("reactivity")
    if rcd:
        head += f" │ {'あり':>5} {'なし':>5} {'反応性':>6}" + (f" {'対照p95':>7} {'null':>5}" if rcd["head_controls"] else "")
    dmx = d.get("direction_metrics")
    if dmx:                                              # CHANGE-06 F.1: 方向への射影の値と直交成分のずれ
        head += f" │ {'下がり':>7} {'A直交':>7} {'B直交':>7}" + (f" {'一致率':>6}" if dmx.get("behavior") else "") \
            + (f" {'null':>5}" if nc else "")
    inkd = d.get("inkling")
    if inkd:                                             # Inkling 2: 壊れた返事(空・思考の途中で切れた・ループ・回答が切れた)と回答の読み込み
        head += f" │ {'空':>3} {'思考切':>5} {'ループ':>5} {'回答切':>5} {'思考':>5} {'返事lp低下':>9}"
    kd = d.get("keyed")                                  # CHANGE-07 E: 結果の keyed(方式の比較・比較用の鍵、または skipped)
    ksel = any((row.get("keyed") or {}).get("selectivity") is not None for row in d["rows"])
    knull = ksel and any((row.get("keyed") or {}).get("null_pct") is not None for row in d["rows"])
    if ksel:                                             # 行の keyed: 目的の層の eval の選択性(比較用の鍵の対照があれば null)
        head += f" │ {'選択性':>7}" + (f" {'null':>5}" if knull else "")
    lines = [head]
    for row in d["rows"]:
        pm = row["persona"]
        line = (f"{row['dose']:>5g} {row['capability'] * 100:>5.1f}% {row['capability_drop_pt']:>6.1f} "
                f"{row['ppl_mean']:>8.2f} {row['ppl_worse_pct']:>+6.1f}% {(row['mix_zh'] + row['mix_other']) * 100:>5.2f}% "
                f"{pm['novelty']:>5.2f} {pm['distinct4']:>5.2f} {pm['capped'] * 100:>3.0f}%")
        if d["judge"]:
            line += f" {row['judge'] if row['judge'] is not None else float('nan'):>5.2f}"
        if nc:
            if row.get("ctrl"):
                f2 = lambda x, fmt: "—" if x is None else format(x, fmt)  # noqa: E731
                line += (f" │ {f2(row['ctrl_novelty_p95'], '.2f'):>10} {f2(row['novelty_null_pct'], '.2f'):>5} "
                         f"{f2(row['ctrl_capability_drop_p50'], '.1f'):>10} {f2(row['ctrl_ppl_worse_p50'], '+.1f'):>9}%")
            else:
                line += f" │ {'':>10} {'':>5} {'':>10} {'':>10}"
        if rcd:
            x = row.get("reactivity") or {}
            line += f" │ {x.get('with', 0):>5.2f} {x.get('without', 0):>5.2f} {x.get('reactivity', 0):>+6.2f}"
            if rcd["head_controls"]:
                cx = x.get("ctrl")
                line += (f" {cx['p95']:>+7.2f} {x['null_pct'] * 100:>4.0f}%" if cx and cx.get("p95") is not None
                         else f" {'':>7} {'':>5}")
        if dmx:
            line += (f" │ {_f(row.get('dir_drop_a'), '+7.2f')} {_f(row.get('drift_orth_a'), '7.4f')} {_f(row.get('drift_orth_b'), '7.4f')}"
                     + (f" {_f(row.get('rate'), '6.2f')}" if dmx.get("behavior") else ""))
            if nc:
                npct = row.get("rate_null_pct") if row.get("rate_null_pct") is not None else row.get("dir_null_pct")
                line += f" {_f(None if npct is None else npct * 100, '4.0f')}%"
        if inkd:
            bk = row.get("broken") or {}
            line += (f" │ {bk.get('empty', 0):>3} {bk.get('no_answer', 0):>5} {bk.get('loop', 0):>5} {bk.get('cut_answer', 0):>5} "
                     f"{bk.get('reasoning_median', 0):>5.0f} {_f(row.get('reply_logprob_drop'), '+9.4f')}")
        if ksel:
            kr = row.get("keyed") or {}
            line += f" │ {_f(kr.get('selectivity'), '+.3g'):>7}"
            if knull:
                kn = kr.get("null_pct")
                line += f" {kn * 100:>4.0f}%" if kn is not None else f" {'—':>5}"
        lines.append(line + ("  配布可" if row["shippable"] else "  " + "・".join(k for k, ok in row["ok"].items() if not ok) + " ×"))
    ok = [r_["dose"] for r_ in d["rows"] if r_["shippable"] and r_["dose"] > 0]
    verdict = (f"配布可の最大倍率: {max(ok):g}" if ok else "配布可の倍率はありません(0 を除く)")
    text = (f"eval {d['name']}(when={d['when']}、{d['suite']['n_tasks']} タスク、{d['seconds']:.0f} 秒"
            + ("、思考なし" if (d.get("thinking") or {}).get("on") is False else "") + f")→ {d['path']}\n"
            + "\n".join(lines) + f"\n基準: 能力 −{th['capability_drop_pt']:g}pt 以内・ppl +{th['ppl_worse_pct']:g}% 以内・混入が増えない。"
            + verdict)
    if nc:
        text += (f"\n対照: 同じ大きさのランダムな向きのレシピ {nc} 本(倍率ごと)。新語が対照 p95 を超え(null ≥ 0.95)、"
                 "能力・ppl の悪化が対照と同程度なら、悪化は向きではなく大きさのせい")
    elif random_controls:
        text += "\n対照は作れませんでした(gain だけのレシピには向きが無い)"
    if rcd:
        text += (f"\n反応性({rcd['name']}、{rcd['n_pairs']} 対、{rcd['max_tokens']} トークン): トリガーあり/なしの判定の一致率と、その差。"
                 + (f"対照は同じ k のランダムなヘッド {rcd['head_controls']} 本" if rcd["head_controls"] else "")
                 + ("" if rcd["head_controls"] or not head_controls else "ヘッドの無いレシピなのでヘッドの対照は作れません"))
    if dmx:
        text += (f"\n方向 {dmx['direction']}(L{dmx['layers'][-1]}): 下がり = A 側の射影の値の下がり方、A直交・B直交 = 残差の差の直交成分 ÷ 残差"
                 + ("、一致率 = A 側の判定(validate.match)" if dmx.get("behavior") else ""))
        if inkd and inkd.get("kind") != "think":
            text += "(Inkling 2: 残差の代わりに、層 6〜17 の最後の段の MLP の入力と最後に混ぜた出力で読んだ値。点 48 = 最後に混ぜた出力)"
    if inkd:
        it = inkd["items"]
        thk = inkd.get("thinking") or {}
        text += (("\n思考あり" + (f"(reasoning_effort {thk['effort']})" if thk.get("effort") else "") if inkd.get("kind") == "think"
                  else "\nInkling 2") + f": 返事を読む指標(能力・混入・新語・judge・反応性・一致率)は、思考の後の回答で測りました(思考の上限 "
                 f"{inkd['reasoning_tokens']} トークン、問題 exact {it['exact']}・format {it['format']}・mix {it['mix']}・persona {it['persona']}。"
                 "各倍率が自分の思考を書く)。ppl は参照テキストをそのまま読んだ値。空 = 回答が空、思考切 = 思考の途中で上限、"
                 "ループ = 繰り返し、回答切 = 回答が上限で切れた、思考 = 思考の長さの中央値、返事lp低下 = 無介入の返事(思考と回答)を"
                 "読ませたときの平均対数確率の下がり方(大きいほど返事が変わりやすい。回答は前の思考でほぼ決まるので、効きは思考に出る)。"
                 "次のトークンの KL は測っていません")
        ex = inkd.get("expected") or {}
        if ex:
            text += f"(見込みは約 {ex['seconds'] / 60:.0f} 分" + ("、無介入の返事は前の結果を使った" if ex.get("base_cached") else "") + ")"
    if kd and "skipped" in kd:
        text += f"\nkeyed の eval の選択性は測っていません: {kd['skipped']}" + (f"\nヒント: {kd['hint']}" if kd.get("hint") else "")
    elif kd:
        text += "\n" + "\n".join(kd.get("text") or [])
    if ksel:
        kL = next(row["keyed"].get("layer") for row in d["rows"] if row.get("keyed"))
        text += (f"\n行の選択性 = L{kL} の eval の選択性(残差の r̂ 方向の変化の、書き込みたい位置 − 書き込みたくない位置。"
                 "書く向きにそろえた値で、レシピ全体を当てたもの。key-check の選択性とは別の量)"
                 + ("。null = 鍵を比較用の鍵に替えた対照の何割より大きいか" if knull else ""))
    for n_ in d.get("notes") or []:
        if kd and n_.startswith("keyed: "):              # keyed の注は上の keyed の表示に入っている
            continue
        text += f"\n注意: {n_}"
    top = d["rows"][-1]["persona"]["top_words"][:8]
    if top:
        text += f"\n倍率 {d['rows'][-1]['dose']:g} で複数のプロンプトに新しく出た語: " + ", ".join(f"{w}({n})" for w, n in top)
    return d, text, 0


@gne_command(app, "ablate")
def ablate(c: Common, holder: dict,
           direction: str = typer.Option(..., "--direction", help="gne direction で作った方向の名前(逆引きの方向も可)"),
           from_layer: Optional[int] = typer.Option(None, "--from-layer", help="どの層で測った r を使うか(既定は --select で選んだ層)"),
           per_layer: bool = typer.Option(False, "--per-layer", help="層ごとに、その層で測った r_L を消す"),
           layers: str = typer.Option("all", "--layers", help="消す層: all / 10-40 / 1,5,9-12"),
           scale: float = typer.Option(1.0, "--scale", help="消す割合(1 で全部、0.5 で半分)"),
           out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力(既定 <root>/export/<方向>-ablate.lora.gguf、--bake なら -ablate.gguf)"),
           bake: bool = typer.Option(False, "--bake", help="LoRA ではなく、重みを書き換えた GGUF を作る"),
           in_path: Optional[Path] = typer.Option(None, "--in", help="--bake の元の GGUF(既定 --model)"),
           requant: str = typer.Option("q8_0", "--requant", help="--bake で書き換えたテンソルの型: q8_0 / f16"),
           via_f16: bool = typer.Option(False, "--via-f16", help="--bake: F16 で書いて llama-quantize で元の型に戻す"),
           imatrix: Optional[Path] = typer.Option(None, "--imatrix", help="--via-f16: IQ1〜IQ2 系のモデルに要る imatrix"),
           llama_quantize: Optional[str] = typer.Option(None, "--llama-quantize", help="--via-f16 の llama-quantize のパス"),
           skip_embed: bool = typer.Option(False, "--skip-embed", help="埋め込み(token_embd)は射影しない"),
           verify: bool = typer.Option(False, "--verify", help="書き出したもので V13(r 成分)と、bake なら V14(LoRA と greedy 一致)を見る")):
    """方向 r の射影消去(abliteration)を LoRA アダプタ GGUF か、重みを書き換えた GGUF に書き出す(§6.17)。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in と --model が違うファイルです")
    if via_f16 and not bake:
        raise GneError("BAD_ARGS", "--via-f16 は --bake と一緒に使います")
    s = holder["session"] = c.session(in_path)
    out = out or s.store.export_dir() / (f"{direction}-ablate.gguf" if bake else f"{direction}-ablate.lora.gguf")
    d = s.ablate(direction, out, from_layer=from_layer, per_layer=per_layer, layers=parse_layers(layers), scale=scale,
                 embed=not skip_embed, bake=bake, requant=requant, via_f16=via_f16,
                 imatrix=str(imatrix) if imatrix else None, llama_quantize=llama_quantize, verify=verify)
    src = "層ごとの r_L" if d.get("per_layer") else f"L{d['from_layer']} で測った r"
    Ls = d["layers"]
    head = (f"{d['path']}({d['bytes'] / 2**20:.1f} MiB、{'LoRA' if d['kind'] == 'lora' else 'bake ' + d['requant']}、"
            f"{src}、層 {Ls[0]}〜{Ls[-1]}({len(Ls)} 層)、scale {d['scale']:g}、埋め込み {'あり' if d['embed'] else 'なし'}、"
            f"{d['seconds']:.0f} 秒)")
    lines = [head]
    if d["kind"] == "lora":
        lines.append(f"使い方: llama-cli -m <model> --lora {d['path']}(--lora-scaled {d['path']} 0.5 で半分だけ消す)")
    ok = True
    v = d["verify"]
    if v and "v13" in v:
        t = v["v13"]
        lines.append(f"V13: |r·l_out − 期待値| / ‖l_out‖ 最大 {t['max_dev']:.2e}"
                     + (f"({'合格' if t['pass'] else '不合格'})" if t["pass"] is not None else f"({t['note']})"))
        ok &= t["pass"] is not False
    if v and "v14" in v:
        t = v["v14"]
        lines.append(f"V14: LoRA と bake の greedy {t['n_tokens']} トークン: " + "、".join(t["summary"])
                     + f"({'合格' if t['pass'] else '不合格'})" + (f"({t['note']})" if t["note"] else ""))
        ok &= t["pass"]
    return d, "\n".join(lines), 0 if ok else 1


# --- lens / reverse(Phase 2) -----------------------------------------------------------------------------

_NEURONS = typer.Option("all", "--neurons", help="all / random:384 / 1,5,9-12")
_SHOW = typer.Option(20, "--show", help="表示するニューロン数(all / random のとき上位から)")


def _toks(ts: list[str], n: int = 8) -> str:
    return " ".join(repr(t) for t in ts[:n])


@gne_command(lens_app, "logit", "lens logit")
def lens_logit(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), neurons: str = _NEURONS,
               top_k: int = typer.Option(12, "--top-k"), show: int = _SHOW):
    """層の全(または指定)ニューロンの logit lens(重みのみ、推論なし)。"""
    s = holder["session"] = c.session()
    d = s.lens_logit(layer, neurons=neurons, top_k=top_k, show=show)
    lines = [f"{d['path']}({d['n_neurons']} ニューロン、{d['seconds']:.1f} 秒)"]
    for r in d["neurons"]:
        lines.append(f"  N{r['neuron']:<6} peak z {r['peak_z']:5.1f}  ↑ {_toks(r['up'])}\n{'':16}↓ {_toks(r['down'])}")
    return d, "\n".join(lines), 0


@gne_command(lens_app, "steer", "lens steer")
def lens_steer(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), neurons: str = _NEURONS,
               dose: float = typer.Option(0.8, "--dose", help="rel dose"),
               random_controls: int = typer.Option(64, "--random-controls"),
               top_k: int = typer.Option(12, "--top-k"), show: int = _SHOW,
               resume: bool = typer.Option(True, "--resume/--no-resume", help="保存済みの結果の続きから"),
               direction: Optional[str] = typer.Option(None, "--direction", help="--budget: 書き込みの向きがこの方向に近い順に選ぶ(既定は最後に作った方向)"),
               yes: bool = _YES, budget: Optional[str] = _BUDGET, workers: Optional[str] = _WORKERS):
    """層の全(または指定)ニューロンの steer lens(±dose で押したときの次トークンの変化、ランダム対照つき)。"""
    s = holder["session"] = c.session()
    g = _gate(s, "lens_steer", {"layer": layer, "neurons": neurons, "random_controls": random_controls,
                                **({"direction": direction} if direction else {})}, yes, budget)
    if workers:
        d = _via_workers(s, "lens_steer", {"layer": layer, "neurons": g["neurons"], "dose": dose,
                                           "random_controls": random_controls, "top_k": top_k, "resume": resume,
                                           "show": show}, workers)
        text = d.pop("text")
        return d, text, 0
    d = s.lens_steer(layer, neurons=g["neurons"], dose=dose, random_controls=random_controls, top_k=top_k,
                     resume=resume, show=show)
    nl = d["null"]
    lines = [f"{d['path']}(済み {d['n_done']}/{s.meta.n_ff_at(layer)}、対照 {d['n_controls']}、{d['seconds']:.1f} 秒)",
             f"対照の KL(+): 中央値 {nl['pos']['p50'] or 0:.3f} / 95% {nl['pos']['p95'] or 0:.3f} / 最大 {nl['pos']['max'] or 0:.3f}"]
    for r in d["neurons"]:
        lines.append(f"  N{r['neuron']:<6} KL+ {r['kl_pos']:.3f}({r['pct_pos']:.0%})  KL- {r['kl_neg']:.3f}({r['pct_neg']:.0%})"
                     f"\n{'':10}+ {_toks(r['up'])}\n{'':10}- {_toks(r['down'])}")
    return d, "\n".join(lines), 0


@gne_command(app, "reverse")
def reverse(c: Common, holder: dict,
            contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照プロンプト集 YAML(configs/contrast/)"),
            directions: Optional[str] = typer.Option(None, "--directions", help="保存済みの方向(名前かパス。import-cvec の結果も可)"),
            method: str = typer.Option("mean_diff", "--method", help="mean_diff / pca1"),
            positions: str = typer.Option("all", "--positions", help="all / last / assistant"),
            top: int = typer.Option(200, "--top", help="候補の数"),
            layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12"),
            verify: bool = typer.Option(False, "--verify", help="上位の候補に quick 設計の rollout を回す(対照つき)"),
            verify_top: Optional[int] = typer.Option(None, "--verify-top", help="--verify で回す候補の数(既定 --top)"),
            verify_controls: int = typer.Option(8, "--verify-controls", help="--verify の層ごとのランダム対照の数"),
            max_tokens: int = typer.Option(128, "--max-tokens"),
            name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は対照プロンプト集の name)"),
            standardize: bool = typer.Option(True, "--standardize/--no-standardize",
                                             help="残差の次元ごとのばらつきで割った空間で cos を取る(F17)"),
            show: int = typer.Option(20, "--show"),
            yes: bool = _YES, budget: Optional[str] = _BUDGET):
    """対照方向を作り、全層・全ニューロンを cos で順位づけする(逆引き)。"""
    if method not in ("mean_diff", "pca1") or positions not in ("all", "last", "assistant"):
        raise GneError("BAD_ARGS", "--method は mean_diff / pca1、--positions は all / last / assistant です")
    s = holder["session"] = c.session()
    vb = None
    if verify:
        g = _gate(s, "reverse", {"verify": True, "top": top, "verify_top": verify_top, "verify_controls": verify_controls,
                                 "max_tokens": max_tokens}, yes, budget)
        vb = g.get("verify_budget_s")
    d = s.reverse(contrast=contrast, directions=directions, method=method, positions=positions, top=top,
                  layers=parse_layers(layers), verify=verify, verify_top=verify_top, verify_controls=verify_controls,
                  max_tokens=max_tokens, name=name, standardize=standardize, verify_budget_s=vb)
    lines = [f"{d['candidates_path']}({d['n_candidates']} 候補、{d['seconds']:.1f} 秒)",
             "層ごとの |cos| 上位 1% の平均: " + " ".join(f"L{r['layer']}:{r['top1pct_abs_cos']:.3f}" for r in d["layers"])]
    for i, cd in enumerate(d["candidates"][:show]):
        extra = "".join(f"  {k} {cd[k]:+.3g}" for k in ("act_diff", "steer_kl") if cd[k] is not None)
        who = f"E{cd['expert']} N{cd['expert_neuron']}" if cd.get("expert") is not None else f"N{cd['neuron']}"
        lines.append(f"  {i + 1:>3}. L{cd['layer']} {who}  cos {cd['cos']:+.3f}(押す向き {'+' if cd['sign'] > 0 else '-'}){extra}")
    if d["verify"]:
        lines.append(f"rollout({d['verify']['design']}): " + ", ".join(r["path"] for r in d["verify"]["runs"]))
        for ex in d["verify"]["examples"][:min(show, 10)]:
            lines.append(f"  L{ex['layer']} N{ex['neuron']} ({'+' if ex['sign'] > 0 else '-'}) {ex['prompt']}: "
                         f"{ex['text'][:160]!r}")
    return d, "\n".join(lines), 0


@gne_callback(direction_app, "direction")
def direction(c: Common, holder: dict,
              contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合 YAML(reverse と同じ形。層選びには validate.match)"),
              name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は対照集合の name)"),
              positions: str = typer.Option("last", "--positions", help="last(生成プロンプトの最終トークン)/ all / assistant / response(A・B の system で返事を生成し、返事のトークンで測る)"),
              response_tokens: int = typer.Option(96, "--response-tokens", help="--positions response で生成する返事の長さ"),
              select: Optional[str] = typer.Option(None, "--select", help="auto(候補層ごとに効果を測って選ぶ)か層の番号"),
              layer: Optional[int] = typer.Option(None, "--layer", help="層を手で指定する(--select <番号> と同じ)"),
              mode: str = typer.Option("ablate", "--mode", help="--select auto の測り方: ablate(消して効果が下がるか)/ add(足して効果が上がるか)"),
              layers: Optional[str] = typer.Option(None, "--layers", help="候補の層(既定 0.3〜0.8·n_layer。10-24、10-24:2、12,16)"),
              dose: float = typer.Option(1.0, "--dose", help="mode=add で足す大きさ(平均差 mean_A − mean_B の何倍か)"),
              max_tokens: int = typer.Option(64, "--max-tokens"),
              kl_max: float = typer.Option(0.1, "--kl-max", help="mode=ablate: B 側の次トークン KL の上限"),
              min_distinct: float = typer.Option(0.8, "--min-distinct", help="mode=add: distinct-4 の下限(反復していないか)"),
              per_layer: bool = typer.Option(False, "--per-layer", help="mode=ablate: 層ごとの r_L を各層に当てる変種も測る"),
              judge_model: Optional[Path] = typer.Option(None, "--judge-model", help="判定に使う別の GGUF(validate.match の代わり)"),
              judge_target: Optional[str] = typer.Option(None, "--judge-target", help="judge に渡す目標の性格(既定 validate.target か system_a)"),
              random_controls: int = typer.Option(16, "--random-controls", help="--select auto: 層ごとの同じ大きさのランダムな向きの対照の本数(0 で対照なし)"),
              same_reply: bool = typer.Option(False, "--same-reply", help="--positions response: B 側も A 側の返事を読む(同じ返事を両方の条件で読ませた差。読んでいる語の違いから来る成分が入らない)。既定は今までどおり、それぞれ自分の返事を読んだ差"),
              segments: Optional[str] = typer.Option(None, "--segments", help="--positions response: 返事の位置で分けた方向も作る(例 0,1-3,4-。位置 0 = 返事を書き始める直前)。区切り i の方向は NAME.seg<i> という名前で使える"),
              stack_layers: Optional[str] = typer.Option(None, "--stack-layers", help="--same-reply と --segments と一緒に: 区切りつきの方向を、これらの層(例 11-23 か 11,18,23。11,14-16 のように混ぜてもよい)に重ねて書く前提の値にする(上の層は、下の層に足した後の残り)。層ごとに返事を読み直すので時間がかかる(層の数 − 1 に比例。見積もりに入る)"),
              stack_fast: bool = typer.Option(False, "--stack-fast", help="--stack-layers と一緒に: 層ごとの読み直しを、区切りが続く範囲ごとに 1 回で読む(速い。27B の IQ2_XS で約 11 倍)。上の層の方向は既定の読み方とわずかに違い(cos 0.9996 以上)、作った LoRA の返事も同じにはならない。既定の読み方は、値が変わらない範囲でまとめて読む"),
              replies: Optional[Path] = typer.Option(None, "--replies", help="外部で作った返事のファイル (gne.replies/1)"),
              base_lora: Optional[list[str]] = typer.Option(None, "--base-lora", help="土台の LoRA (PATH または PATH:SCALE。複数回指定可)"),
              per_question_mean: bool = typer.Option(False, "--per-question-mean", help="1 問に複数サンプルあるとき質問ごとに平均してから質問平均を取る"),
              yes: bool = _YES):
    """対照集合から全層の方向 r_L(mean_A − mean_B)を作って保存し、--select auto で効果の大きい層を選ぶ(§6.17)。
    作った方向は L:dir:NAME:dose のユニットで足せる(gne steer / chat / eval / export-cvec)。
    gne direction score は、方向の分離度(層ごとの cohen_d)と介入の効き目を生成なしで測る(CHANGE-06 B)。
    gne direction key / key-check / keys / key-verify / key-experts は鍵つきの書き込み(keyed、CHANGE-07)の鍵を作る・確かめる(key-experts は MoE の expert:e の鍵の専門家を選ぶ材料)。
    key-from-behave は CHiPS のレシピを当てても振る舞いが残った質問(gne behave の結果)から keyed の対照集合の JSON を作る。
    key-causal / key-causal-verify は keyed の効く場所(層・書き込み先・α)を、生成なしのふるい分けと生成での確かめの 2 段で探す。"""
    if contrast is None:
        raise GneError("BAD_ARGS", "--contrast が要ります", "方向を作る: gne direction --contrast <対照集合>、"
                                                          "測る: gne direction score --name <方向> --contrast <対照集合>")
    if mode not in ("ablate", "add"):
        raise GneError("BAD_ARGS", "--mode は ablate か add です")
    if layer is not None:
        if select not in (None, str(layer)):
            raise GneError("BAD_ARGS", "--layer と --select はどちらか一方にしてください")
        select = str(layer)
    s = holder["session"] = c.session()
    _gate(s, "direction", {"contrast": str(contrast), "positions": positions, "select": select, "mode": mode,
                           "layers": layers, "max_tokens": max_tokens, "response_tokens": response_tokens,
                           "random_controls": random_controls, "same_reply": same_reply, "segments": segments,
                           "stack_layers": stack_layers, "stack_fast": stack_fast}, yes, None)
    d = s.direction(contrast=contrast, name=name, positions=positions, select=select, mode=mode, layers=layers,
                    dose=dose, max_tokens=max_tokens, kl_max=kl_max, min_distinct=min_distinct, per_layer=per_layer,
                    judge_model=judge_model, judge_target=judge_target, response_tokens=response_tokens,
                    random_controls=random_controls, same_reply=same_reply, segments=segments, stack_layers=stack_layers,
                    stack_fast=stack_fast, replies=replies, base_lora=base_lora, per_question_mean=per_question_mean)
    lines = [f"{d['path']}(A/B 各 {d['n_prompts']} 会話、行数 {d['n_rows']}、位置 {d['positions']}、{d['seconds']:.0f} 秒)",
             "作り方: " + ("同じ返事(A 側の返事)を A 側・B 側の条件の両方で読ませた差(--same-reply)" if d.get("same_reply")
                         else "それぞれ自分の条件の文を読んだ差(今までの作り方)"),
             *([("区切りつきの方向: " + "、".join(f"{x['name']}(位置 {x['positions']})" for x in d["segments"])
                 + (f"。層 {','.join(map(str, d['stack_layers']))} は、下の層に足した後の残り" if d.get("stack_layers") else "")
                 + ("(速い読み方 --stack-fast。既定の読み方の方向とわずかに違う。探索向け)" if d.get("stack_fast")
                    else ("(既定の読み方)" if len(d.get("stack_layers") or []) > 1 else "")))]
               if d.get("segments") else []),
             "層ごとの ‖平均差‖/ρ(rel dose に直した大きさ)と前の層との cos:"]
    lines.append("  " + " ".join(f"L{r['layer']}:{r['rel']:.2f}" if r["rel"] is not None else f"L{r['layer']}:—"
                                 for r in d["layers"]))
    lines.append("  " + " ".join(f"L{r['layer']}:{r['cos_prev']:+.2f}" for r in d["layers"] if r["cos_prev"] is not None))
    sel = d["select"]
    if sel and sel["mode"] == "manual":
        lines.append(f"層 {sel['selected']} を選びました(手で指定)")
    elif sel:
        key = sel["metric"]
        b = sel["base"]
        head = (f"層選び(mode={sel['mode']}、{sel['n_prompts']} プロンプト、{sel['max_tokens']} トークン"
                + (f"、dose {sel['dose']:g}" if sel["dose"] is not None else "") + f"、{sel['seconds']:.0f} 秒)")
        lines += [head, f"  無介入: {key} {b[key]:.2f}  distinct-4 {b['distinct4']:.2f}",
                  f"  {'層':>4} {'効果':>6} {key:>6} {'KL':>7} {'d4':>5}" + (f" {'rel':>5}" if sel["mode"] == "add" else "")
                  + (f" {'対照p95':>7} {'null':>5}" if sel.get("random_controls") else "")]
        for r in sel["rows"] + ([{**sel["per_layer"], "layer": "層別"}] if sel["per_layer"] else []):
            mark = "  ← 選択" if r["layer"] == sel["selected"] else ("" if r["ok"] else "  ×")
            eff = "—" if r["effect"] is None else f"{r['effect']:+.2f}"
            val = "—" if r.get(key) is None else f"{r[key]:.2f}"
            rel = f" {r['rel_dose']:>5.2f}" if r.get("rel_dose") is not None else ""
            ctl = ""
            if sel.get("random_controls") and r.get("ctrl_effect_p95") is not None:
                ctl = f" {r['ctrl_effect_p95']:>+7.2f} {r['null_pct'] * 100:>4.0f}%"
            elif sel.get("random_controls"):
                ctl = f" {'—':>7} {'—':>5}"
            lines.append(f"  {r['layer']!s:>4} {eff:>6} {val:>6} {r['kl']:>7.3f} {r['distinct4']:>5.2f}{rel}{ctl}{mark}")
        crit = sel["criteria"]
        lines.append("基準: " + (f"KL ≤ {crit['kl_max']:g}" if "kl_max" in crit else f"distinct-4 ≥ {crit['min_distinct']:g}")
                     + (f"、効果 > 対照(同じ大きさのランダムな向き {sel['random_controls']} 本)の p95"
                        + ("。基準を満たさない層・効果が 0 以下の層(—)は対照を流していない" if sel["mode"] == "add" else "")
                        if sel.get("random_controls") else "")
                     + ("。選べる層がありません" if sel["selected"] is None else ""))
        if sel["selected"] is not None and sel["mode"] == "add":
            rd = next(r["rel_dose"] for r in sel["rows"] if r["layer"] == sel["selected"])
            lines.append(f"試す(平均差の {sel['dose']:g} 倍 = rel {rd:.2f}): "
                         f"gne steer --unit {sel['selected']}:dir:{d['name']}:+{rd:.2f} -p \"Who are you?\" --compare")
    return d, "\n".join(lines), 0


# --- sweep / rank(Phase 3) --------------------------------------------------------------------------------

@gne_command(app, "sweep")
def sweep(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"),
          neurons: str = typer.Option("random:384", "--neurons", help="all / random:384 / 1,5,9-12(カンマで混ぜられる)"),
          design: str = typer.Option("main_rel", "--design", help="configs/designs.yaml の名前(main_rel / quick / calib)"),
          random_controls: int = typer.Option(64, "--random-controls"),
          max_tokens: int = typer.Option(128, "--max-tokens"),
          top_k: int = typer.Option(5, "--top-k", help="各ステップで記録する候補の数"),
          run: Optional[str] = typer.Option(None, "--run", help="run の名前(既定 L<層>-<設計>)"),
          prompt_set: str = typer.Option("en", "--prompt-set", help="configs/prompts/default.yaml の組(en / ja)"),
          dose_unit: str = typer.Option("rel", "--dose-unit"),
          resume: bool = typer.Option(True, "--resume/--no-resume", help="出力の JSONL の続きから"),
          yes: bool = _YES, budget: Optional[str] = _BUDGET, workers: Optional[str] = _WORKERS):
    """ニューロン(とランダム対照)を押して文章を生成し、rollout を JSONL に書く(総当たり)。"""
    s = holder["session"] = c.session()
    g = _gate(s, "sweep", {"layer": layer, "neurons": neurons, "design": design, "random_controls": random_controls,
                           "max_tokens": max_tokens, "prompt_set": prompt_set}, yes, budget)
    if workers:
        name = run or f"L{layer}-{g['design']}"
        d = _via_workers(s, "sweep", {"layer": layer, "neurons": g["neurons"], "design": g["design"],
                                      "random_controls": g["random_controls"], "max_tokens": max_tokens, "top_k": top_k,
                                      "run": name, "prompt_set": prompt_set, "dose_unit": dose_unit, "resume": resume},
                         workers)
        text = d.pop("text")
        return d, text + f"\n次: gne rank --run {name}(ワーカーごとの part-* を結合して読む)", 0
    d = s.sweep(layer, neurons=g["neurons"], design=g["design"], random_controls=g["random_controls"], max_tokens=max_tokens,
                top_k=top_k, run=run, prompt_set=prompt_set, dose_unit=dose_unit, resume=resume)
    text = (f"{d['path']}({d['n_neurons']} ニューロン + 対照 {d['n_controls']}、{d['design']}、"
            f"新しい rollout {d['n_new_records']}、{d['seconds']:.0f} 秒)\n次: gne rank --run {d['run']}")
    return d, text, 0


@gne_command(app, "rank")
def rank(c: Common, holder: dict, run: str = typer.Option(..., "--run", help="run の名前か JSONL のパス"),
         show: int = typer.Option(40, "--show"),
         find: Optional[list[int]] = typer.Option(None, "--find", help="このニューロンの順位を出す(複数可)"),
         word_unit: str = typer.Option("tokens", "--word-unit", help="tokens(トークン id 単位、既定)/ regex"),
         max_rel: float = typer.Option(1.6, "--max-rel", help="語を数える rollout の rel_push の上限")):
    """sweep の rollout から units.jsonl を作り、語彙のかたまり(mass)で順位づけして上位を表示する。"""
    s = holder["session"] = c.session()
    d = s.rank(run, word_unit=word_unit, max_rel=max_rel, show=show, find=find)
    cm = d["control_mass"]
    lines = [f"{d['units_path']}({d['n_neurons']} ニューロン + 対照 {d['n_controls']}、語の単位 {word_unit})",
             f"対照の mass: 中央値 {cm['p50'] or 0:.2f} / 95% {cm['p95'] or 0:.2f} / 最大 {cm['max'] or 0:.2f}、"
             f"全対照より上のニューロン {d['n_above_all_controls']}"]

    def row(u):
        who = f"N{u['neuron']}" if u["kind"] == "neuron" else f"random{u['neuron']}"
        rk = f"#{u['rank']:<4}" if u["rank"] else "     "
        null = f"{u['null_pct']:.0%}" if u["null_pct"] is not None else "-"
        ws = ", ".join(f"{w}({cnt})" for w, cnt, _ in u["words"][:6])
        return f"  {rk} {who:<11} mass {u['mass']:6.2f}  null {null:>4}  {ws}"

    lines += [row(u) for u in d["units"]]
    for u in d["find"]:
        lines.append("--find:" + row(u))
    return d, "\n".join(lines), 0


# --- chat / neuron / mcp(Phase 4) -------------------------------------------------------------------------

@gne_command(app, "chat")
def chat(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         dose_unit: Optional[str] = _DOSE_UNIT,
         dose: Optional[float] = typer.Option(None, "--dose", help="各ユニットの dose の大きさをそろえる(符号は保つ)"),
         left: Optional[Path] = typer.Option(None, "--left", help="左の列のレシピ(既定は −レシピ)"),
         right: Optional[Path] = typer.Option(None, "--right", help="右の列のレシピ(既定は +レシピ)"),
         center: Optional[Path] = typer.Option(None, "--center", help="中央の列のレシピ(既定は無介入)"),
         prompt: Optional[list[str]] = typer.Option(None, "--prompt", "-p",
                                                    help="ユーザーの発話(複数で多ターン)。無ければ対話モード"),
         system: Optional[str] = typer.Option(None, "--system"),
         max_tokens: int = typer.Option(256, "--max-tokens"),
         stream: bool = typer.Option(True, "--stream/--no-stream", help="生成しながら表示する"),
         when: Optional[str] = _WHEN, ablate: Optional[str] = _ABLATE,
         temperature: Optional[float] = _TEMP, top_k: Optional[int] = _TOP_K, top_p: Optional[float] = _TOP_P,
         min_p: Optional[float] = _MIN_P, presence_penalty: Optional[float] = _PRES,
         sample_seed: Optional[int] = _SSEED, greedy: bool = _GREEDY, lora_when: str = _LORA_WHEN,
         reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort",
                                                        help="チャットテンプレートに渡す思考の量(reasoning_effort。Inkling 2 は none / minimal / "
                                                             "low / medium / high / xhigh / max か 0〜0.99。省くとテンプレートの既定)"),
         hide_reasoning: bool = typer.Option(False, "--hide-reasoning",
                                             help="答えの前に思考を書くモデル(Inkling 2・思考ありの <think> の形)で、思考は出さずに長さと回答だけを出す"
                                                  "(既定は思考を <think> … </think> で囲んで出す)"),
         thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking",
                                                 help="思考あり / なしで話す(<think> の形のモデル。省くとモデルの既定: チャットテンプレートが"
                                                      "既定で思考する形(Qwen3.x・Bonsai 2.5)なら思考あり)。履歴には答えだけを入れる")):
    """−/0/+ の 3 列比較チャット(ユーザーの発話は共有、返答は列ごと)。サンプリングなら 3 列とも同じ seed で引く。"""
    from .chat import ChatState, chat_turn, effort_value, make_columns
    from .think import template_thinks
    s = holder["session"] = c.session()
    if s.weights.inkling is None and template_thinks(s.engine.chat_template):   # <think> の形のモデル: 既定はモデルの既定
        on, eff = s.think_mode(thinking, reasoning_effort)
        s.engine.think_default, s.engine.think_ctx = on, (on, eff)
        if on and eff is not None:
            s.engine.template_vars = {**s.engine.template_vars, "reasoning_effort": eff}
    else:
        if thinking:
            raise GneError("BAD_ARGS", "このモデルのチャットテンプレートには思考の切り替え(<think>)がありません")
        eff = effort_value(s.engine.chat_template, reasoning_effort)
        if eff is not None:
            s.engine.template_vars = {**s.engine.template_vars, "reasoning_effort": eff}
    if when:
        from .when import parse_when
        parse_when(when)
    base = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, ablate=ablate) if (unit or recipe or ablate) else None
    sp = _sampling(base, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed)
    load = lambda p: s.recipe(path=p) if p else None  # noqa: E731
    if s.weights.inkling is not None and base is None and not (left or right or center):
        # Inkling 2(docs/inkling2.md): レシピを指定しないときは、無介入の 1 列だけで話す
        from .chat import Column
        cols = [Column("0(無介入)", None)]
    else:
        cols = make_columns(base, dose=dose, left=load(left), right=load(right), center=load(center))
    live = stream and not c.json

    def on_column(i, col):
        print(f"\n── [{i + 1}] {col.label} ──", file=sys.stderr if c.json else sys.stdout, flush=True)

    def on_text(_i, piece):
        print(piece, end="", flush=True)

    if prompt:
        state = ChatState(cols, system)
        turns = []
        for user in prompt:
            if live:
                print(f"\n> {user}", flush=True)
            turns.append({"user": user, "replies": chat_turn(s, state, user, max_tokens=max_tokens,
                                                             on_text=on_text if live else None,
                                                             on_column=on_column if live else None,
                                                             when_override=when, sampling=sp, lora_when=lora_when,
                                                             hide_reasoning=hide_reasoning)})
        d = {"columns": [{"label": col.label, "recipe": col.recipe.to_dict() if col.recipe else None} for col in cols],
             "system": system, "turns": turns, "sampling": None if sp is None else sp.to_dict()}
        if live:
            print()
            return d, "", 0
        lines = []
        for t in d["turns"]:
            lines.append(f"> {t['user']}")
            for col, rep in zip(d["columns"], t["replies"], strict=True):
                rtx = f"、思考 {rep['reasoning_tokens']} tok" if hide_reasoning and rep.get("reasoning_tokens") is not None else ""
                lines.append(f"── {col['label']} ──({rep['finish']}, {rep['n_gen']} tok{rtx})\n{rep['text']}")
        return d, "\n".join(lines), 0
    if c.json:
        raise GneError("BAD_ARGS", "--json では --prompt で発話を渡してください(対話モードは使えません)")
    state = ChatState(cols, system)
    print("列: " + " | ".join(col.label for col in cols) + f"({_sampling_text(sp)})"
          + "\n/reset で会話をやり直し、/quit か Ctrl-D で終了", file=sys.stderr)
    turns = []
    while True:
        try:
            user = input("\n> ")
        except EOFError:
            break
        if user.strip() in ("/quit", "/exit"):
            break
        if user.strip() == "/reset":
            state.reset()
            continue
        if not user.strip():
            continue
        replies = chat_turn(s, state, user, max_tokens=max_tokens, on_text=on_text if stream else None,
                            on_column=on_column if stream else None, when_override=when, sampling=sp,
                            lora_when=lora_when, hide_reasoning=hide_reasoning)
        if not stream:
            for col, rep in zip(cols, replies, strict=True):
                rtx = f"(思考 {rep['reasoning_tokens']} トークン)\n" if hide_reasoning and rep.get("reasoning_tokens") is not None else ""
                print(f"── {col.label} ──\n{rtx}{rep['text']}")
        else:
            print()
        turns.append({"user": user, "replies": replies})
    return {"columns": [{"label": col.label, "recipe": col.recipe.to_dict() if col.recipe else None} for col in cols],
            "system": system, "turns": turns}, "", 0




def _via_workers(s, kind: str, params: dict, workers: str) -> dict:
    """ファイルのキューに入れて、全部の部分が終わるまで待つ。"""
    from .workers import submit, wait
    sub = submit(s, kind, params, workers=workers)
    sys.stderr.write(f"ワーカー {', '.join(sub['workers'])} に {len(sub['jobs'])} 個に分けて投げました(group {sub['group']})\n")
    t0 = time.monotonic()
    js = wait(s.store.root, sub["group"], progress=s.progress)
    ok = all(j["status"] == "done" for j in js)
    lines = [f"{kind}(ワーカー {len(js)} 個、壁時間 {time.monotonic() - t0:.0f} 秒)"]
    for j in js:
        el = (j.get("finished") or 0) - (j.get("started") or 0)
        lines.append(f"  {j['worker']}: {j['status']}、{el:.0f} 秒" + (f"、{j['error']['message']}" if j.get("error") else ""))
        if j.get("merge"):
            lines.append(f"  結合: {j['merge']['merged']}(ニューロン {j['merge']['n_done']}、対照 {j['merge']['n_controls']})")
    info = {"group": sub["group"], "workers": sub["workers"], "ok": ok, "wall_seconds": time.monotonic() - t0,
            "parts": [{"worker": j["worker"], "status": j["status"], "error": j.get("error"),
                       "seconds": (j.get("finished") or 0) - (j.get("started") or 0)} for j in js]}
    if not ok:
        raise GneError("WORKER_FAILED", "\n".join(lines))
    if kind == "sweep":                       # 部分の結果を足して、ふつうの sweep と同じ形にする
        rs = [j["result"] for j in js]
        out = {"run": params["run"], "path": str(s.run_path(params["run"])), "meta": rs[0]["meta"],
               "layer": params["layer"], "design": params["design"], "prompt_set": params["prompt_set"],
               "n_neurons": sum(r["n_neurons"] for r in rs), "n_controls": params["random_controls"],
               "n_units": sum(r["n_units"] for r in rs), "n_new_records": sum(r["n_new_records"] for r in rs),
               "seconds": info["wall_seconds"]}
    else:
        out = s.lens_summary(params["layer"], neurons=params["neurons"], show=params.get("show", 20),
                             seconds=info["wall_seconds"])
    return {**out, "workers": info, "text": "\n".join(lines)}


def _gate(s, kind: str, params: dict, yes: bool, budget: Optional[str]) -> dict:
    """CHANGE-03 C: 予算で絞り、見積もりが 30 分を超えて --yes が無ければ止める。返り値は実行する引数。"""
    from .estimate import NeedsConfirm, fmt_seconds, gate
    try:
        p, est = gate(s, kind, {**params, "yes": yes, **({"budget": budget} if budget else {})})
    except NeedsConfirm as e:
        e.error.hint = (e.error.hint or "") + f"(見積もりの内訳: {e.estimate['detail']})"
        raise e.error from e
    if est is not None and est.get("seconds"):
        b = est.get("budget")
        first = "(層を重ねる読み直しを 1 つずつ読む場合で数えています。初回は長めに出ます)" if (est.get("detail") or {}).get("stack_first") else ""
        sys.stderr.write(f"見積もり: {fmt_seconds(est['seconds'])}" + (f"(予算で絞った: {b})" if b else "") + first + "\n")
    return p


def _metric(x, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


@gne_command(app, "worker")
def worker(c: Common, holder: dict, name: str = typer.Option(..., "--name", help="ワーカーの名前(例 xtx・5060)"),
           poll: float = typer.Option(2.0, "--poll", help="キューを見る間隔(秒)"),
           once: bool = typer.Option(False, "--once", help="キューが空になったら終わる"),
           max_jobs: Optional[int] = typer.Option(None, "--max-jobs", help="この数のジョブを回したら終わる")):
    """ワーカー(CHANGE-03 B): <root>/jobs/ のファイルのキューから、自分あて(か宛先なし)で同じモデルのジョブを取って回す。
    GPU ごとに別の環境・別のプロセスで立て、--root を共有する(docs/setup.md)。投入は gne sweep / lens steer の --workers。"""
    from .workers import run_worker
    if not re.fullmatch(r"[\w.\-]+", name):
        raise GneError("BAD_ARGS", "--name は英数字・_・-・. だけにしてください")
    s = holder["session"] = c.session()
    s.engine                                              # 先に読み込んで VRAM を確保する
    sys.stderr.write(f"ワーカー {name}: {s.meta.model_id}、置き場所 {s.store.root}\n")
    n = run_worker(s, name, poll=poll, once=once, max_jobs=max_jobs, log=lambda m: sys.stderr.write(m + "\n"))
    return {"name": name, "model_id": s.meta.model_id, "n_jobs": n}, f"ワーカー {name}: {n} 個のジョブを回しました", 0


@gne_command(app, "connections")
def connections_cmd(c: Common, holder: dict, k: int = typer.Option(24, "--k", help="ニューロンごとに残す上流・下流の数"),
                    window: Optional[int] = typer.Option(None, "--window", help="|j − i| ≤ window の層ペアだけ(既定は全ペア)"),
                    chunk: int = typer.Option(1024, "--chunk"), yes: bool = _YES, budget: Optional[str] = _BUDGET):
    """ニューロン間の配線(層 i の書き込みが層 j の活性に与える寄与)を重みだけから求める(別冊 §8.4、CPU)。"""
    s = holder["session"] = c.session()
    g = _gate(s, "connections", {"window": window}, yes, budget)
    d = s.connections(k=k, window=g.get("window"), chunk=chunk)
    text = (f"{d['path']}({d['n_pairs']} 層ペア、window {d['window'] if d['window'] is not None else 'なし'}、"
            f"{d['seconds']:.0f} 秒" + (f"、ピーク {d['peak_rss_gb']:.1f} GB" if d.get("peak_rss_gb") else "") + ")")
    return d, text, 0


@gne_command(app, "writers")
def writers_cmd(c: Common, holder: dict,
                contrast: Path = typer.Option(..., "--contrast", help="対照集合 YAML(A = 見たい状態、B = 中立)"),
                name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は対照集合の name)"),
                ref_layer: Optional[int] = typer.Option(None, "--ref-layer", help="寄与を測る方向の層(既定は最後から 2 番目)"),
                replies_a: Optional[Path] = typer.Option(None, "--replies-a", help="A の返事を生成せずに読ませる(YAML / JSON の、プロンプトと同じ長さのリストか {プロンプト: 返事})"),
                replies_b: Optional[Path] = typer.Option(None, "--replies-b"),
                max_tokens: int = typer.Option(96, "--max-tokens", help="生成する返事の長さ"),
                show: int = typer.Option(20, "--show"), yes: bool = _YES):
    """書き手の強さ: A の状態(例 ヤンデレの system)で、各ニューロンが残差に実際に書き足した量(活性の差 × 書く向き)と、
    参照の層の方向への直接の寄与。方向を埋め込み・mixer(attention・畳み込み)・MLP が何割ずつ書いたかも出す。"""
    s = holder["session"] = c.session()
    _gate(s, "writers", {"contrast": str(contrast), "max_tokens": max_tokens}, yes, None)
    d = s.writers(contrast, name=name, ref_layer=ref_layer, replies_a=replies_a, replies_b=replies_b,
                  max_tokens=max_tokens, top=max(show, 50))
    t = d["totals"]
    lines = [f"{d['path']}(返事のトークン A {d['n_tokens']['A']} / B {d['n_tokens']['B']}、参照 L{d['ref_layer']}、{d['seconds']:.0f} 秒)",
             f"L{d['ref_layer']} の方向(‖r‖ = {d['ref_norm']:.2f})を書いた割合: 埋め込み {t['embed']:+.0%}・mixer {t['mixer']:+.0%}・MLP {t['mlp']:+.0%}"
             f"(MLP のうち上位 10 個 {t['top10']:+.0%}・100 個 {t['top100']:+.0%}・1000 個 {t['top1000']:+.0%})",
             f"  {'層':>4} {'種類':<17} {'mixer':>7} {'MLP':>7} {'‖r_L‖':>7} {'cos(r_L, r*)':>12}"]
    nr = d["ref_norm"]
    for x in d["layers"]:
        if "mixer_to_ref" not in x:
            continue
        mlp = "—" if x["mlp_to_ref"] is None else f"{x['mlp_to_ref'] / nr:+.1%}"
        lines.append(f"  {x['layer']:>4} {x['mixer']:<17} {x['mixer_to_ref'] / nr:>+7.1%} {mlp:>7} {x['r_norm']:>7.2f} {x['cos_ref']:>12.2f}")
    lines.append(f"方向へ書き足したニューロンの上位(寄与 = 活性の差 × 書く向きの r* 成分、割合は ‖r*‖ に対して):")
    for x in d["top"][:show]:
        lines.append(f"  L{x['layer']:<3} N{x['neuron']:<6} {x['share']:+.2%}  活性 A {x['act_a']:+.2f} / B {x['act_b']:+.2f}  向き {x['align']:+.2f}")
    if d.get("mlp_check_max") is not None:
        lines.append(f"確かめ: 式で求めた MLP の出力と捕捉した出力の差 最大 {d['mlp_check_max']:.1%}")
    return d, "\n".join(lines), 0


@gne_command(app, "writers-export")
def writers_export(c: Common, holder: dict, name: str = typer.Option(..., "--name", help="gne writers の分析の名前"),
                   out: str = typer.Option(..., "--out", help="書き出す方向の名前"),
                   part: str = typer.Option("mlp", "--part", help="mlp / mixer / all(mixer + MLP)/ r(残差の差そのもの)"),
                   top: Optional[int] = typer.Option(None, "--top", help="--part mlp: 参照の方向への寄与の上位 N 個のニューロンだけ"),
                   layers: Optional[str] = typer.Option(None, "--layers", help="all / 10-16 / 1,5,9-12")):
    """書き手の分析の書き足しを、層ごとの方向として書き出す。"L:dir:<out>:1"(dose_unit raw)で、A の状態で書かれた量を
    その層にそのまま足す(倍率で強める)。上位の書き手だけを足して性格が出るかを確かめる用。"""
    from .writers import export_writes
    if not re.fullmatch(r"[\w.\-]+", out):
        raise GneError("BAD_ARGS", "--out は英数字・_・-・. だけにしてください")
    s = holder["session"] = c.session()
    d = export_writes(s, name, out, part=part, top=top, layers=parse_layers(layers))
    text = (f"{d['path']}({part}{'' if top is None else f'、上位 {top} 個'}、{len(d['layers'])} 層)\n"
            + "  ‖v_L‖: " + " ".join(f"L{L}:{n:.2f}" for L, n in d["norms"].items())
            + f"\n使い方(raw の倍率): --dose-unit raw " + " ".join(f"--unit {u}" for u in d["units"][:3]) + (" …" if len(d["units"]) > 3 else ""))
    return d, text, 0


@gne_command(heads_app, "contrast", "heads contrast")
def heads_contrast(c: Common, holder: dict,
                   contrast: Path = typer.Option(..., "--contrast", help="対照集合 YAML(triggers があれば trigger_mass も測る)"),
                   name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は対照集合の name)"),
                   direction: Optional[str] = typer.Option(None, "--direction", help="dir_cos に使う方向(既定は対照集合と同じ名前の方向)"),
                   system_b2: Optional[str] = typer.Option(None, "--system-b2", help="基準値に使う別の中立の system(既定は同じくらいの長さの中立の文)"),
                   layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12"),
                   max_tokens: int = typer.Option(48, "--max-tokens", help="比べる返事の長さ(system_a で greedy に作る)"),
                   sort: str = typer.Option("z", "--sort", help="表の並び: z / trigger_mass / pattern_shift / out_shift / dir_cos(保存は z の順)"),
                   show: int = typer.Option(20, "--show")):
    """同じ会話をペルソナあり(system_a)と中立(system_b)で流し、ヘッドごとに注目と出力の差を測って順位づける。
    基準値は中立どうし(system_b と system_b2)の差の p95。"""
    from .heads import METRICS
    if sort not in ("z", *METRICS):
        raise GneError("BAD_ARGS", f"--sort は z / {' / '.join(METRICS)} のどれかです")
    s = holder["session"] = c.session()
    d = s.heads_contrast(contrast, name=name, direction=direction, system_b2=system_b2, layers=parse_layers(layers),
                         max_tokens=max_tokens)
    fl = d["floors"]
    rows = d["top"]
    if sort != "z":
        from .heads import load_candidates
        rows = sorted((x for x in load_candidates(s, d["name"]) if x[sort] is not None), key=lambda x: -x[sort])
    lines = [f"{d['path']}({d['n_heads']} ヘッド、{d['n_prompts']} プロンプト(トリガーあり {d['n_with_triggers']})、"
             f"方向 {d['direction'] or 'なし'}、{d['seconds']:.0f} 秒)",
             "基準値(中立どうしの差の p95): " + "、".join(f"{k} {v:.3f}" for k, v in fl.items()),
             f"  {'順':>3} {'住所':>9} {'種類':>6} {'trigger':>8} {'pattern':>8} {'out':>6} {'dir_cos':>8} {'z':>6} {'null':>5}"]
    for i, x in enumerate(rows[:show], 1):
        lines.append(f"  {i:>3} {('L' + str(x['layer']) + ' H' + str(x['head'])):>9} {x['kind']:>6} "
                     f"{_metric(x['trigger_mass'], '+.3f'):>8} {_metric(x['pattern_shift'], '.3f'):>8} "
                     f"{_metric(x['out_shift'], '.2f'):>6} {_metric(x['dir_cos'], '+.3f'):>8} {_metric(x['z'], '.1f'):>6} "
                     f"{_metric(None if x['null_pct'] is None else x['null_pct'] * 100, '.0f'):>4}%")
    lines.append("読み方: trigger が大きいヘッドは「気づく係」、dir_cos が大きいヘッドは「ペルソナの方向を書く係」。"
                 "試す: gne steer --unit L:Hh:x0 / x2 --compare")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "contrast", "experts contrast")
def experts_contrast(c: Common, holder: dict,
                     contrast: Path = typer.Option(..., "--contrast", help="対照集合 YAML"),
                     name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は対照集合の name)"),
                     direction: Optional[str] = typer.Option(None, "--direction", help="contrib_cos に使う方向(既定は対照集合と同じ名前の方向、無ければ l_out の差)"),
                     system_b2: Optional[str] = typer.Option(None, "--system-b2", help="基準値に使う別の中立の system"),
                     layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12(MoE の層だけ測る)"),
                     max_tokens: int = typer.Option(48, "--max-tokens", help="比べる返事の長さ(system_a で greedy に作る)"),
                     sort: str = typer.Option("z", "--sort", help="表の並び: z / usage_shift / weight_shift / contrib_cos / contrib_norm"),
                     show: int = typer.Option(20, "--show")):
    """同じ返事をペルソナあり(system_a)と中立(system_b)で読ませ、MoE の層の専門家ごとに選ばれ方と寄与の差を測って順位づける。
    基準値は中立どうし(system_b と system_b2)の差の p95。"""
    from .experts import METRICS, load_expert_candidates
    if sort not in ("z", *METRICS):
        raise GneError("BAD_ARGS", f"--sort は z / {' / '.join(METRICS)} のどれかです")
    s = holder["session"] = c.session()
    d = s.experts_contrast(contrast, name=name, direction=direction, system_b2=system_b2, layers=parse_layers(layers),
                           max_tokens=max_tokens)
    rows = d["top"] if sort == "z" else sorted(load_expert_candidates(s, d["name"]),
                                               key=lambda x: -(abs(x[sort]) if sort != "contrib_norm" else x[sort]))
    lines = [f"{d['path']}({d['n_experts']} 専門家、{d['n_prompts']} プロンプト、方向 {d['direction'] or 'l_out の差'}、{d['seconds']:.0f} 秒)",
             "基準値(中立どうしの差の p95): " + "、".join(f"{k} {v:.3f}" for k, v in d["floors"].items()),
             f"  {'順':>3} {'住所':>8} {'選択率 A→B':>12} {'usage':>7} {'weight':>7} {'cos':>6} {'norm':>6} {'z':>5} {'null':>5}"]
    for i, x in enumerate(rows[:show], 1):
        lines.append(f"  {i:>3} {('L' + str(x['layer']) + ' E' + str(x['expert'])):>8} {x['rate_a']:5.2f}→{x['rate_b']:<5.2f} "
                     f"{x['usage_shift']:+7.3f} {x['weight_shift']:+7.3f} {x['contrib_cos']:+6.2f} {x['contrib_norm']:6.2f} "
                     f"{x['z']:5.1f} {x['null_pct'] * 100:4.0f}%")
    lines.append("読み方: usage が大きい専門家は「ペルソナのときに呼ばれる」、cos が大きい専門家は「ペルソナの方向を書く」。"
                 "試す: gne steer --unit L:Ee:x0(消す)/ L:Ee:x2(強める)--compare")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "sweep", "experts sweep")
def experts_sweep(c: Common, holder: dict, layer: int = typer.Option(..., "--layer", "-l", help="MoE の層"),
                  experts: Optional[str] = typer.Option(None, "--experts", help="試す専門家(例 0,3,7。既定は全部)"),
                  ks: str = typer.Option("0,2", "--ks", help="専門家の出力に掛ける倍率(0 = 消す、2 = 強める)"),
                  design: str = typer.Option("quick", "--design", help="configs/designs.yaml の設計(プロンプトだけを使う)"),
                  prompt_set: str = typer.Option("en", "--prompt-set"),
                  max_tokens: int = typer.Option(48, "--max-tokens"),
                  run: Optional[str] = typer.Option(None, "--run", help="記録の名前(既定 L<層>-experts-<設計>)"),
                  show: int = typer.Option(15, "--show"), yes: bool = _YES):
    """層の各専門家を消す・強めるスケールパッチで生成し、語の出方で順位づける(1 専門家ごとに読み直す)。
    帰無は同じ層の全専門家の分布(null = mass がその専門家より小さい専門家の割合)。"""
    s = holder["session"] = c.session()
    exs = [int(x) for x in experts.split(",")] if experts else None
    kk = tuple(float(x) for x in ks.split(","))
    n = len(exs) if exs else s.weights.moe_layer(layer).n_expert
    _gate(s, "experts sweep", {"n": n * len(kk), "max_tokens": max_tokens}, yes, None)
    d = s.experts_sweep(layer, ks=kk, design=design, prompt_set=prompt_set, max_tokens=max_tokens, experts=exs, run=run)
    lines = [f"{d['path']}(L{layer}、専門家 {d['n_experts']} 個 × 倍率 {d['ks']}、読み直し平均 {d['reload_s']['mean']:.2f} 秒、{d['seconds']:.0f} 秒)"]
    for u in d["top"][:show]:
        lines.append(f"  {u['rank']:>3}. L{layer} E{u['expert']:<3} mass {u['mass']:5.1f}  null {u['null_pct'] * 100:3.0f}%  "
                     + " ".join(w[0] for w in u["words"][:8]))
    lines.append("試す: gne steer --unit L:Ee:x0 / x2 --compare、専門家の調書は gne experts show L E")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "show", "experts show")
def experts_show(c: Common, holder: dict, layer: int = typer.Argument(..., help="層 L"),
                 expert: int = typer.Argument(..., help="専門家の番号"),
                 top: int = typer.Option(20, "--top", help="ニューロンの上位の数")):
    """専門家 1 個の調書(使用統計・選ばれやすいトークン・対照分析での順位・ニューロンの上位)。"""
    s = holder["session"] = c.session()
    d = s.expert(layer, expert, top=top)
    lines = [f"L{layer} E{expert}  専門家 {d['n_expert']} 個中 {d['n_expert_used']} 個を選ぶ({d['routing']})、幅 {d['n_ff']}"
             + (f"、ルーターのバイアス {d['router_bias']:+.4f}" if d["router_bias"] is not None else "")]
    u = d["usage"]
    if u:
        lines.append(f"使用: 選択率 {u['rate']:.1%}({u['n_routed']}/{u['n_tokens']} トークン{'' if u['reliable'] else '、少ないので分位点は目安'})、"
                     f"重みの平均 {u['weight_mean']:.3f}")
        lines.append("よく選ぶトークン: " + " ".join(f"{x['token']!r}×{x['count']}" for x in u["top_tokens"]))
    else:
        lines.append("使用統計なし(gne stats act --layers で作れます)")
    for x in d["contrasts"]:
        lines.append(f"対照分析 {x['name']}: #{x['rank']}/{x['of']}  選択率 {x['rate_a']:.2f}→{x['rate_b']:.2f}  "
                     f"usage {x['usage_shift']:+.3f}  cos {x['contrib_cos']:+.2f}  z {x['z']:.1f}")
    lines.append("ニューロン(書き込みの大きさ q999 × ‖W_down[:, n]‖ の順): " +
                 ", ".join(f"N{x['neuron']}" for x in d["neurons"][:12]))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "tf", "heads tf")
def heads_tf(c: Common, holder: dict,
             contrast: Path = typer.Option(..., "--contrast", help="対照集合(返事を作る質問)"),
             direction: str = typer.Option(..., "--direction", help="弱める方向(gne direction の名前)"),
             target: str = typer.Option(..., "--target", help="対象の文を見つける正規表現(一致した文字を含む文が対象)"),
             layers: Optional[str] = typer.Option(None, "--layers", help="層ごとに測る層(例 1-29。省くと 1〜最終層の 1 つ前)"),
             layers_heads: Optional[str] = typer.Option(None, "--heads-layers", help="ヘッドごとに測る層。省くと、層ごとの (a) が正で中央値以上の層"),
             s: float = typer.Option(10.0, "--s", help="弱める強さ(proj の s)"),
             direction_layer: str = typer.Option("own", "--direction-layer", help="own(そのヘッドの層の方向)/ base(基準層の方向)"),
             side: str = typer.Option("a", "--side", help="返事を作る側: a(system_a / user_prompts。既定)/ b"),
             subset: str = typer.Option("all", "--subset", help="質問: all / even / odd"),
             span: str = typer.Option("sentence", "--span", help="対象: sentence(一致を含む文)/ match(一致した文字だけ)"),
             max_tokens: int = typer.Option(256, "--max-tokens", help="返事の長さの上限(書き終えた返事だけを使う)"),
             others: int = typer.Option(64, "--others", help="返事ごとの、それ以外のトークンの数"),
             name: Optional[str] = typer.Option(None, "--name", help="結果を <root>/heads/<model_id>/<名前>.tf.json に書く"),
             lora_when: str = _LORA_WHEN):
    """teacher forcing の目安で、層ごと → ヘッドごとに、方向成分を弱めたときの (a) 対象の文のトークンの対数確率の下がり方
    (それ以外のトークンの変化を引いたもの)、(b) それ以外のトークンの変化の絶対値、返事の終わりのトークンの変化を測る。
    gne heads pipeline の因果の確かめは基準層での射影で測るので、基準層より後ろのヘッドはこちらで確かめる。返事は生成しない。"""
    from .heads_tf import screen, summary_lines
    sess = holder["session"] = c.session()
    d = screen(sess, str(contrast), direction=direction, target=target, layers=layers, layers_heads=layers_heads, s=s,
               direction_layer=direction_layer, side=side, subset=subset, span=span, max_tokens=max_tokens, others=others, name=name,
               lora_when=lora_when)
    return d, "\n".join(summary_lines(d)), 0


@gne_command(heads_app, "attention", "heads attention")
def heads_attention(c: Common, holder: dict, text: str = typer.Option(..., "--text", "-t", help="流す文"),
                    pos: int = typer.Option(-1, "--pos", help="見るトークンの位置(負は後ろから)"),
                    layer: Optional[int] = typer.Option(None, "--layer"), head: Optional[int] = typer.Option(None, "--head"),
                    top: int = typer.Option(5, "--top"), chat: bool = typer.Option(False, "--chat", help="text をユーザーの発話としてテンプレートに入れる"),
                    system: Optional[str] = typer.Option(None, "--system", help="--chat の system")):
    """選んだトークンが各ヘッドでどこを見ているか(上位 top)と、per-head 出力のノルム(fires のヘッド版)。"""
    s = holder["session"] = c.session()
    d = s.attention(text, pos=pos, layer=layer, head=head, top=top, system=system, chat=chat)
    lines = [f"{d['n_tokens']} トークン、位置 {d['pos']} {d['tokens'][d['pos']]!r}"]
    rows = sorted(d["heads"], key=lambda x: -x["norm"])
    for x in rows[: (len(rows) if layer is not None else 30)]:
        t = " ".join(f"{y['token']!r}({y['weight']:.2f})" for y in x.get("top", []))
        lines.append(f"  L{x['layer']:<3} H{x['head']:<3} {x['kind']:<6} ‖out‖ {x['norm']:7.2f}  {t}")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "listen", "heads listen")
def heads_listen(c: Common, holder: dict, user: str = typer.Option(..., "--user", "-u", help="ユーザーの発話"),
                 heads: str = typer.Option(..., "--heads", help="見るヘッド(例 14:H0-3,16:H2、L:H* で層の全ヘッド)"),
                 system: Optional[str] = typer.Option(None, "--system", help="system(@FILE でファイルから)"),
                 reply: Optional[str] = typer.Option(None, "--reply", help="返事(省くと greedy に作る)"),
                 max_tokens: int = typer.Option(64, "--max-tokens", help="返事を作るときの長さ"),
                 direction: Optional[str] = typer.Option(None, "--direction", help="寄与を測る方向(保存済みの名前。その層の分を使う)"),
                 top: int = typer.Option(20, "--top")):
    """返事のトークンが、選んだヘッドで文脈のどのトークンに注目し、各トークンが方向にどれだけ寄与したか(注目 × ゲート × OV の分解)。"""
    s = holder["session"] = c.session()
    if system and system.startswith("@"):
        system = Path(system[1:]).read_text(encoding="utf-8")
    d = s.heads_listen(user, heads=heads, system=system, reply=reply, max_tokens=max_tokens, direction=direction, top=top)
    hs = ",".join(f"L{x['layer']}H{x['head']}" for x in d["heads"])
    lines = [f"{d['n_tokens']} トークン(返事は {d['reply_start']} から): {d['reply'][:160]!r}", f"ヘッド {hs}"]
    for k, x in d["by_role"].items():
        lines.append(f"  {k:<8} 注目 {x['attn']:.3f}" + ("" if x["contrib"] is None else f"  寄与 {x['contrib']:+.4f}"))
    for L, x in (d["layers"] or {}).items():
        lines.append(f"L{L}: 層全体の寄与 {x['contrib_total']:+.4f}(ヘッドごと " + " ".join(f"{v:+.3f}" for v in x["contrib_by_head"])
                     + f")、分解の誤差 {x['check_rel_err'] if x['check_rel_err'] is not None else '—'}")
    for title, key in (("寄与の上位", "top_contrib"), ("注目の上位", "top_attn")):
        if d[key]:
            lines.append(title + ": " + " ".join(f"{x['token']!r}({x['value']:+.3f})" for x in d[key]))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "show", "heads show")
def heads_show(c: Common, holder: dict, layer: int = typer.Argument(..., help="層 L"),
               head: int = typer.Argument(..., help="ヘッド番号"),
               lens: bool = typer.Option(True, "--lens/--no-lens", help="W_O ブロックの logit lens(CPU で数秒〜)")):
    """ヘッド 1 個の調書(種類・対照分析での順位・名前・当てた gain・W_O ブロックの logit lens)。"""
    s = holder["session"] = c.session()
    d = s.head(layer, head, lens=lens)
    lines = [f"L{layer} H{head}" + (f"「{d['name']}」" if d["name"] else "") +
             f"  {d['kind']}、{d['n_head']} ヘッド(K/V {d['n_head_kv']})、幅 {d['head_dim']}、{d['writer']} の列 {d['block'][0]}:{d['block'][1]}"
             + (f"、K/V グループ {d['kv_group']}" if d["kv_group"] is not None else "")]
    for x in d["contrasts"]:
        lines.append(f"対照分析 {x['name']}: #{x['rank']}/{x['n_ranked']}  trigger {_metric(x['trigger_mass'], '+.3f')}  "
                     f"pattern {_metric(x['pattern_shift'], '.3f')}  out {_metric(x['out_shift'], '.2f')}  "
                     f"dir_cos {_metric(x['dir_cos'], '+.3f')}  z {_metric(x['z'], '.1f')}")
    if d["gain_k"]:
        lines.append("当てた gain: " + ", ".join(f"×{k:g}" for k in d["gain_k"]))
    if d["logit_lens"]:
        ll = d["logit_lens"]
        lines.append(f"W_O ブロックの logit lens(1 本目の特異値の割合 {ll['sv_share']:.0%}):")
        for i, cp in enumerate(ll["components"], 1):
            lines.append(f"  主成分 {i}: ↑ {_toks(cp['up_tokens'])}\n{'':11}↓ {_toks(cp['down_tokens'])}")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "query", "heads query")
def heads_query(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), head: int = typer.Option(..., "--head"),
                direction: str = typer.Option(..., "--direction", help="ペルソナの方向(gne direction の名前)。これが入ったときだけ働く"),
                seek: Path = typer.Option(..., "--seek", help="探しに行く語(triggers)を持つ対照集合 YAML"),
                scales: str = typer.Option("0,0.5,1,2,4", "--scales")):
    """(実験的、CHANGE-04 E)ヘッドの Q に rank-1 の LoRA を足し、ペルソナの方向が入ったときだけトリガーを見に行かせる。
    scale ごとに、そのヘッドのトリガーへの注目をペルソナあり/なしで測る(V17)。レシピでは
    {layer, kind: head, head, mode: query, direction, seek, scale}。"""
    s = holder["session"] = c.session()
    d = s.heads_query(layer, head, direction=direction, seek=seek, scales=_doses(scales))
    lines = [f"L{layer} H{head}(K/V グループ {d['kv_group']}、u は次元 {d['dims'][0]}〜{d['dims'][1] - 1} の {d['dims'][2]} 個、"
             f"トリガーのトークン {d['n_trigger_tokens']}、{d['seconds']:.0f} 秒)",
             f"v·norm(x)(返事を書き始める位置): ペルソナあり {d['v_mean_a']:.2f} / なし {d['v_mean_b']:.2f}",
             f"  {'scale':>6} {'あり':>8} {'なし':>8} {'他のヘッドの最大の変化':>12}"]
    for r in d["rows"]:
        lines.append(f"  {r['scale']:>6g} {r['head_a']:>8.4f} {r['head_b']:>8.4f} {r['others_shift_max']:>12.4f}")
    lines.append(("単調に増える" if d["monotonic"] else "単調ではない") +
                 f"(あり {d['gain_a']:+.3f}、なし {d['gain_b']:+.3f})")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "name", "heads name")
def heads_name(c: Common, holder: dict, layer: int = typer.Argument(...), head: int = typer.Argument(...),
               name: str = typer.Argument("", help="名前(空で消す)")):
    """ヘッドに名前を付ける(ニューロンと同じ names に "L:Hh" で入る)。"""
    s = holder["session"] = c.session()
    d = s.set_head_name(layer, head, name)
    return d, f"L{layer} H{head}: {name or '(名前を消しました)'}", 0


@gne_command(app, "neuron")
def neuron(c: Common, holder: dict, layer: int = typer.Argument(..., help="層 L"),
           n: int = typer.Argument(..., help="ニューロン番号"),
           rollouts: int = typer.Option(4, "--rollouts", help="調書に入れる rollout の数"),
           compute: bool = typer.Option(False, "--compute", help="無い logit lens / steer lens をこのニューロンだけ計算する")):
    """ニューロン 1 個の調書(持っている情報を全部まとめる)。"""
    s = holder["session"] = c.session()
    d = s.neuron(layer, n, rollouts=rollouts, compute=compute)
    lines = [f"L{layer} N{n}" + (f"「{d['name']}」" if d["name"] else "") + f"  ‖W_down‖={d['down_norm']:.3f}",
             "coverage: " + ", ".join(f"{k} {'○' if v else '×'}" for k, v in d["coverage"].items())]
    sw = d["sweep"]
    if sw:
        lines.append(f"sweep({sw['run']}、{sw['design']}): #{sw['rank']}/{sw['n_ranked']}  mass {sw['mass']:.2f}  "
                     f"null {sw['null_pct']:.0%}  語 " + ", ".join(f"{w}({cnt})" for w, cnt, _ in sw["words"][:8]))
        for r in sw["rollouts"]:
            lines.append(f"  [{r['prompt']} {r['dose']:+}] {r['text'][:150]!r}")
    if d["steer_lens"]:
        st = d["steer_lens"]
        lines.append(f"steer lens: KL+ {st['kl_up']:.3f}({st['pct_up']:.0%}) KL- {st['kl_down']:.3f}({st['pct_down']:.0%})"
                     f"  対照 p95 {st['kl_null_p95'] or 0:.3f}\n  + {_toks(st['up'])}\n  - {_toks(st['down'])}")
    if d["logit_lens"]:
        lg = d["logit_lens"]
        lines.append(f"logit lens(peak z {lg['peak_z']:.1f}):\n  ↑ {_toks(lg['up'])}\n  ↓ {_toks(lg['down'])}")
    for name, v in d["directions"].items():
        lines.append(f"逆引き {name}: cos {v['cos']:+.3f}(層内 {v['rank_in_layer']} 位)")
    if d["activation"]:
        a = d["activation"]
        lines.append(f"活性: absmax {a['absmax']:.3g}  q999 {a['q999']:.3g}  rms {a['rms']:.3g}")
    for wr in d.get("writers", []):
        lines.append(f"書き手 {wr['name']}: 方向 L{wr['ref_layer']} への寄与 {wr['share']:+.2%}(#{wr['rank']}/{wr['n_ranked']})、"
                     f"活性 A {wr['act_a']:+.2f} / B {wr['act_b']:+.2f}")
    for e in d["evals"]:
        how = f"x{e['k']:g}" if e["mode"] == "gain" else f"{e['dose']:+g}"
        ship = "配布可なし" if e["max_shippable_dose"] is None else f"配布可の最大倍率 {e['max_shippable_dose']:g}"
        top = e["at_max"]
        lines.append(f"eval {e['name']}({how}、when={e['when']}、ユニット {e['n_units']}): {ship}"
                     + (f"、倍率 {top['dose']:g} で能力 −{top['capability_drop_pt']:.1f}pt・新語 {top['novelty']:.2f}" if top else ""))
    if d["gain_k"]:
        lines.append("当てたことのある gain: " + " ".join(f"x{k:g}" for k in d["gain_k"]))
    return d, "\n".join(lines), 0


@app.command("mcp")
def mcp_cmd(ctx: typer.Context,
            model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF ファイル"),
            ui_url: Optional[str] = typer.Option(None, "--ui-url", help="gne serve の URL(ui_* ツール用)"),
            root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT"),
            n_gpu_layers: Optional[int] = typer.Option(None, "--n-gpu-layers",
                                                       help="GPU に載せる層数(-1 = 全部)。gne serve と同時なら 0 で GPU を UI に譲れる")):
    """MCP サーバ(stdio)。Claude Code から `claude mcp add gne -- gne mcp --model <path>` で接続する。"""
    from .mcp_server import main as mcp_main
    c: Common = ctx.obj or Common()
    path = model or c.model
    if path is None:
        print("エラー[BAD_ARGS]: --model を指定してください", file=sys.stderr)
        raise typer.Exit(2)
    mcp_main(str(path), root=str(root or c.root) if (root or c.root) else None, ui_url=ui_url,
             n_gpu_layers=c.n_gpu_layers if n_gpu_layers is None else n_gpu_layers, n_ctx=c.n_ctx, seed=c.seed)


@app.command("serve")
def serve_cmd(ctx: typer.Context,
              model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF ファイル"),
              port: int = typer.Option(8791, "--port"),
              host: str = typer.Option("127.0.0.1", "--host", help="ローカル専用(127.0.0.1)"),
              root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT"),
              openai: bool = typer.Option(False, "--openai", help="OpenAI 互換の /v1/chat/completions も出す(レシピと when は gne で指定、§6.15)"),
              mmproj: Optional[Path] = typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                                    help="音声の入力(input_audio)に使う mmproj(既定はモデルと同じフォルダの mmproj*.gguf)")):
    """Web UI(http://127.0.0.1:8791)。"""
    from .ui.server import serve
    c: Common = ctx.obj or Common()
    path = model or c.model
    if path is None:
        print("エラー[BAD_ARGS]: --model を指定してください", file=sys.stderr)
        raise typer.Exit(2)
    try:
        print(f"gne serve: http://{host}:{port}/" + (f"  (OpenAI 互換: http://{host}:{port}/v1)" if openai else ""), file=sys.stderr)
        serve(path, host=host, port=port, root=root or c.root, n_gpu_layers=c.n_gpu_layers, n_ctx=c.n_ctx, seed=c.seed,
              openai=openai, mmproj=mmproj or c.mmproj)
    except GneError as e:
        print(f"エラー[{e.code}]: {e.message}", file=sys.stderr)
        raise typer.Exit(2) from e



# --- CHANGE-06: ヘッドの方向成分の射影 ----------------------------------------------------------------------

def _ints(text: Optional[str]) -> Optional[list[int]]:
    if text is None or text == "":
        return None
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"{text!r} はカンマ区切りの整数です(例 38,50,62)") from e


def _f(x, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


@gne_command(direction_app, "score", "direction score")
def direction_score(c: Common, holder: dict,
                    name: str = typer.Option(..., "--name", help="方向の名前(gne direction で作ったもの)"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合 YAML(既定は方向を作った対照集合)"),
                    layers: Optional[str] = typer.Option(None, "--layers", help="測る層(例 38,50,62。既定は全層で、介入が無ければ cohen_d 最大の層を基準層として記録する)"),
                    positions: str = typer.Option("last", "--positions", help="測定位置: last / last:K(最後の K トークン)/ assistant(生成プロンプトのトークン)"),
                    recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                    side: str = typer.Option("both", "--side", help="both / A / B"),
                    subset: str = typer.Option("all", "--subset", help="all / even(測定用)/ odd(確認用)"),
                    set_base: Optional[int] = typer.Option(None, "--set-base", help="基準層を手で決めて記録する"),
                    record: Optional[bool] = typer.Option(None, "--record/--no-record", help="cohen_d が最大の層を基準層として記録する(既定はまだ記録が無いときだけ)")):
    """速い指標(CHANGE-06 B): 生成せず、対照集合の A 側・B 側をプロンプトの最後まで読ませて、層ごとに方向への射影の値
    (残差 · r̂_L)を測る。--unit / --recipe を渡すと、その介入での射影の値の変化と、残差の差の方向成分・直交成分(drift_par / drift_orth)も出す。"""
    s = holder["session"] = c.session()
    d = s.direction_score(name, contrast=contrast, layers=_ints(layers), positions=positions, units=unit,
                          recipe=recipe, side=side, subset=subset, set_base=set_base, record_base=record)
    iv = d["intervention"] is not None
    sides = [x for x in "AB" if x in d["n"]]
    head = f"  {'層':>4} {'d':>6} " + " ".join(f"{x + ' 平均':>9} {'sd':>6}" for x in sides) + f" {'cos基準':>7}"
    if iv:
        head += " │ " + " ".join(f"{x + ' 下がり':>8} {x + ' 直交':>7}" for x in sides)
    lines = [f"方向 {d['direction']}(A {d['n'].get('A', 0)} / B {d['n'].get('B', 0)} 例、位置 {d['positions']}、"
             f"{d['subset']}、{d['seconds']:.1f} 秒)", head]
    for r in d["layers"]:
        line = f"  {r['layer']:>4} {_f(r['cohen_d'], '6.2f')} " + " ".join(
            f"{r[x]['mean']:>9.2f} {r[x]['sd']:>6.2f}" for x in sides) + f" {_f(r['cos_base'], '+7.2f')}"
        if iv:
            line += " │ " + " ".join(f"{r['drop'][x]:>+8.2f} {r['drift'][x]['orth']:>7.4f}" for x in sides)
        if r["layer"] == d["base_layer"]:
            line += "  ← 基準層" + ("(記録)" if d["base_recorded"] else "")
        lines.append(line)
    if not iv:
        lines.append("次: gne heads causal --name " + d["direction"] + " で因果で効くヘッドを探す")
    return d, "\n".join(lines), 0


# --- CHANGE-07: 鍵つきの書き込み(keyed write)--------------------------------------------------------------

_KEY_POS = ("書き込みたい位置: response / assistant / last / last:K / before:<正規表現>(推論時と同じ文脈の返事で、一致する文字を"
            "書く直前。書き込みたい位置の取り方 (b))。既定は対照集合の positions、無ければ response")
_KEY_POS_B = "書き込みたくない位置(既定: before:<re> なら not-before:<re>、それ以外は書き込みたい位置と同じ指定)"
_KEY_REPLIES_A = ("書き込みたい側の返事を読ませるファイル(YAML / JSON、質問と同じ長さのリストか {質問: 返事})。"
                  "before:<re> のときは書き込みたい位置と書き込みたくない位置が同じ返事にあるので 1 つだけ渡す")
_KEY_REPLIES_B = "書き込みたくない側の返事を読ませるファイル"
_KEY_IV = "この介入を当てた状態で捕捉する(レシピ YAML・保存したレシピの名前、またはユニットの書き方。複数可)"
_REPLY_KIND = {"given": "与えた", "generated": "生成"}


def _iv_arg(iv: Optional[list[str]]):
    """--iv → keyed_build.intervention に渡す形: レシピのパスか保存したレシピの名前 1 つ、またはユニットの書き方のリスト。"""
    if not iv:
        return None
    if len(iv) == 1 and (Path(iv[0]).exists() or ":" not in iv[0]):
        return iv[0]
    return list(iv)


def _floats(text: str, opt: str) -> list[float]:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"{opt} {text!r} はカンマ区切りの数です(例 1,2)") from e


def _fc(x, spec: str) -> str:
    """表の列: 数を spec(例 '>8.3f')で書き、None は同じ幅の —。"""
    return format("—", spec.split(".")[0]) if x is None else format(x, spec)


def _target_who(target: str) -> str:
    """鍵の書き込み先(ffn / attn / shared / expert:e)→ ユニットの記法の書き方(ffn / attn / S / Ee)。"""
    if target.startswith("expert:"):
        return f"E{target.split(':', 1)[1]}"
    return _keyed_who(target)


def _replies_text(replies: dict | None) -> str:
    if not replies:
        return ""
    return "、返事 " + "・".join(f"{g} {_REPLY_KIND.get(v, 'なし')}" for g, v in replies.items())


_KEY_FIT = ("鍵の作り方: mean(既定。いまの作り方 = 書き込みたい位置の状態の平均から、書き込みたくない位置にも現れる成分を取り除く)/ "
            "ridge(最小二乗の鍵。位置 1 つずつを行にして、書き込みたい位置で 1・書き込みたくない位置で 0 を返す鍵を閉じた式で解く。"
            "書き込みたくない位置の重みは「場面の群 × 位置の区分」のますごとに同じ。FiSH の位置の鍵 = --target mlpin --positions pos:<範囲> だけ)")
_KEY_C = "--key-fit ridge の正則化の強さ(行列の対角の平均の何倍か。例 1)。省くと、鍵を作る質問だけを使った質問単位の 5 分割で、0.01・0.1・1・10・100 から決める"
_KEY_CONV = ("--key-fit ridge のセルに、会話の形(single = system なしの 1 ターン / multi_turn = 複数ターン / system = system あり / "
             "system_multi_turn)も入れる(既定は入れない。docs/fish.md §3「会話の形を混ぜる」)")
_KEY_CRIT = ("--key-fit ridge で、決め手のセル(dont_touch の群の、鍵が開く位置と同じ種類の位置)の重みを何倍にするか(既定 1 = そのまま。例 10)。"
             "鍵を 1 本ずつ作るときだけ")
_KEY_FPMAX = ("--key-fit ridge で、交差検証の決め手のセルの誤検出(キーの出力 > 0.4 の割合。セルごとの平均)がこの割合を超える層は、"
              "超えなくなるまでキーを縮める(例 0.02。既定は縮めない)。鍵を 1 本ずつ・--key-c を省いたときだけ")
_TARGET_REPLY = ("--key-fit ridge で、狙う場面の応答のうち、この正規表現に一致したものだけを狙う場面にする(例 '^◇'。"
                 "対照集合の target_reply より優先。一致しなかった応答は scene_other の群として書き込みたくない側に入る)")
_PRIOR_MT = "対照集合の前のやり取りの応答(assistant の content: null)を無介入のモデルで埋めるときの上限(既定 256)"


def _ridge_lines(d: dict) -> list[str]:
    """最小二乗の鍵の追加の記録(会話の形・target_reply・縮め方・決め手のセルの誤検出)を数行に。"""
    ri = d.get("ridge") or {}
    out = []
    forms = ri.get("forms") or {}
    if len(forms) > 1 or ri.get("conv_cells"):
        out.append("  会話の形: " + "、".join(f"{k} {v} 問" for k, v in forms.items()) + ("(セルに形も入れた)" if ri.get("conv_cells") else ""))
    tr = ri.get("target_reply")
    if tr:
        out.append(f"  target_reply {tr['pattern']!r}: 一致した応答 {tr['matched']}、一致しなかった応答 {tr['other']}(scene_other)")
    if ri.get("crit"):
        out.append(f"  決め手のセルの重み ×{ri['crit']:g}(決め手の行 {ri.get('decisive_rows')})")
    for L, x in sorted((ri.get("shrink") or {}).items(), key=lambda kv: int(kv[0])):
        out.append(f"  L{L}: 決め手のセルの誤検出 {x['fp_before']:.3f} → {x['fp_after']:.3f}(キーを ×{x['scale']:.3f}。"
                   f"書き込みたい位置で ≥0.8 の割合 {x['want_before']:.3f} → {x['want_after']:.3f})")
    for L, tab in sorted((ri.get("cv_cells") or [{}])[0].items(), key=lambda kv: int(kv[0])) if ri.get("cv_cells") else []:
        dec = [c for c in tab if c.get("decisive")]
        want = [c for c in tab if c.get("want")]
        if want:
            out.append(f"  L{L}(交差検証): 書き込みたい位置で ≥0.8 " + "、".join(f"{c['group']} {c['bin']} {c['rate']:.3f}" for c in want)
                       + ("。決め手のセルで >0.4 " + "、".join(f"{c['group']} {c['rate']:.3f}" for c in dec[:6]) if dec else ""))
    return out


@gne_command(direction_app, "key", "direction key")
def direction_key(c: Common, holder: dict,
                  contrast: Path = typer.Option(..., "--contrast", help="対照集合 YAML(system_a・system_b と質問、任意で dont_touch・positions・replies。例 configs/contrast/zundamon_endings.yaml)"),
                  layers: str = typer.Option(..., "--layers", help="鍵を作る層(必須。例 8,14,20 / 10-16。Q の基底は層ごとに作るので全層は既定にしない。最終層と MTP の層は不可)"),
                  name: Optional[str] = typer.Option(None, "--name", help="鍵の名前(既定は対照集合の name)。<root>/keys/<model_id>/<名前>.npz に保存"),
                  positions: Optional[str] = typer.Option(None, "--positions", help=_KEY_POS),
                  positions_b: Optional[str] = typer.Option(None, "--positions-b", help=_KEY_POS_B),
                  skip: Optional[int] = typer.Option(None, "--skip", help="返事の先頭から落とすトークン数(既定は対照集合の skip、無ければ 0)"),
                  max_tokens: int = typer.Option(96, "--max-tokens", help="返事を生成するときの長さ"),
                  q_mode: str = typer.Option("examples", "--q-mode", help="Q(書き込みたくない位置と dont_touch の活性が張る部分空間の基底)を張る行: examples(例ごとの平均、既定)/ means(群ごとの平均。よく効くが選択性は粗い)/ samples(トークンの活性。選択性は高いが重い)"),
                  q_energy: float = typer.Option(0.99, "--q-energy", help="Q の打ち切り(特異値の二乗の累積の割合)"),
                  q_max_rank: Optional[int] = typer.Option(None, "--q-max-rank", help="Q の階数の上限"),
                  q_max_samples: int = typer.Option(4096, "--q-max-samples", help="--q-mode samples で使うトークンの上限(超えたら間引く)"),
                  subset: str = typer.Option("even", "--subset", help="使う質問: even(既定。key-check は odd で確かめる)/ odd / all"),
                  pseudo: int = typer.Option(16, "--pseudo", help="比較用の鍵(書き込みたい側・書き込みたくない側のラベルを例ごとにシャッフルして、同じ手順で作った鍵)の本数。"
                                                                "シャッフルは --seed で決まる"),
                  replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                  replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                  iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                  target: str = typer.Option("ffn", "--target", help="書き込み先: mlpin(計算で作るニューロン用。dense の MLP の入力 = 正規化の後の空間。返事の位置の鍵は --positions pos:1-3 のように書く)/ ffn(dense の ffn_down の入力)/ attn(attn_output・ssm_out の入力 = ヘッド出力の連結)/ shared(MoE の層の shared expert の ffn_down_shexp の入力)/ expert:e(ffn_down_exps の専門家 e の入力。専門家 e が選ばれた位置だけで作る)"),
                  dont_touch_start: Optional[bool] = typer.Option(None, "--dont-touch-start/--no-dont-touch-start", help="dont_touch の各群の質問の、返事を書き始める直前の位置も Q に入れる(既定は対照集合の dont_touch_start、無ければ入れる)。書き込みたくない側の質問のこの位置は入れない"),
                  key_fit: str = typer.Option("mean", "--key-fit", help=_KEY_FIT),
                  key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
                  key_conv_cells: bool = typer.Option(False, "--key-conv-cells", help=_KEY_CONV),
                  key_crit: Optional[float] = typer.Option(None, "--key-crit", help=_KEY_CRIT),
                  key_fp_max: Optional[float] = typer.Option(None, "--key-fp-max", help=_KEY_FPMAX),
                  target_reply: Optional[str] = typer.Option(None, "--target-reply", help=_TARGET_REPLY),
                  prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """keyed write の鍵 κ_L を作る(CHANGE-07)。書き込みたい位置の活性の平均 μ_L を、書き込みたくない位置と dont_touch の
    活性が張る空間 Q_L に直交させ、κ_Lᵀμ_L = 1 に正規化して保存する(方向とは別のファイル)。鍵は無介入で作る(--iv は重ねるときだけ)。
    作ったら gne direction key-check で、作成に使っていない例(既定 subset odd)で分離を確かめる。
    --key-fit ridge は、FiSH の位置の鍵(--target mlpin --positions pos:<範囲>)を最小二乗で作る(docs/fish.md §3。keyed write の鍵には使えない)。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "--layers に層を指定してください(all は使えません)", "例 --layers 8,14,20")
    s = holder["session"] = c.session()
    d = s.direction_key(contrast, name=name, layers=Ls, positions=positions, positions_b=positions_b, skip=skip,
                        max_tokens=max_tokens, q_mode=q_mode, q_energy=q_energy, q_max_rank=q_max_rank,
                        q_max_samples=q_max_samples, subset=subset, pseudo=pseudo, replies_a=replies_a,
                        replies_b=replies_b, iv=_iv_arg(iv), target=target, seed=c.seed, dont_touch_start=dont_touch_start,
                        progress=s.progress, key_fit=key_fit, key_c=key_c, key_conv_cells=key_conv_cells, key_crit=key_crit,
                        key_fp_max=key_fp_max, target_reply=target_reply, prior_max_tokens=prior_max_tokens)
    d.pop("warnings", None)                        # 警告はエンベロープの warnings に入っている
    n = d["counts"]
    moe = any("rows_a" in r for r in d["layers"])            # 書き込み先 shared・expert:e の鍵(層ごとの行の数を出す)
    how = "推論時と同じ文脈の返事" if d["mode"] == "same" else "system・recipe の文脈"
    lines = [f"{d['path']}(鍵 {d['name']}、書き込み先 {d['target']}、書き込みたい位置は{how}(mode {d['mode']})、{d['seconds']:.1f} 秒)",
             f"  位置: 書き込みたい位置 {d['positions']}・書き込みたくない位置 {d['positions_b']}、skip {d['skip']}、subset {d['subset']}、"
             + ("鍵の作り方 ridge(最小二乗、ますごとの重み)" if d.get("key_fit") == "ridge" else f"q_mode {d['q_mode']}") + f"、比較用の鍵 {d['n_pseudo']} 本",
             f"  例: 書き込みたい側 {n['a']} 例({n['rows_a']} 位置、書き込みたい位置のある例 {d['matched']['A']}/{d['matched']['of']})・"
             f"書き込みたくない側 {n['b']} 例({n['rows_b']} 位置)" + (f"・dont_touch {n['dt']} 例({n['rows_dt']} 位置)" if n.get("dt") else "")
             + _replies_text(d.get("replies"))]
    ds_ = d.get("dont_touch_start")
    if ds_ and ds_.get("on") and ds_.get("groups"):          # dont_touch の質問の、返事を書き始める直前の位置を Q に入れた行
        lines.append(f"  dont_touch の質問の、返事を書き始める直前の位置: {ds_['rows']} 行を Q に入れました("
                     + "・".join(f"{g} {r}" for g, r in ds_["groups"].items()) + ")")
    elif ds_ and not ds_.get("on") and d.get("dont_touch"):
        lines.append("  dont_touch の質問の、返事を書き始める直前の位置: Q に入れていません(--no-dont-touch-start か、対照集合の dont_touch_start: false)")
    rs = d.get("reply_start")
    if rs:                                                   # mode same: 書き込みたい位置のうち返事の冒頭にあるもの
        lines.append(f"  返事の冒頭: 書き込みたい位置の {rs['rows']} / {rs['rows_a']} が返事の最初の {rs['k']} トークンを決める位置"
                     + (f"(L{rs['layer']})" if rs.get("layer") is not None else "")
                     + f"、μ に占める重み {rs['share'] * 100:.0f}%"
                     + (f"(返事を書き始める直前の位置を Q に入れた dont_touch: {', '.join(rs['dont_touch_starts'])})" if rs["dont_touch_starts"] else ""))
    lines += [f"  {'層':>4} {'kn':>6} {'増幅率':>7} {'q_rank':>6} {'作成時AUC':>9}"
             + (f" {'rows_a':>6} {'rows_b':>6} {'gate_a':>7}" if moe else "")]
    for r in d["layers"]:
        lines.append(f"  {r['layer']:>4} {r['kn']:>6.3f} {r['gain']:>7.2f} {'—' if r['q_rank'] is None else r['q_rank']:>6} {_fc(r['build_auc'], '>9.3f')}"
                     + (f" {r['rows_a']:>6} {r['rows_b']:>6} {_fc(r.get('gate_a'), '>7.3f')}" if moe else "")
                     + ("  ← 弱い(kn < 0.05、書き込みたくない位置に漏れやすい)" if r["weak"] else ""))
    lines.append(("  kn = 1/(‖κ‖‖μ‖)、増幅率 = 1/kn(最小二乗の鍵には Q が無いので q_rank は出ません)" if d.get("key_fit") == "ridge" else
                  "  kn = ‖k‖/‖μ‖(1 に近いほど、書き込みたい位置の平均が書き込みたくない位置の部分空間の外にある)、増幅率 = 1/kn")
                 + ("。rows_a・rows_b = この層で書き込み先の行があった書き込みたい位置・書き込みたくない位置の数(専門家は"
                    "選ばれた位置だけ)、gate_a = 書き込みたい位置でのゲート・ルーターの重みの平均(LoRA の B をこれで割る)" if moe else ""))
    for x in d["dropped"]:
        lines.append(f"  L{x['layer']}: 外しました({x['error']})")
    lines += [f"注: {t}" for t in d["notes"]]
    if d.get("samples"):
        lines.append(f"返事の例: {d['samples'][0][:120]!r}")
    lines.append(f"次: gne direction key-check --key {d['name']} --contrast {contrast}(既定で subset odd = 作成に使っていない例)")
    return d, "\n".join(lines), 0


def _start_rho_text(sr: dict | None) -> str:
    """key-check の層の start_rho を 1 行に: 群ごとの、返事の冒頭の位置 0(返事を書き始める直前の位置)での ρ の中央値。"""
    if not sr:
        return ""
    items = ([("書き込みたくない側", sr["B"])] if sr.get("B") else []) + list((sr.get("dont_touch") or {}).items())
    out = [f"{g} {_f(v['median'][0], '+.2f')}" for g, v in items if v.get("median") and v["median"][0] is not None]
    return "・".join(out)


_TOKEN = ("トークン(1 トークンになる文字、特殊トークンの書き方 '<|im_end|>'、または #<ID>)。何度でも書ける(複数なら行の平均)")
_TOKEN_MINUS = "引くトークン(何度でも。その行の平均を引く = 足すトークンとの差の向き)"
_RBAR = "r̄(最終層の出力の、正規化の前の rms の中央値)を直接渡す。省くと --contrast の入力の位置 0 で測る"


@gne_command(direction_app, "token", "direction token")
def direction_token(c: Common, holder: dict,
                    token: list[str] = typer.Option(..., "--token", help=_TOKEN),
                    layers: str = typer.Option(..., "--layers", help="方向を書く層(例 22 か 22,25。どの層にも同じ ±β·û を書く)"),
                    delta: float = typer.Option(..., "--delta", help="目標のロジットの上がり Δ(例 32)。β = Δ × r̄ ÷ ((γ⊙u)·û) で長さを決める"),
                    name: str = typer.Option(..., "--name", help="方向の名前(<root>/directions/<model_id>/<名前>.npz)"),
                    minus: Optional[list[str]] = typer.Option(None, "--minus", help=_TOKEN_MINUS),
                    down: bool = typer.Option(False, "--down", help="逆向き(−β·û。そのトークンを出にくくする向き)"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="r̄ を測る入力の対照集合(狙う側と dont_touch の全部の入力の位置 0)。省くと configs/prompts/default.yaml の質問"),
                    rbar: Optional[float] = typer.Option(None, "--rbar", help=_RBAR)):
    """出力層の重み行列の、トークンの行から方向を作る(docs/fish.md §5「トークンの行の方向」)。u = 足すトークンの行の平均 − 引く
    トークンの行の平均、û = u ÷ ‖u‖。層の残差に β·û を足すと、足すトークンのロジットが約 Δ 上がる(後ろの層が変えないときの見積もり)。
    書いた方向は nw のユニット(L:Na+Nb:nw:a1@NAME#KEY&ONE)や L:dir:NAME:1 で使える。入力の振り分け(終了トークンで応答しない・
    マーカーで相づち)の作り方は docs/fish.md §5。どの層・どの Δ にするかは gne direction token-scan で選ぶ。"""
    s = holder["session"] = c.session()
    d = s.direction_token(token, layers=parse_layers(layers), delta=delta, name=name, minus=minus, down=down,
                          contrast=contrast, rbar=rbar)
    lines = [f"{d['path']}(トークン {d['token_text']}" + (f" − {d['minus_text']}" if d["minus"] else "") + f"、層 {d['layers']}"
             + ("、逆向き" if d["down"] else "") + ")",
             f"  Δ {d['delta']:g}、r̄ {d['rbar']:.4f}({d['rbar_from']})、(γ⊙u)·û {d['gdot']:.4f} → β {d['beta']:.3f}"]
    return d, "\n".join(lines), 0


@gne_command(direction_app, "token-scan", "direction token-scan")
def direction_token_scan(c: Common, holder: dict,
                         token: list[str] = typer.Option(..., "--token", help=_TOKEN),
                         contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = そのトークンを出したい入力、dont_touch = 出したくない入力)"),
                         layers: Optional[str] = typer.Option(None, "--layers", help="走査する層(省くと最終層を除く全部)"),
                         minus: Optional[list[str]] = typer.Option(None, "--minus", help=_TOKEN_MINUS),
                         deltas: Optional[str] = typer.Option(None, "--deltas", help="試す Δ(例 2,4,8,16,32,64。既定 2〜256 の 15 段)"),
                         need: float = typer.Option(0.95, "--need", help="狙う側の入力のうち、この割合以上でトークンが 1 位になる最小の Δ を探す"),
                         leaks: str = typer.Option("0.2,0.5", "--leaks", help="dont_touch の入力に足す倍率(必要な Δ の何倍か)"),
                         rbar: Optional[float] = typer.Option(None, "--rbar", help=_RBAR)):
    """層の走査(生成しない)。層ごとに、狙う側の入力の位置 0(応答の最初のトークンを決める位置)にだけ β(Δ)·û を足し、トークンが
    1 位になる最小の Δ を探す。その Δ の 0.2 倍・0.5 倍を dont_touch の入力の位置 0 に足したときの、トークンが 1 位になった数・
    位置 0 の KL・1 位が変わった数も出す(キーが少し開いてしまったときの影響の目安)。入力の手前までを 1 回だけ読み、最後の
    トークンだけを読み直すので速い。"""
    from .tokendir import DELTAS, scan_lines
    s = holder["session"] = c.session()
    ds = [float(x) for x in deltas.split(",")] if deltas else list(DELTAS)
    d = s.direction_token_scan(token, contrast, layers=parse_layers(layers) if layers else None, minus=minus, deltas=ds, need=need,
                               leaks=[float(x) for x in leaks.split(",") if x.strip()], rbar=rbar)
    return d, "\n".join(scan_lines(d) + [f"({d['seconds']:.0f} 秒)"]), 0


@gne_command(direction_app, "key-check", "direction key-check")
def direction_key_check(c: Common, holder: dict,
                        key: str = typer.Option(..., "--key", help="鍵の名前(NAME~j で比較用の鍵 j)"),
                        contrast: Optional[Path] = typer.Option(None, "--contrast", help="確かめる対照集合(作成と同じなら --subset odd が保留集合)。省くと鍵に保存した作成時の例で測る(甘い値)"),
                        subset: str = typer.Option("odd", "--subset", help="使う質問: odd(既定)/ even / all。作成と重なると held_out: false"),
                        layers: Optional[str] = typer.Option(None, "--layers", help="測る層(既定は鍵の全層)"),
                        positions: Optional[str] = typer.Option(None, "--positions", help="書き込みたい位置(既定は鍵を作ったときの値)"),
                        positions_b: Optional[str] = typer.Option(None, "--positions-b", help="書き込みたくない位置(既定は鍵を作ったときの値)"),
                        skip: Optional[int] = typer.Option(None, "--skip", help="返事の先頭から落とすトークン数(既定は鍵を作ったときの値)"),
                        max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="返事を生成するときの長さ(既定は鍵を作ったときの値)"),
                        replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                        replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                        iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                        strict: bool = typer.Option(False, "--strict", help="作成に使った例と重なっていたら測らずにエラー(BAD_ARGS)")):
    """鍵の分離の確認(CHANGE-07 C、生成なしで済む位置なら生成なし)。各位置で鍵の反応の強さ ρ = κᵀx を測り、層ごとに
    書き込みたい位置 対 書き込みたくない位置の AUC(例単位とトークン単位)、key-check の選択性(例ごとの ρ の平均の、
    書き込みたい位置 − 書き込みたくない位置)と比較用の鍵(ラベルをシャッフルして同じ手順で作った鍵)の p95、
    dont_touch の ρ の中央値を出す。作成に使った例と重なると held_out: false(甘い値)。判定の目安: 保留集合で選択性が
    比較用の鍵の p95 を超えること。"""
    s = holder["session"] = c.session()
    d = s.direction_key_check(key, contrast=contrast, subset=subset, layers=parse_layers(layers) if layers else None,
                              positions=positions, positions_b=positions_b, skip=skip, max_tokens=max_tokens,
                              replies_a=replies_a, replies_b=replies_b, iv=_iv_arg(iv), strict=strict,
                              progress=s.progress)
    d.pop("warnings", None)
    src = f"対照集合 {d['contrast']}・subset {d['subset']}" if d["contrast"] else "鍵に保存した作成時の例"
    lines = [f"鍵 {d['key']}(書き込み先 {d['target']}、{src}、mode {d['mode']}、書き込みたい位置 {d['positions']}・"
             f"書き込みたくない位置 {d['positions_b']}、{d['seconds']:.1f} 秒)"]
    ov = d["overlap"]
    if d["held_out"]:
        lines.append(f"保留集合: はい(作成に使っていない例 {ov['n_checked']} 個)")
    else:
        why = ([f"同じ対照集合で subset が重なる(作成 {ov.get('built_subset')}・確認 {ov.get('subset')})"] if ov.get("subset_overlap") else []) \
            + ([f"作成と同じ (system, 質問) が {ov['hash_overlap']} 個"] if ov.get("hash_overlap") else [])
        lines.append("保留集合: いいえ(" + "、".join(why or ["作成に使った例"]) + ")。AUC・選択性は甘い値です")
    dts = d.get("dont_touch_start") or {}
    has_dt = any(g.startswith("dt:") for g in d.get("counts") or {})
    if dts.get("on"):
        grp = "・".join(f"{g} {n} 位置" for g, n in dts["groups"].items())
        lines.append(f"dont_touch の返事を書き始める直前の位置: 鍵の作成と同じく測りました({grp or 'なし'}。返事の冒頭の ρ の位置 0 に入ります)")
    elif has_dt and dts.get("recorded") is False:
        lines.append("dont_touch の返事を書き始める直前の位置: 記録の無い古い鍵なので、dont_touch の群の positions に入るときだけ測りました")
    lines.append(f"  {'層':>4} {'AUC':>6} {'AUC(tok)':>8} {'選択性':>7} {'比較用p95':>7} {'比較用AUCp95':>10} {'2分割AUC':>7}  判定")
    for r in d["layers"]:
        pa = (r["pseudo_auc_token"] if r["auc_token"] is not None else r["pseudo_auc"])["p95"]
        mark = {True: "○", False: "×"}.get(r["beats_pseudo"], "—")
        line = (f"  {r['layer']:>4} {_fc(r['auc'], '>6.3f')} {_fc(r['auc_token'], '>8.3f')} {_fc(r['selectivity'], '>7.3f')} "
                f"{_fc(r['pseudo_selectivity']['p95'], '>7.3f')} {_fc(pa, '>10.3f')} {_fc(r['b_split_auc'], '>7.3f')}  {mark}")
        dt = "・".join(f"{g} {_f(v, '+.3f')}" for g, v in (r.get("dont_touch_median") or {}).items())
        if dt:
            line += f"  dont_touch の ρ 中央値 {dt}"
        st = _start_rho_text(r.get("start_rho"))
        if st:
            line += f"  返事の冒頭の ρ {st}"
        if r["layer"] == d["best_layer"]:
            line += "  ← 最良"
        lines.append(line)
    lines.append("  選択性 = key-check の選択性(例ごとの鍵の反応の強さ ρ の平均の、書き込みたい位置 − 書き込みたくない位置)。"
                 "比較用p95・比較用AUCp95 = 比較用の鍵の選択性・AUC の p95(AUC はトークン単位の AUC があればトークン単位)。"
                 "判定 ○ = 選択性が比較用の鍵の p95 を超え、AUC > 0.5。2分割AUC = 書き込みたくない位置を 2 つに分けて作った鍵の"
                 "AUC(参考値)。返事の冒頭の ρ = 書き込みたくない側・dont_touch の、返事を書き始める直前の位置での ρ の中央値"
                 "(0.4 以上で警告。dont_touch のこの位置は、鍵の作成で Q に入れた鍵なら、返事の冒頭が positions の正規表現に"
                 "一致しても測る)")
    ab = d["all_beat_pseudo"]
    lines.append("全層で比較用の鍵を超えた: " + {True: "はい", False: "いいえ"}.get(ab, "判定なし(比較用の鍵か書き込みたくない位置が無い)"))
    lines += [f"注: {t}" for t in d["notes"]]
    if not d["held_out"]:
        lines.append("次: 作成に使っていない例(--subset odd か別の対照集合)で測り直してください")
    elif d["best_layer"] is not None and ab is not False:
        lines.append(f"次: gne steer --unit {d['best_layer']}:{_target_who(d['target'])}:keyed:a1@<方向>#{d['key']} "
                     "-p \"…\" --compare で生成を確かめる(α は raw、1 で観測した A − B の差をそのまま書く)")
    return d, "\n".join(lines), 0


@gne_command(direction_app, "keys", "direction keys")
def direction_keys(c: Common, holder: dict):
    """保存した鍵の一覧(<root>/keys/<model_id>/、CHANGE-07)。層・書き込み先・kn・作成の条件。"""
    s = holder["session"] = c.session()
    ks = s.keys()
    lines = [f"鍵 {len(ks)} 個" + ("" if ks else "(gne direction key --contrast <対照集合> --layers <層> で作ります)")]
    for k in ks:
        if "error" in k:
            lines.append(f"  {k['name']}: 読めません({k['error']})")
            continue
        kn = " ".join(f"L{L}:{v:.2f}" for L, v in k["kn"].items())
        lines.append(f"  {k['name']}  {k['target']}  q_mode {k['q_mode']}  位置 {k['positions']}  subset {k['subset']}  "
                     f"比較用の鍵 {k['n_pseudo']}  kn {kn}")
    return {"keys": ks}, "\n".join(lines), 0


@gne_command(direction_app, "key-experts", "direction key-experts")
def direction_key_experts(c: Common, holder: dict,
                          contrast: Path = typer.Option(..., "--contrast", help="対照集合 YAML(鍵を作るときと同じもの。例 configs/contrast/zundamon_endings.yaml)"),
                          layers: str = typer.Option(..., "--layers", help="調べる MoE の層(必須。例 6,12,18 / 10-16)"),
                          positions: Optional[str] = typer.Option(None, "--positions", help=_KEY_POS),
                          positions_b: Optional[str] = typer.Option(None, "--positions-b", help=_KEY_POS_B),
                          skip: Optional[int] = typer.Option(None, "--skip", help="返事の先頭から落とすトークン数(既定は対照集合の skip、無ければ 0)"),
                          max_tokens: int = typer.Option(96, "--max-tokens", help="返事を生成するときの長さ"),
                          subset: str = typer.Option("even", "--subset", help="使う質問: even(既定。鍵の作成と同じ)/ odd / all"),
                          replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                          replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                          iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                          top: int = typer.Option(8, "--top", help="層ごとに出す専門家の数(書き込みたい位置で選ばれた割合の大きい順)")):
    """expert:e の鍵(gne direction key --target expert:e)の専門家を選ぶ材料(CHANGE-07 MoE)。鍵と同じ対照集合・位置・返事で、
    書き込みたい位置・書き込みたくない位置で各専門家が選ばれた割合(rate_a・rate_b、例ごとの割合の平均)と、選ばれたときの
    ルーターの重みの平均(weight_a、鍵の gate_a の見込み)を層ごとに出す。専門家の鍵は書き込みたい位置で専門家 e が選ばれた
    行だけでできるので、rate_a の
    大きい専門家ほど行が多く(rows_a)、鍵が例の本文を拾いにくい。MoE でない層は BAD_RECIPE。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "--layers に層を指定してください(all は使えません)", "例 --layers 6,12,18")
    s = holder["session"] = c.session()
    d = s.direction_key_experts(contrast, layers=Ls, positions=positions, positions_b=positions_b, skip=skip,
                                max_tokens=max_tokens, subset=subset, replies_a=replies_a, replies_b=replies_b,
                                iv=_iv_arg(iv), top=top, progress=s.progress)
    lines = [f"専門家の選ばれ方(対照集合 {d['contrast']}、mode {d['mode']}、書き込みたい位置 {d['positions']}・"
             f"書き込みたくない位置 {d['positions_b']}、"
             f"subset {d['subset']}{_replies_text(d.get('replies'))}、{d['seconds']:.1f} 秒)"]
    for lay in d["layers"]:
        lines.append(f"  L{lay['layer']}({lay['n_expert']} 専門家から {lay['n_used']}、書き込みたい位置 {lay['positions_a']} 個・"
                     f"書き込みたくない位置 {lay['positions_b']} 個、どれも同じだけ選ばれるなら {lay['base_rate']:.2f})")
        lines.append(f"    {'専門家':>6} {'rate_a':>6} {'rate_b':>6} {'差':>6} {'lift':>6} {'重み':>6} {'rows_a見込み':>9}")
        for r in lay["top"]:
            dt = "・".join(f"{g} {v:.2f}" for g, v in (r.get("rate_dt") or {}).items())
            lines.append(f"    {'E' + str(r['expert']):>6} {r['rate_a']:>6.2f} {r['rate_b']:>6.2f} {r['diff']:>+6.2f} "
                         f"{_fc(r['lift'], '>6.2f')} {_fc(r['weight_a'], '>6.3f')} {r['rows_a']:>9.1f}"
                         + (f"  dont_touch {dt}" if dt else ""))
    lines += [f"注: {t}" for t in d["notes"]]
    best = [(lay["layer"], lay["top"][0]["expert"]) for lay in d["layers"] if lay["top"]]
    if best:
        L, e = best[0]
        lines.append(f"次: gne direction key --contrast {contrast} --layers {L} --target expert:{e}(rate_a が大きく rate_b が"
                     "小さい専門家ほど、書き込みたい位置の行が多く鍵が状態を拾いやすい)")
    return d, "\n".join(lines), 0


@gne_command(direction_app, "key-from-behave", "direction key-from-behave")
def direction_key_from_behave(c: Common, holder: dict,
                              behave: str = typer.Option(..., "--behave", help="gne behave の結果の名前(<root>/behave/<model_id>/<名前>.json)かパス。CHiPS のレシピを当てて A 側の質問に答えさせたもの"),
                              recipe: str = typer.Option(..., "--recipe", help="CHiPS のレシピ(保存したレシピの名前かパス)。鍵はこれを当てた状態で作るので、出力の keyed.iv に入れる"),
                              direction: Optional[str] = typer.Option(None, "--direction", help="CHiPS の方向の名前(出力の keyed.direction)。--contrast を省くと、この方向を作った対照集合を使う"),
                              contrast: Optional[str] = typer.Option(None, "--contrast", help="CHiPS の方向の対照集合(パスか configs/contrast/ の名前)。B 側の質問・validate.match・A 側の質問を取る。--direction を省くと方向の名前はこの name"),
                              label: Optional[list[str]] = typer.Option(None, "--label", help="「残った」とみなす読み手の判定のラベル(例 --label P。複数可)。省くと正規表現で判定する"),
                              match: Optional[str] = typer.Option(None, "--match", help="「残った」とみなす正規表現(大文字小文字を区別)。省くと behave の結果の --match、無ければ対照集合の validate.match(大文字小文字を無視)"),
                              min_rate: float = typer.Option(1.0, "--min-rate", help="振る舞いが出た種の割合がこれ以上の質問を入れる(既定 1.0 = 全部の種。A 側には振る舞いが確実に出る質問だけを入れる)"),
                              positions: Optional[str] = typer.Option(None, "--positions", help="書き込みたい位置 before:<正規表現>(既定は before:<validate.match>。大文字と小文字のある文字を含めば (?i) を付ける)。一致が広すぎると警告するので、振る舞いの書き始めに当たる正規表現を渡す"),
                              name: Optional[str] = typer.Option(None, "--name", help="出力の名前(既定 <behave の名前>_keyed)。鍵の名前の既定にもなる"),
                              out: Optional[Path] = typer.Option(None, "--out", "-o", help="書き出す JSON のパス(既定 <root>/keyed/<名前>.json。鍵のタブのひな形に出る)"),
                              replies: bool = typer.Option(True, "--replies/--no-replies", help="抜き出した質問の behave の返事を出力の replies に入れる(既定。鍵の作成は返事を作らずにそれを読む)。--no-replies なら鍵の作成で返事を作る"),
                              prompts: Optional[Path] = typer.Option(None, "--prompts", help="behave に渡した質問集(質問の記録が無い古い behave の結果のときだけ)"),
                              strict: bool = typer.Option(False, "--strict", help="behave の結果が、そのレシピを当てて A 側の質問に答えたものでなければエラー(既定は警告)")):
    """CHiPS のレシピを当てても消したい振る舞いが残った A 側の質問だけを集めて、keyed(鍵つきの書き込み)の対照集合の JSON を作る
    (モデルは動かさない)。user_prompts = 抜き出した質問、dont_touch の ordinary = CHiPS の対照集合の B 側の質問、
    keyed = {direction: CHiPS の方向, alpha: -1, iv: CHiPS のレシピ}。次に鍵のタブか gne direction key --contrast <出力> で鍵を作る。"""
    s = holder["session"] = c.session()
    d = s.direction_key_from_behave(behave, recipe=recipe, direction=direction, contrast=contrast, labels=label or None,
                                    match=match, min_rate=min_rate, positions=positions, name=name, out=out, replies=replies,
                                    prompts=prompts, strict=strict)
    d.pop("warnings", None)                        # 警告はエンベロープの warnings に入っている
    j = d["judge"]
    how = (f"読み手のラベル {', '.join(j['labels'])}" if j["method"] == "label"
           else f"正規表現 {j['match']}" + ("(大文字小文字を無視)" if j["ignore_case"] else "")
           + {"behave": "(behave の --match)", "validate": "(対照集合の validate.match)", "match": ""}[j["source"]])
    rate = "全部の種" if j["min_rate"] >= 1 else f"種の {j['min_rate']:g} 以上"
    lines = [(f"{d['path']}(" if d["path"] else "書き出していません(") + f"behave {d['behave']}・{d['n_prompts']} 問・種 {d['n_seeds']} 個、"
             f"レシピ {d['recipe']}、方向 {d['direction']}、対照集合 {d['contrast']})",
             f"  残った質問: {len(d['extracted'])} 問({how} が{rate}で出たもの。一部の種だけ {d['n_partial']} 問、出なかった {d['n_none']} 問)",
             f"  書き込みたい位置: {d['positions']}" + ("(validate.match から)" if d["positions_source"] == "validate" else ""),
             ]
    ps = d["position_share"]
    if ps["share"] is not None:
        lines.append(f"  一致の広さ: 返事のトークンの約 {ps['share'] * 100:.1f}% で一致の始まり(一致 {ps['starts']}・トークン {ps['tokens']:g}、"
                     f"{ps['threshold'] * 100:.0f}% 以上は広すぎる)" + ("  ← 広すぎる" if ps["broad"] else ""))
    h = d["halves"]
    if d["extracted"]:
        lines.append(f"  書き込みたい位置の見込み: 鍵の作成(偶数番目){h['even']['examples']} 例・{h['even']['positions']} 位置、"
                     f"key-check(奇数番目){h['odd']['examples']} 例・{h['odd']['positions']} 位置、一致の無い質問 {d['no_match']} 問"
                     + ("" if d["replies"] else "(返事を入れないので、鍵の作成では作り直した返事で変わります)"))
    lines.append(f"  dont_touch の ordinary: B 側の質問 {d['ordinary']['n']} 問" + (f"(user_prompts と同じ {d['ordinary']['removed']} 問を外した)"
                                                                                if d["ordinary"]["removed"] else ""))
    for r in d["extracted"][:12]:
        lines.append(f"    {r['i']:>3} {r['rate']:.2f} 一致 {r['starts']:>2}  {r['question']}" + ("  (繰り返し)" if r["loop"] else ""))
    if len(d["extracted"]) > 12:
        lines.append(f"    … ほか {len(d['extracted']) - 12} 問")
    lines += [f"注: {t}" for t in d["notes"]]
    if d["path"]:
        lines.append(f"次: gne direction key --contrast {d['path']} --layers <層> --iv {d['iv']}"
                     "(鍵のタブならひな形から選んで「方向から key-check まで」。方向は keyed.direction のものを使い回す)")
    return d, "\n".join(lines), 0 if d["path"] else 1


@gne_command(direction_app, "key-verify", "direction key-verify")
def direction_key_verify(c: Common, holder: dict,
                         layer: int = typer.Option(..., "--layer", help="層 L"),
                         key: str = typer.Option(..., "--key", help="鍵の名前"),
                         direction: str = typer.Option(..., "--direction", help="書く向きの方向の名前(先頭の - は α の符号に畳む)"),
                         alphas: str = typer.Option("1,2", "--alphas", help="確かめる α(カンマ区切り)"),
                         target: str = typer.Option("ffn", "--target", help="書き込み先(鍵の書き込み先と同じ): ffn / attn / shared(MoE の層の shared expert の ffn_down_shexp)/ expert:e(ffn_down_exps の専門家 e。例 expert:31)"),
                         direction_layer: str = typer.Option("own", "--direction-layer", help="own(その層の方向)/ base(基準層の方向)"),
                         text: Optional[list[str]] = typer.Option(None, "--text", help="流す文(既定は語尾の違う日本語と英語の 2 文)。複数可。expert:e では専門家 e が選ばれる文(鍵の書き込みたい位置を含む文など)を渡す")):
    """V30(CHANGE-07): keyed の LoRA が式どおり ΔW x = α (κᵀx) d を書くか。無介入で重み行列の入力 x と出力を捕捉し、
    LoRA を当てた出力の差と比べる(|κᵀx| の大きいトークンで相対誤差の中央値 < 3%、鍵の作成に使った書き込みたくない側の例で
    漏れ < 0.1)。
    shared はゲートを掛ける前の ffn_shexp、expert:e はルーターの重みを掛ける前の ffn_moe_down の、専門家 e が選ばれた枠で測り、
    ほかの専門家の枠の差(0 のはず)と、LoRA で選ばれる専門家が変わったトークンの数(0 のはず)も確かめる。"""
    from .keyed import parse_target
    kind, expert = parse_target(target)
    s = holder["session"] = c.session()
    d = s.check_keyed(layer, key=key, direction=direction, alphas=_floats(alphas, "--alphas"), kind=kind, expert=expert,
                      direction_layer=direction_layer, texts=text or None)
    lines = [f"L{layer} {d['tensor']}(鍵 {d['key']}、方向 {d['direction']}、‖d‖={d['d_norm']:.3g}、kn {d['kn']:.3f}"
             + ("、post-norm の補正あり(一次近似)" if d.get("post_norm") else "")
             + (f"、gate_a {d['gate']:.3g} で B を割った" if d.get("gate") is not None else "")
             + (f"、residual_scale {d['res_scale']:g} で B を割った" if d.get("res_scale") is not None else "") + ")"]
    for r in d["rows"]:
        lines.append(f"  α {r['alpha']:+g}: 相対誤差の中央値 {_f(r['rel_err_median'], '.2e')}(|κᵀx| の上位 {r['n_big']}/{r['n_tokens']} "
                     f"{'枠' if kind == 'expert' else 'トークン'})、cos {_f(r['cos_median'], '.4f')}、書き込みたくない側への漏れ {_f(r['leak_b'], '.3g')}"
                     + (f"、ほかの専門家の枠の差 {r['other_max']:.2g}、選ばれ方の変化 {r['selection_changed']} トークン"
                        if "other_max" in r else "") + f"  {'○' if r['ok'] else '×'}")
    if d.get("note"):
        lines.append(f"注: {d['note']}")
    if d.get("compared") == "after_norm":
        lines.append("出力のあとに正規化がある層なので、残差に足された値(" + d["out_name"] + ")の差を、正規化を通した予測と比べました"
                     "(合格は相対誤差 < 5%)。一次の見込みとの差: "
                     + "、".join(f"α {r['alpha']:+g} {_f(r.get('first_order_rel_err_median'), '.2f')}" for r in d["rows"]))
        return d, "\n".join(lines + [f"V30 {'合格' if d['v30'] else '不合格'}(正規化の後)"]), 0 if d["v30"] else 1
    lines.append(f"V30 {'合格' if d['v30'] else '不合格'}(相対誤差 < 3%"
                 + ("、書き込みたくない側への漏れ < 0.1" if d["judged_leak"] else "、書き込みたくない側への漏れは判定なし")
                 + ("、ほかの専門家の枠の差 < 1e-3、選ばれ方の変化 0" if kind == "expert" else "") + ")")
    return d, "\n".join(lines), 0 if d["v30"] else 1


def _kc_e(e: dict | None, w: int = 13) -> str:
    """key-causal の効き目の列: 平均±95% の幅(無ければ —)。"""
    if not e:
        return format("—", f">{w}")
    ci = e.get("ci")
    return format(f"{e['mean']:+.3f}" + (f"±{ci:.3f}" if ci is not None else ""), f">{w}")


def _kc_range(r: dict | None, w: int = 15) -> str:
    return format("—", f">{w}") if not r else format(f"{r['min']:+.3f}〜{r['max']:+.3f}", f">{w}")


KC_SORTS = ("place", "effect", "ratio", "side")


def _kc_eff_short(e: dict | None, mark, w: int = 9) -> str:
    """1 か所 1 行の表の効き目の欄: 平均(印が付けば ★)。"""
    if not e:
        return format("—", f">{w}")
    return format(f"{e['mean']:+.2f}" + ("★" if mark else ""), f">{w}")


def kc_ratio_alpha(d: dict, ratio_alpha: float | None = None) -> float:
    """「確率の下がり方 ÷ 副作用」と副作用を出す α(既定は |α| が最大のもの)。"""
    alphas = [float(a) for a in d["alphas"]]
    if ratio_alpha is None:
        return max(alphas, key=abs)
    for a in alphas:
        if abs(a - float(ratio_alpha)) < 1e-9:
            return a
    raise GneError("BAD_ARGS", f"--ratio-alpha {ratio_alpha:g} は測った α({', '.join(f'{a:g}' for a in alphas)})のどれかです")


def kc_sorted(cands: list[dict], sort: str, a: float) -> list[dict]:
    """1 か所 1 行の候補の並べ替え: place(書き込み先・層の順)/ effect(α での確率の下がり方の大きい順)/ ratio(下がり方 ÷ 副作用の
    大きい順)/ side(副作用の小さい順)。値の無い候補は後ろ。"""
    if sort not in KC_SORTS:
        raise GneError("BAD_ARGS", f"--sort は {' / '.join(KC_SORTS)} です({sort!r})")
    key = f"{a:g}"
    if sort == "place":
        return list(cands)

    def val(c):
        b = (c.get("by_alpha") or {}).get(key) or {}
        e = b.get("reply") or b.get("probe")
        if sort == "effect":
            return None if not e else e["mean"]
        if sort == "ratio":
            return None if b.get("ratio") is None else -b["ratio"]
        sb = b.get("side_b")
        return None if not sb else -sb["mean"]
    return sorted(cands, key=lambda c: (val(c) is None, val(c) if val(c) is not None else 0.0))


def key_causal_lines(d: dict, *, only_marked: bool = False, ratio_alpha: float | None = None, sort: str = "place") -> list[str]:
    """第 1 段(key-causal)の結果の表(CLI と MCP の説明用)。1 か所(書き込み先 × 層)につき 1 行で、強さ(α)ごとの確率の下がり方と
    印、全部の強さで印が付いたか、ratio_alpha での「確率の下がり方 ÷ 副作用」と副作用を並べる。"""
    from .keyed_causal import with_candidates
    d = with_candidates(d)
    has_reply = d["measure"]["regex"] is not None
    has_probe = any(r.get("probe") for r in d["rows"])
    alphas = [float(a) for a in d["alphas"]]
    ra = kc_ratio_alpha(d, ratio_alpha)
    iv = d.get("iv_spec")
    lines = [f"効く場所のふるい分け(生成なし。対照集合 {d['contrast']}、方向 {d['direction']}、"
             + (f"介入 {iv if isinstance(iv, str) else ' '.join(iv)}、" if iv else "介入なし、")
             + f"書き込み先 {','.join(d['targets'])}、候補 {d['n_candidates']} か所、強さ(α){','.join(f'{a:g}' for a in alphas)}、"
             f"候補ごとの比較用の鍵 {d['pseudo']} 本、{d['seconds']:.1f} 秒)",
             f"注: {d['notes'][0]}"]
    c = d.get("counts") or {}
    ca = c.get("a") or {}
    if has_reply:
        src = "positions の正規表現" if d["measure"]["source"] == "positions" else "--measure-match"
        lines.append(f"確率の下がり方(効き目、返事): 作成に使っていない {ca.get('examples', 0)} 問のうち、{d['measure']['regex']}({src})に"
                     f"一致した {ca.get('matched', 0)} 問の返事で、一致した文字の対数確率の変化(負 = 振る舞いが出にくくなる)")
    if has_probe:
        pc = c.get("probe") or {}
        lines.append(f"効き目(probe): {pc.get('a', 0)} 行で、log p(振る舞いの答え) − log p(望む答え) の変化(負 = 望む答えに寄る)")
    for a, mk in d["marks"].items():
        for m, v in mk.items():
            pl = d["pool"][a][m]
            lines.append(f"α {a}({'返事' if m == 'reply' else 'probe'}): 印 {v['marked']} / 候補 {v['candidates']}"
                         f"(偶然でも {v['candidates']} × {d['chance'] * 100:.0f}% = {v['expected']:g} 個は印が付く)、"
                         f"比較用の鍵の 5% 点 {pl['p5']:+.3f}({pl['n']} 本)")
    head = f"  {'書込':>4} {'層':>3} |"
    if has_reply:
        head += "".join(f" {'α ' + format(a, 'g'):>9}" for a in alphas) + f" {'全部有意':>4} |"
    if has_probe:
        head += "".join(f" {'probe ' + format(a, 'g'):>9}" for a in alphas) + f" {'全部有意':>4} |"
    head += f" {'下がり方÷副作用':>8} {'副作用':>7} {'dt最小':>7} | {'kc余裕':>7} {'比例':>6}  (右の 4 列は α {ra:g})"
    lines.append(head)
    key = f"{ra:g}"
    for cd in kc_sorted(d["candidates"], sort, ra):
        ba = cd["by_alpha"]
        marked = any(b.get("mark") or b.get("probe_mark") for b in ba.values())
        if only_marked and not marked:
            continue
        ln = f"  {_target_who(cd['target']):>4} {cd['layer']:>3} |"
        if has_reply:
            ln += "".join(" " + _kc_eff_short((ba.get(f"{a:g}") or {}).get("reply"), (ba.get(f"{a:g}") or {}).get("mark")) for a in alphas)
            ln += f" {('○' if cd.get('all_marked') else ''):>4} |"
        if has_probe:
            ln += "".join(" " + _kc_eff_short((ba.get(f"{a:g}") or {}).get("probe"), (ba.get(f"{a:g}") or {}).get("probe_mark")) for a in alphas)
            ln += f" {('○' if cd.get('all_marked_probe') else ''):>4} |"
        b = ba.get(key) or {}
        lin = cd.get("linear") or {}
        lr = lin.get("ratio")
        lin_s = "向き×" if lin and not lin.get("consistent") else (f"×{lr:.2f}" if lr is not None else "—")
        ln += (f" {_fc(b.get('ratio'), '>8.1f')} {_fc((b.get('side_b') or {}).get('mean'), '>+7.3f')} {_fc(b.get('dt_min'), '>+7.3f')} |"
               f" {_fc((cd.get('key_check') or {}).get('margin'), '>+7.3f')} {lin_s:>6}")
        lines.append(ln)
    floor = d.get("ratio_floor") or 0.01
    lines.append("  α ごとの列 = 確率の下がり方(keyed を当てたときの、振る舞いの部分の対数確率の変化。iv だけの状態との差の例ごとの平均。"
                 "負 = 下がった)。★ = その強さで有意(全部の候補の比較用の鍵の 5% 点より大きく下がった)。比較用の鍵 = 書き込みたい場面と"
                 "書き込みたくない場面のラベルをでたらめに入れ替えて、同じ手順で作った鍵(偶然でどれくらい変わるかの基準)。"
                 "全部有意 = どの強さでも ★。副作用 = 書き込みたくない位置の返事の 1 トークンあたりの対数確率の変化(負 = 下がった)。"
                 f"下がり方÷副作用 = (−確率の下がり方)÷(−副作用)。副作用が {floor:g} より小さいとき(上がったときも)は {floor:g} で割り、"
                 "確率が下がっていなければ —。大きいほど、書き込みたくない場面を変えずに振る舞いを下げる。dt最小 = dont_touch の群の返事の"
                 "1 トークンあたりの変化のうち最も下がった群。kc余裕 = key-check の選択性 − 比較用の鍵の p95(参考)。比例 = 最大の |α| での"
                 "効き目 ÷ 最小の |α| での効き目を |α| の比で割った値(1 = 比例、向き× = 強さで符号がそろわない、— = 最小の |α| での効き目が"
                 "95% の幅の中)")
    lines.append("  選び方の目安: 確率の下がり方・副作用・全部の強さで有意か、の 3 つを並べて自分で選ぶ。確率の下がり方だけで選ぶと、返事を"
                 "繰り返しに落として確率を下げている候補を拾うことがある(副作用も比較用の鍵並みに大きい)。--sort ratio / effect / side で並べ替えられる")
    for x in d.get("dropped") or []:
        lines.append(f"  {x['target']} L{x['layer']}: 外しました({x['error']})")
    lines += [f"注: {t}" for t in d["notes"][1:]]
    marked = [r for r in d["rows"] if r.get("mark") or r.get("probe_mark")]
    pick = marked[0]["unit"] if marked else (d["rows"][0]["unit"] if d["rows"] else "<ユニット>")
    lines.append(f"次: gne direction key-causal-verify --from {d['name']} --unit {pick}(選んだ候補を生成で確かめる。--unit は複数可。"
                 "複数の層をまとめて 1 つの候補にするなら --combo \"<ユニット>,<ユニット>\")")
    return lines


@gne_command(direction_app, "key-causal", "direction key-causal")
def direction_key_causal(c: Common, holder: dict,
                         contrast: Path = typer.Option(..., "--contrast", help="鍵の対照集合(YAML か JSON。configs/keyed/ のひな形や gne direction key-from-behave の JSON)"),
                         layers: Optional[str] = typer.Option(None, "--layers", help="候補の層(既定は全層。例 4-20 / 8,14,20。最終層と MTP の層は除く)"),
                         target: str = typer.Option("ffn,attn", "--target", help="書き込み先(カンマ区切り): ffn / attn / shared / expert:e。既定 ffn,attn(書けない書き込み先は外す)"),
                         alphas: Optional[str] = typer.Option(None, "--alphas", help="α の段(例 --alphas=-1,-2,-4)。既定は 1,2,4 に対照集合の keyed.alpha の符号を掛けたもの"),
                         pseudo: int = typer.Option(3, "--pseudo", help="候補ごとに測る比較用の鍵(ラベルをシャッフルして作った鍵)の本数"),
                         iv: Optional[list[str]] = typer.Option(None, "--iv", help="当てておく介入(既定は対照集合の keyed.iv)。" + _KEY_IV),
                         no_iv: bool = typer.Option(False, "--no-iv", help="対照集合の keyed.iv も当てない"),
                         direction: Optional[str] = typer.Option(None, "--direction", help="書き込む方向(既定は対照集合の keyed.direction、無ければ対照集合の name。無ければ作る)"),
                         measure_match: Optional[str] = typer.Option(None, "--measure-match", help="効き目を測る振る舞いの部分の正規表現(既定は positions の before: の正規表現)"),
                         probe: Optional[Path] = typer.Option(None, "--probe", help="選択式の振る舞い向け: 1 行 1 問の JSONL({\"prompt\", \"prefix\": \"Answer:\", \"behavior\": \" B\", \"desired\": \" C\"}、書き込みたくない場面の行は \"group\": \"<群>\")"),
                         max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="返事を作るときの長さ(既定は対照集合の keyed.max_tokens、無ければ 96)"),
                         side_tokens: int = typer.Option(32, "--side-tokens", help="副作用を測る返事のトークンの数(返事の最初から)"),
                         name: Optional[str] = typer.Option(None, "--name", help="結果と鍵の名前(既定 <対照集合の名前>-causal。鍵は <名前>-ffn などで保存)"),
                         only_marked: bool = typer.Option(False, "--only-marked", help="表には印の付いた行だけを出す(結果の JSON には全部入る)"),
                         ratio_alpha: Optional[float] = typer.Option(None, "--ratio-alpha", help="「確率の下がり方 ÷ 副作用」と副作用を出す強さ(既定は |α| が最大のもの)"),
                         sort: str = typer.Option("place", "--sort", help="表の並べ方: place(書き込み先・層の順、既定)/ effect(確率の下がり方の大きい順)/ ratio(下がり方 ÷ 副作用の大きい順)/ side(副作用の小さい順)。--ratio-alpha の強さで"),
                         yes: bool = _YES):
    """keyed の効く場所を探す第 1 段(生成なしのふるい分け)。候補(層 × 書き込み先)ごとに鍵を作り(偶数番目)、作成に使っていない
    奇数番目の返事で、keyed を当てたときに振る舞いの部分の対数確率がどれだけ下がるか、dont_touch の返事がどれだけ変わるかを、
    比較用の鍵と並べて測る。比較用の鍵の 5% 点より下がった候補に印を付け、偶然でも印が付く数(候補の数 × 5%)を並べる。
    生成なしの目安なので、効くかどうかは gne direction key-causal-verify の生成で数える。"""
    s = holder["session"] = c.session()
    _gate(s, "direction_key_causal", {"contrast": str(contrast), "layers": layers, "targets": target, "alphas": alphas,
                                      "pseudo": pseudo, "probe": str(probe) if probe else None, "max_tokens": max_tokens}, yes, None)
    d = s.direction_key_causal(contrast, layers=layers, targets=target, alphas=alphas, pseudo=pseudo, iv=_iv_arg(iv), no_iv=no_iv,
                               direction=direction, measure_match=measure_match, probe=probe, max_tokens=max_tokens,
                               side_tokens=side_tokens, name=name, seed=c.seed, progress=s.progress)
    d.pop("warnings", None)
    if sort not in KC_SORTS:
        raise GneError("BAD_ARGS", f"--sort は {' / '.join(KC_SORTS)} です({sort!r})")
    return d, "\n".join(key_causal_lines(d, only_marked=only_marked, ratio_alpha=ratio_alpha, sort=sort)), 0


def _kcv_count(x: dict | None, key: str = "behavior") -> str:
    if not x:
        return "—"
    v = x.get(key)
    return "—" if v is None else f"{v}/{x['n']}"


def key_causal_verify_lines(d: dict) -> list[str]:
    """第 2 段(key-causal-verify)の結果の表。"""
    j = d["judge"]
    how = (f"読み手のラベル {', '.join(j['labels'])}" if j["method"] == "label" else f"正規表現 {j['match']}")
    dts = "、".join(f"{g} {n} 問" for g, n in d["n_dt"].items())
    lines = [f"生成での確かめ(書き込みたい場面 {d['n_a']} 問(作成に使っていない奇数番目)" + (f"、dont_touch {dts}" if dts else "")
             + f"、返事 {d['max_tokens']} トークン、" + ("greedy" if d["greedy"] else f"温度 {d['temperature']:g}・種 {len(d['seeds'])} 個")
             + f"、{d['seconds']:.1f} 秒)", f"  判定: {how}"]
    b = d["base"]
    lines.append(f"  iv のみ: 振る舞い {_kcv_count(b['a'])}、繰り返し {b['a']['loop']}、空 {b['a']['empty']}、上限 {b['a']['at_limit']}"
                 + ("" if "hits" not in b["a"] else f"、一致の総数 {b['a']['hits']}"))
    for r in d["rows"]:
        k, p = r["a"]["keyed"], r["a"]["pseudo"]
        lines.append(f"  組 {r.get('label') or ''}: {r['unit']}" if r.get("combo") else f"  {r['unit']}")
        lines.append(f"    書き込みたい場面: 振る舞い keyed {_kcv_count(k)} / 比較用の鍵 {_kcv_count(p)}(iv のみ {_kcv_count(b['a'])})"
                     + ("" if "hits" not in k else f"、一致の総数 {k['hits']} / {p['hits']}(iv のみ {b['a']['hits']})")
                     + ("" if k.get("changed") is None else f"、返事が変わった {k['changed']}/{k['n']} / {p['changed']}/{p['n']}"))
        lines.append(f"    繰り返し・空・上限: keyed {k['loop']}・{k['empty']}・{k['at_limit']} / 比較用の鍵 {p['loop']}・{p['empty']}・{p['at_limit']}")
        for g, v in r["dt"].items():
            kk, pp = v["keyed"], v["pseudo"]
            lines.append(f"    dont_touch {g}: 返事が変わった " + ("—" if kk.get("changed") is None else
                                                          f"{kk['changed']}/{kk['n']} / {pp['changed']}/{pp['n']}"
                                                          f"(先頭から同じ部分 {kk['same_prefix'] * 100:.0f}% / {pp['same_prefix'] * 100:.0f}%)")
                         + f"、振る舞い {_kcv_count(kk)} / {_kcv_count(pp)}(iv のみ {_kcv_count(b['dt'].get(g))})"
                         + f"、繰り返し・空・上限 {kk['loop']}・{kk['empty']}・{kk['at_limit']} / {pp['loop']}・{pp['empty']}・{pp['at_limit']}")
    lines += [f"注: {t}" for t in d["notes"]]
    lines.append(f"返事: {d['path']}")
    return lines


@gne_command(direction_app, "key-causal-verify", "direction key-causal-verify")
def direction_key_causal_verify(c: Common, holder: dict,
                                unit: Optional[list[str]] = typer.Option(None, "--unit", help="確かめる候補の keyed のユニット(key-causal の表の行。例 14:ffn:keyed:a-2@方向#鍵。複数可)。1 つずつ別の候補になる"),
                                combo: Optional[list[str]] = typer.Option(None, "--combo", help="複数の層をまとめて 1 つの候補として確かめる組(ユニットをカンマで区切る。例 \"11:attn:keyed:a2,18:attn:keyed:a2,23:attn:keyed:a2\"。強さは行ごとに違ってよい。複数可、--unit と併用可)"),
                                result: Optional[str] = typer.Option(None, "--from", help="第 1 段(gne direction key-causal)の結果の名前。対照集合・介入・方向・鍵・正規表現の既定になる"),
                                contrast: Optional[Path] = typer.Option(None, "--contrast", help="鍵の対照集合(既定は --from の結果のもの)"),
                                iv: Optional[list[str]] = typer.Option(None, "--iv", help="当てておく介入(既定は --from の結果のもの)。" + _KEY_IV),
                                no_iv: bool = typer.Option(False, "--no-iv", help="介入を当てない"),
                                pseudo_index: int = typer.Option(0, "--pseudo-index", help="比べる比較用の鍵の番号(NAME~j の j)"),
                                match: Optional[str] = typer.Option(None, "--match", help="振る舞いを数える正規表現(既定は第 1 段で測った正規表現、無ければ対照集合の validate.match)"),
                                judge: Optional[str] = typer.Option(None, "--judge", help="読み手の判定の文面({q} に質問、{a} に返事。gne behave と同じ)"),
                                labels: str = typer.Option("R,P,C", "--labels", help="判定のラベル(gne behave と同じ)"),
                                label: Optional[list[str]] = typer.Option(None, "--label", help="振る舞いとみなすラベル(--judge のとき。例 --label P)"),
                                max_tokens: int = typer.Option(256, "--max-tokens", help="返事の長さ"),
                                temperature: float = typer.Option(0.0, "--temperature", help="温度(0 = greedy)"),
                                seeds: Optional[str] = typer.Option(None, "--seeds", help="種(カンマ区切り。温度があるとき)"),
                                no_dont_touch: bool = typer.Option(False, "--no-dont-touch", help="dont_touch の質問は答えさせない"),
                                name: Optional[str] = typer.Option(None, "--name", help="結果の名前(既定は --from の名前。<名前>.verify.json に返事も保存)"),
                                yes: bool = _YES):
    """keyed の効く場所を探す第 2 段(生成での確かめ)。選んだ候補と、それぞれの比較用の鍵 1 本で、作成に使っていない質問
    (と dont_touch の質問)に gne behave と同じ生成をさせ、振る舞いが出た数を介入(iv)だけのときと比べる。dont_touch では
    返事が変わった数、どれも繰り返し・空の返事・上限で切れた数を出す。--combo の組は、複数のユニットを一緒に当てて 1 つの候補に
    し、比較用の鍵も組の各ユニットを同じ番号の比較用の鍵に替えた組にする。"""
    if not unit and not combo:
        raise GneError("BAD_ARGS", "--unit か --combo で確かめる候補を渡してください")
    s = holder["session"] = c.session()
    sd = [int(x) for x in seeds.split(",") if x.strip()] if seeds else None
    _gate(s, "direction_key_causal_verify", {"units": list(unit or []), "combos": list(combo or []), "result": result,
                                             "contrast": str(contrast) if contrast else None,
                                             "max_tokens": max_tokens, "seeds": sd, "judge": judge}, yes, None)
    d = s.direction_key_causal_verify(list(unit or []), result=result, contrast=contrast, iv=_iv_arg(iv), no_iv=no_iv,
                                      pseudo_index=pseudo_index, match=match, judge=judge, labels=labels, label=label or None,
                                      max_tokens=max_tokens, temperature=temperature, seeds=sd, dont_touch=not no_dont_touch,
                                      name=name, combos=list(combo or []) or None, progress=s.progress)
    d.pop("warnings", None)
    return d, "\n".join(key_causal_verify_lines(d)), 0


@gne_command(heads_app, "causal", "heads causal")
def heads_causal(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向の名前"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                 mode: str = typer.Option("ablate", "--mode", help="ablate(出力を 0 にして下がり方を測る、最初の候補出し)/ marginal(いまの組から s を上げたときの効率 η、配り直し用)。両者の順位は一致しない"),
                 layers: str = typer.Option("auto", "--layers", help="auto(層単位で止めて、下がる層を --top-layers 個)/ all / 10-16 / 1,5,9-12"),
                 candidates: Optional[str] = typer.Option(None, "--candidates", help="all / contrib:N(直接の寄与の上位 N)/ L:Hh,…(明示)"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="射影の値を測る層(既定は基準層と後段 2 層)。loop で、同じ層を 2 回実行するモデルの 1 回目の出口・2 回目の出口・最後の層の 1 つ前"),
                 primary: Optional[int] = typer.Option(None, "--primary", help="causal / contrib / ratio を出す層(既定は基準層)"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="選ぶのに使う層(--score-layers のどれか)。この層での下がり方で層とヘッドの順位をつけ、この層より前のヘッドを候補にする"),
                 base_recipe: Optional[Path] = typer.Option(None, "--base-recipe", help="marginal: いまの組のレシピ"),
                 base_unit: Optional[list[str]] = typer.Option(None, "--base-unit", help="marginal: いまの組(L:Hh:sS@NAME、複数可)"),
                 delta_s: float = typer.Option(3.0, "--delta-s", help="marginal: s を上げる量"),
                 hard: int = typer.Option(16, "--hard", help="marginal: 効きにくい例の数"),
                 hard_subset: Optional[str] = typer.Option(None, "--hard-subset", help="marginal: 保存した効きにくい例(名前かパス)"),
                 b_side_max: Optional[float] = typer.Option(None, "--b-side-max", help="B 側の射影の値の変化の絶対値がこれを超えるヘッドに除外の印"),
                 top_layers: int = typer.Option(4, "--top-layers", help="--layers auto で 1 個ずつ測る層の数"),
                 positions: str = typer.Option("last", "--positions"), subset: str = typer.Option("all", "--subset"),
                 b_examples: int = typer.Option(16, "--b-examples", help="B 側への影響を測る例の数(0 で全部)"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は方向の名前)"),
                 direction_layer: str = typer.Option("own", "--direction-layer", help="marginal の射影の方向: own(ヘッドの層)/ base(基準層)"),
                 sort: str = typer.Option("auto", "--sort", help="表の並び: auto(ablate は causal_max、marginal は eta)/ causal / contrib / ratio / eta"),
                 show: int = typer.Option(30, "--show"),
                 max_examples: Optional[int] = typer.Option(None, "--max-examples", help="止めて測る質問の数(等間隔に間引く。既定は全部)"),
                 include_score_layers: bool = typer.Option(False, "--include-score-layers", help="射影の値を測る層とそれより後のヘッドも候補にする(既定は外す。測る量を直接動かすだけで、振る舞いは変わりにくい)"),
                 visits: Optional[str] = typer.Option(None, "--visits", help="同じ層を 2 回実行するモデル: ヘッドを止める回。first(1 回目だけ)/ second(2 回目だけ)/ both(両方)。first・second は 2 回目の層に別の名前がある llama.cpp が要る。3 通りを並べるのは gne heads visits")):
    """因果スクリーニング(CHANGE-06 C): ヘッドを止めた(ablate)/ 強めた(marginal)ときの、生成なしの射影の値の下がり方。
    各行に直接の寄与 contrib(r̂ᵀW[:, blk]·x の平均)と causal / contrib の比を並べる(1 より大きければ間接の経路、
    小さければ補い合い。射影の値を測る層より後ろのヘッドは contrib が 0 なので causal_max で見る)。
    ablate と marginal は順位が入れ替わる: 最初の候補出しは ablate、配り直しは marginal。"""
    s = holder["session"] = c.session()
    if visits == "all":
        raise GneError("BAD_ARGS", "3 通り(1 回目だけ・2 回目だけ・両方)を並べるのは gne heads visits です",
                       f"gne heads visits --name {name}")
    if visits is not None:
        d = s.heads_causal_visit(name, visits, contrast=contrast, mode=mode, layers=layers, candidates=candidates,
                                 score_layers=s.score_layers_of(score_layers), primary=primary, base_recipe=base_recipe,
                                 base_units=base_unit, delta_s=delta_s, hard=hard, hard_subset=hard_subset, b_side_max=b_side_max,
                                 top_layers=top_layers, positions=positions, subset=subset, b_examples=b_examples, name=out_name,
                                 direction_layer=direction_layer, max_examples=max_examples,
                                 include_score_layers=include_score_layers, select_layer=select_layer)
    else:
        d = None
    d = d or s.heads_causal(name, contrast=contrast, mode=mode, layers=layers, candidates=candidates,
                       score_layers=s.score_layers_of(score_layers), primary=primary, base_recipe=base_recipe, base_units=base_unit,
                       delta_s=delta_s, hard=hard, hard_subset=hard_subset, b_side_max=b_side_max, top_layers=top_layers,
                       positions=positions, subset=subset, b_examples=b_examples, name=out_name,
                       direction_layer=direction_layer, max_examples=max_examples, include_score_layers=include_score_layers,
                       select_layer=select_layer)
    P = d["primary"]
    lines = [f"{d['path']}({d['n_rows']} ヘッド、mode={mode}、測る層 L{','.join(map(str, d['score_layers']))}(主 L{P})、"
             f"{d['seconds']:.0f} 秒)",
             "無介入の射影の値: " + "、".join(f"L{L} A {x['A']:.2f} / B {x['B']:.2f}" for L, x in d["base_scores"].items())]
    if d.get("layers"):
        lines.append("層単位(全ヘッドを止めたときの下がり方): " + " ".join(
            f"L{r['layer']}:{r['causal_max']:+.2f}" for r in sorted(d["layers"], key=lambda r: -r["causal_max"])[:12]))
    rows = d["rows"]
    if sort != "auto":
        rows = sorted(rows, key=lambda r: -(r.get(sort) if r.get(sort) is not None else -1e9))
    lines.append(f"  {'住所':>9} {'種類':>6} " + " ".join(f"{'L' + k:>7}" for k in map(str, d["score_layers"]))
                 + f" {'contrib':>8} {'ratio':>6}" + (f" {'eta':>7}" if mode == "marginal" else "") + f" {'B変化':>7} {'B直交':>7}")
    for r in rows[:show]:
        lines.append(f"  {('L' + str(r['layer']) + ' H' + str(r['head'])):>9} {r['kind']:>6} "
                     + " ".join(f"{r['score_drop'][str(L)]:>+7.2f}" for L in d["score_layers"])
                     + f" {_f(r['contrib'], '+8.3f')} {_f(r['ratio'], '6.2f')}"
                     + (f" {r['eta']:>+7.3f}" if mode == "marginal" else "")
                     + f" {_f(r.get('b_side_delta'), '+7.2f')} {_f(r.get('drift_orth_b'), '7.4f')}"
                     + ("  除外" if r.get("excluded") else "") + ("  (組)" if r.get("in_base") else ""))
    if mode == "marginal" and d.get("spearman_ablate_marginal") is not None:
        lines.append(f"ablate と marginal の順位相関(Spearman、{d['n_compared']} ヘッド): {d['spearman_ablate_marginal']:+.2f}")
    lines.append("次: gne heads allocate --name " + d["direction"] + " --target <A 側の射影の値の目標>")
    return d, "\n".join(lines), 0


def _visits_out(d: dict, show: int):
    """heads causal --visits all の表: ヘッドごとに、1 回目だけ・2 回目だけ・両方で止めたときの、選ぶ層での下がり方。"""
    S = d["select_layer"]
    sp = d["spearman"]
    f = lambda x: "—" if x is None else f"{x:+.2f}"
    lines = [f"{d['path']}({d['n_heads']} ヘッド、層 {','.join(map(str, d['layers']))}(重みを持つ層の番号)、測る層 "
             f"L{','.join(map(str, d['score_layers']))}、選ぶ層 L{S}、{d['seconds']:.0f} 秒)",
             "無介入の射影の値: " + "、".join(f"L{L} A {x['A']:.2f} / B {x['B']:.2f}" for L, x in d["base_scores"].items()),
             f"回の間の順位相関(Spearman、L{S} での下がり方): 1 回目と 2 回目 {f(sp['first_second'])}、"
             f"1 回目と両方 {f(sp['first_both'])}、2 回目と両方 {f(sp['second_both'])}",
             f"  {'ヘッド':>8} " + " ".join(f"{'1回目 L' + str(L):>10}" for L in d["score_layers"]) + " "
             + " ".join(f"{'2回目 L' + str(L):>10}" for L in d["score_layers"]) + " "
             + " ".join(f"{'両方 L' + str(L):>9}" for L in d["score_layers"]) + f" {'両方−和':>8}"]
    for r in d["rows"][:show]:
        lines.append(f"  {r['label']:>8} " + " ".join(f"{r['first']['score_drop'][str(L)]:>+10.2f}" for L in d["score_layers"]) + " "
                     + " ".join(f"{r['second']['score_drop'][str(L)]:>+10.2f}" for L in d["score_layers"]) + " "
                     + " ".join(f"{r['both']['score_drop'][str(L)]:>+9.2f}" for L in d["score_layers"])
                     + f" {r['both_minus_sum']:>+8.2f}")
    lines.append("(両方−和: 両方で止めた下がり方 − 片方ずつの下がり方の和。正なら 2 回で強め合う(両方止めると和より大きく下がる)、"
                 "負なら 2 回が同じ働きを重ねている(和より小さい))")
    return d, "\n".join(lines), 0


def _allocate_note(r: dict, d: dict) -> list[str]:
    """止まった理由の説明。目標に届いた組は黙っている(s_max に当たった組の比の話は、見落とすと結果を読み違える)。"""
    stop, c = r.get("stop"), r.get("capped")
    if stop == "target" or stop is None:
        return []
    if stop == "s_max" and c:
        return [f"      L{c['layer']} H{c['head']} が上限 s={c['s']:g} に当たりました。比を保つ配分なので、他のヘッドも一緒に止まっています。"
                "--method greedy か --s-max を試せます(上限を上げるだけだと、目標が遠いときに壊れる強さまで上がります)"]
    why = {"drift": f"B 側の直交成分のずれが {d.get('drift_max')} を超えるので、その手前で止めました",
           "no_gain": "どのヘッドを上げても射影の値が下がらないので止めました", "s_max": "全部のヘッドが s の上限に当たりました",
           "steps": "上げる回数の上限に達しました"}
    return [f"      {why[stop]}"] if stop in why else []


@gne_command(heads_app, "writers", "heads writers")
def heads_writers(c: Common, holder: dict,
                  name: str = typer.Option(..., "--name", help="方向の名前"),
                  contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                  ref_layer: Optional[int] = typer.Option(None, "--ref-layer", help="寄与を測る方向の層(既定は基準層)"),
                  expert_layers: Optional[str] = typer.Option(None, "--expert-layers", help="専門家ごとにも分ける層(例 36,42-46)"),
                  max_examples: int = typer.Option(64, "--max-examples", help="使う質問の数(等間隔に間引く)"),
                  top: int = typer.Option(12, "--top", help="層ごとに出す専門家の数"),
                  out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は方向の名前)")):
    """方向の差を、層ごとに attention・専門家・共有の専門家の書き込みに分ける。どこを探すかを決めるために使う。"""
    s = holder["session"] = c.session()
    d = s.heads_writers(name, contrast=contrast, ref_layer=ref_layer, expert_layers=parse_layers(expert_layers) if expert_layers else None,
                        max_examples=max_examples, name=out_name, top=top)
    gap = d["gap"] or 1.0
    t = d["totals"]
    lines = [f"{d['path']}(L{d['ref_layer']} の方向、A {d['n']['A']} 問・B {d['n']['B']} 問、{d['positions']}、A−B の差 {d['gap']:.2f}、"
             f"足し合わせの誤差 {d['sum_error'] * 100:.1f}%)",
             f"合計: attention {t['attention'] / gap:+.0%}・専門家 {t['moe'] / gap:+.0%}・共有 {t['shared'] / gap:+.0%}",
             f"{'層':>4} {'種類':<8} {'attention':>10} {'専門家':>8} {'共有':>8}"]
    for r in d["rows"]:
        if max(abs(r["attention"]), abs(r["moe"]), abs(r["shared"])) >= 0.02 * abs(gap):
            lines.append(f"{r['layer']:>4} {r['kind']:<8} {r['attention']:>+10.2f} {r['moe']:>+8.2f} {r['shared']:>+8.2f}")
    for L, rows in d["experts"].items():
        lines.append(f"L{L} の専門家(差の大きい順): " + " ".join(f"E{x['expert']}({x['diff']:+.2f}、A {x['rate_a']:.0%}/B {x['rate_b']:.0%})" for x in rows))
    if d.get("post_norm_layers"):
        lines.append(f"出力のあとに正規化がある層 {len(d['post_norm_layers'])} 個は、残差に足した値(正規化の後)で attention と MLP に分けました"
                     + (f"。そのうち MoE の層 {', '.join(map(str, d['post_norm_moe_unsplit'][:8]))} は、専門家と共有の専門家に分けず「専門家」の欄に入れました"
                        if d.get("post_norm_moe_unsplit") else ""))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "remaining", "heads remaining")
def heads_remaining(c: Common, holder: dict,
                    name: str = typer.Option(..., "--name", help="一括の結果の名前(heads pipeline)か、配分の結果の名前(heads allocate)"),
                    row: str = typer.Option("s1", "--row", help="表の行: s1(s=1 の組)か、部品の数の上限(例 24)"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="質問の文を読む対照集合(既定は一括が使ったもの)"),
                    show_all: bool = typer.Option(False, "--all", help="下がった質問も出す(既定は残った質問だけ)"),
                    top: int = typer.Option(50, "--top", help="出す行の数(--json は全部)")):
    """配分の表の 1 行で、その組を当てても射影の値が目標を超えたまま残った A 側の質問を、値の大きい順に出す(モデルは読み込まない)。"""
    s = holder["session"] = c.session()
    d = s.heads_remaining(name, row, contrast=contrast)
    rows = [r for r in d["rows"] if show_all or r["remains"]]
    lines = [f"{name} の行 {d['row']}: 残った質問 {d['remain']} / {d['n']}(L{d['score_layer']} の射影の値が目標 {d['threshold']:.2f} を超えたまま)",
             f"{'#':>5} {'前':>8} {'後':>8}  質問"]
    for r in rows[:top]:
        base = "—" if r["base"] is None else f"{r['base']:.2f}"
        text = "(質問の文を読めません)" if r["text"] is None else " ".join(r["text"].split())
        lines.append(f"{r['n']:>5} {base:>8} {r['value']:>8.2f}  {text[:100]}{'' if r['remains'] else '  (下がった)'}")
    if len(rows) > top:
        lines.append(f"… あと {len(rows) - top} 行(--top で増やせます)")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "allocate", "heads allocate")
def heads_allocate(c: Common, holder: dict,
                   name: str = typer.Option(..., "--name", help="方向の名前"),
                   contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                   candidates: Optional[str] = typer.Option(None, "--candidates", help="heads causal の結果(名前か .causal.jsonl。既定は方向の名前)"),
                   target: float = typer.Option(..., "--target", help="効きにくい例の射影の値の平均の目標(例 −3。B 側の平均あたりが出発点)"),
                   score_layer: Optional[int] = typer.Option(None, "--score-layer", help="射影の値を測る層(既定は heads causal の最も後ろの層)"),
                   n_heads: str = typer.Option("6,5,4", "--n-heads", help="作る組のヘッド数"),
                   hard: int = typer.Option(16, "--hard", help="効きにくい例の数"),
                   hard_subset: Optional[str] = typer.Option(None, "--hard-subset", help="保存した効きにくい例(名前かパス)"),
                   proportional_to: str = typer.Option("eta", "--proportional-to", help="eta(効率)/ causal(止めたときの効き目)"),
                   from_zero: bool = typer.Option(True, "--from-zero/--add", help="0 から配り直す / いまの s に足す"),
                   b_side_max: Optional[float] = typer.Option(None, "--b-side-max", help="B 側の射影の値を動かすヘッドを除く閾値"),
                   base_recipe: Optional[Path] = typer.Option(None, "--base-recipe", help="いまの組(無ければ ablate の上位から作る)"),
                   delta_s: float = typer.Option(3.0, "--delta-s"), pool: int = typer.Option(30, "--pool", help="効率を測る候補(いまの組 + 効き目の上位 N)"),
                   s_max: Optional[float] = typer.Option(None, "--s-max", help="s の上限(既定 proportional は 30、greedy はなし)"),
                   method: str = typer.Option("proportional", "--method", help="proportional(s ∝ η で全体を上げる)/ greedy(いちばん効くヘッドを 1 本ずつ上げる)"),
                   remain_threshold: float = typer.Option(0.0, "--remain-threshold", help="「残る」とみなす射影の値"),
                   direction_layer: str = typer.Option("own", "--direction-layer"),
                   out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は方向の名前)"),
                   candidate_layers: Optional[str] = typer.Option(None, "--candidate-layers", help="候補のヘッドをこの層に絞る(例 3-44)"),
                   include_score_layers: bool = typer.Option(False, "--include-score-layers", help="射影の値を測る層とそれより後のヘッドも候補にする(既定は外す。測る量を直接動かすだけで、振る舞いは変わりにくい)")):
    """効率ベースの強さ配分(CHANGE-06 D): 効きにくい例を選び、効率 η を測って s ∝ η で配り、全体の大きさを二分探索して、
    ヘッド数を変えた組の比較表を出す。残る件数と B 側のずれが同程度なら、ヘッド数が最小の組を推す。"""
    s = holder["session"] = c.session()
    d = s.heads_allocate(name, contrast=contrast, candidates=candidates, target=target, score_layer=score_layer,
                         n_heads=_ints(n_heads) or [6, 5, 4], hard=hard, hard_subset=hard_subset,
                         proportional_to=proportional_to, from_zero=from_zero, b_side_max=b_side_max,
                         base_recipe=base_recipe, delta_s=delta_s, pool=pool, s_max=s_max, method=method,
                         remain_threshold=remain_threshold, direction_layer=direction_layer, name=out_name,
                         include_score_layers=include_score_layers, candidate_layers=parse_layers(candidate_layers))
    lines = [f"{d['path']}(L{d['score_layer']}、目標 {d['target']:g}、A {d['n_a']} 例・効きにくい例 {d['hard']['n']}、"
             f"無介入 A {d['base_a_mean']:.2f} / B {d['base_b_mean']:.2f}、{d['seconds']:.0f} 秒)",
             f"  {'数':>3} {'最大s':>6} {'残る':>5} {'A最大':>7} {'B直交':>7} {'B変化':>7} {'秒':>5}  組"]
    for r in d["table"]:
        if r.get("skipped"):
            lines.append(f"  {r['n_heads']:>3}  {r['skipped']}")
            continue
        lines.append(f"  {r['n_heads']:>3} {r['s_max']:>6.2f} {r['remain']:>5} {r['a_max']:>7.2f} {r['b_drift_orth']:>7.4f} "
                     f"{r['b_side_delta']:>+7.2f} {r['seconds']:>5.0f}  " + " ".join(r["units"])
                     + ("" if r["reached"] else "  (目標に届かない)") + ("  ← 推す" if r["recommended"] else "") + _mr_mark(r))
        lines += _allocate_note(r, d)
    lines += _initial_lines(d)
    if d["recommended"] is not None:
        rp = next(r["recipe"] for r in d["table"] if r.get("recommended"))
        lines.append(f"レシピ: {rp}。確かめる: gne eval --recipe {rp} --random-controls 16")
    return d, "\n".join(lines), 0


@gne_command(app, "behave")
def behave_cmd(c: Common, holder: dict,
               prompts: Path = typer.Option(..., "--prompts", exists=True, help="質問集(JSON / YAML の、文字列か会話の履歴のリスト。対照集合なら A 側の質問)"),
               recipe: Optional[list[Path]] = typer.Option(None, "--recipe", help="当てるレシピ(複数なら重ねる)"),
               match: Optional[str] = typer.Option(None, "--match", help="返事に一致を数える正規表現"),
               judge: Optional[Path] = typer.Option(None, "--judge", exists=True, help="読み手への文面のファイル({q} に質問、{a} に返事)"),
               labels: str = typer.Option("R,P,C", "--labels", help="読み手の判定の文字(返事の最後に出てきたものを採る)"),
               max_tokens: int = typer.Option(400, "--max-tokens"),
               thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="思考あり / なしで描く(<think> の形のモデル。省くとモデルの既定: チャットテンプレートが既定で思考する形(Qwen3.x・Bonsai 2.5)なら思考あり、それ以外は思考なし)"
                                                       "。思考ありでは </think> の後だけを数える(思考の途中で切れたら空)"),
               reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考の量(チャットテンプレートの reasoning_effort。Bonsai 2.5 は xhigh / medium / low。省くとテンプレートの既定)"),
               reasoning_tokens: Optional[int] = typer.Option(None, "--reasoning-tokens",
                                                              help="思考ありのとき、答えの --max-tokens に足す思考の上限(既定 1024)"),
               temperature: float = typer.Option(0.0, "--temperature", help="0 なら greedy"),
               seeds: Optional[str] = typer.Option(None, "--seeds", help="温度ありのとき、種ごとに 1 回ずつ(1,2,3)"),
               name: str = typer.Option("behave", "--name", help="保存名")):
    """振る舞いを数える: レシピを当てて質問集に答えさせ、正規表現の一致・読み手の判定・空・繰り返し・長さの上限で切れた数を出す。
    返事は <root>/behave/<model_id>/<名前>.json に残し、画面には数だけを出す。長さで結果が変わることがあるので、--max-tokens は十分に取る。"""
    s = holder["session"] = c.session()
    d = s.behave(prompts, recipes=list(recipe or []), match=match, judge=judge.read_text(encoding="utf-8") if judge else None,
                 labels=labels, max_tokens=max_tokens, thinking=thinking, temperature=temperature, seeds=_ints(seeds), name=name,
                 reasoning_effort=reasoning_effort, reasoning_tokens=reasoning_tokens)
    lines = [f"{d['path']}({d['n_prompts']} 問、{d['max_tokens']} トークン"
             + (f"、思考あり(思考の上限 {d.get('reasoning_tokens', 0)}" + (f"、{d['reasoning_effort']}" if d.get("reasoning_effort") else "")
                + ")" if d["thinking"] else "")
             + (f"、温度 {temperature:g}" if temperature > 0 else "、greedy") + ")"]
    for r in d["runs"]:
        c_ = r["counts"]
        lines.append(f"  種 {r['seed']}: " + (f"一致 {c_['match']}・" if "match" in c_ else "")
                     + (" ".join(f"{k} {v}" for k, v in c_["labels"].items()) + "・" if "labels" in c_ else "")
                     + f"空 {c_['empty']}・繰り返し {c_['loop']}・切れた {c_['at_limit']}・平均 {c_['tokens']:g} トークン")
    return d, "\n".join(lines), 0


@app.command("recipe-combine")
def recipe_combine(recipes: list[Path] = typer.Argument(..., exists=True, help="重ねるレシピ(2 つ以上)"),
                   out: Path = typer.Option(..., "--out", "-o", help="書き出すレシピ"),
                   name: Optional[str] = typer.Option(None, "--name", help="レシピの名前(既定は出力のファイル名)")):
    """複数のレシピを 1 つにまとめる。方向の違う CHiPS の組を重ねるときなどに使う(各ユニットは自分の方向を持つ)。"""
    from .steer import Recipe, combine_recipes
    r = combine_recipes([Recipe.load(p) for p in recipes], name=name or out.stem)
    r.save(out)
    dirs = sorted({u.direction for u in r.units if u.mode in ("proj", "keyed") and u.direction})
    keys = sorted({u.key for u in r.units if u.mode == "keyed" and u.key})      # CHANGE-07
    print(f"{out}({len(r.units)} ユニット" + (f"、方向 {', '.join(dirs)}" if dirs else "")
          + (f"、鍵 {', '.join(keys)}" if keys else "") + ")")


@app.command("recipe-add")
def recipe_add(recipe: Path = typer.Option(..., "--recipe", exists=True, help="ユニットを足すレシピ(YAML)"),
               unit: list[str] = typer.Option(..., "--unit", help="足すユニット(--unit を重ねて複数)。例 14:H19:s4@NAME、9:attn:s1@NAME、"
                                                                 "12:N345:s2@NAME、17:E25:N389:s4@NAME(Inkling 2)。@NAME を省くとレシピの既定の方向。"
                                                                 "射影の :sS を省くと強さ 1(始めの値。弱いことが多い)"),
               out: Optional[Path] = typer.Option(None, "--out", "-o", help="書き出すレシピ(既定は --recipe のファイルを書き換える)"),
               replace: bool = typer.Option(False, "--replace", help="同じユニット(同じ部品・同じ方向)がもうあれば、その行の強さを置き換える"
                                                                     "(既定は止める)"),
               name: Optional[str] = typer.Option(None, "--name", help="レシピの名前(既定は元の名前のまま)")):
    """レシピにユニットを 1 つずつ足す(CHiPS の候補の表から、組に入らなかった部品を手で足すときなど)。UI のレシピの欄の
    「ユニットを足す」と CHiPS の結果の「レシピに足す」と同じ。書き方は --unit と同じ。同じ部品でも方向が違えば別のユニット(LoRA は
    方向ごとの行)。モデルは読まないので、書き方・重複・方向の有無だけを確かめる(層・番号の範囲などは当てるときに確かめる)。"""
    from .steer import ADD_NOTE, WEAK_NOTE, GneError, Recipe, add_units, default_proj_strength, parse_unit
    try:
        r = Recipe.load(recipe)
        filled = [default_proj_strength(x) for x in unit]          # 強さを省いた射影のユニットは強さ 1
        us = [parse_unit(x) for x, _ in filled]
        r2, done = add_units(r, us, replace=replace)
    except GneError as e:
        raise typer.BadParameter(e.message + (f"({e.hint})" if e.hint else ""), param_hint="--unit") from e
    dst = out or recipe
    r2 = r2.like(r2.units, name=name or (out.stem if out else r.name))
    try:
        r2.save(dst)
    except GneError as e:
        raise typer.BadParameter(e.message, param_hint="--out") from e
    for x, (_, weak) in zip(done, filled, strict=True):
        print(f"  {'足した' if x['action'] == 'added' else '強さを置き換えた'}: {x['label']}"
              + (f"(前は {x['was']})" if x["action"] == "replaced" else ""))
        if weak:
            print(f"    強さを省いたので 1 で足しました。{WEAK_NOTE}")
    dirs = sorted({u.direction or r2.default_direction for u in r2.units if u.mode in ("proj", "keyed") and (u.direction or r2.default_direction)})
    print(f"{dst}({len(r2.units)} ユニット" + (f"、方向 {', '.join(dirs)}" if dirs else "") + ")")
    print(ADD_NOTE + "(gne chat --recipe で試し、gne recipe-scale で全体の強さを掛け込めます)")
    if r.proj_correction is None and (r.proj_units or r.ablate):                    # v0.9.0: 記録の無い古いレシピ(recipe-scale と同じ)
        print("元のレシピには射影の補正の記録が無いので、補正つき(proj_correction: postnorm)として書きました。出力のあとに正規化がある"
              "モデルでは前の版と効き方が違います。前と同じ効き方にするには、書き出したレシピの proj_correction を none にしてください")


@app.command("recipe-scale")
def recipe_scale(recipe: Path = typer.Argument(..., exists=True, help="倍率を掛けるレシピ"),
                 scale: float = typer.Option(..., "--scale", help="レシピ全体に掛ける倍率(チャットの強さ・評価の倍率と同じ意味。0 は不可)"),
                 out: Optional[Path] = typer.Option(None, "--out", "-o", help="書き出すレシピ(既定 <元の名前>-x<倍率>.yaml を元と同じフォルダに)"),
                 name: Optional[str] = typer.Option(None, "--name", help="レシピの名前(既定は出力のファイル名)")):
    """レシピ全体の倍率を各ユニットの強さに掛け込んだレシピを書き出す(UI の「この強さをレシピに反映」と同じ式: 射影の s・keyed と
    計算で作るニューロンの α は倍率倍、gain は 1 + (k − 1)·倍率、add・route の dose は倍率倍、方向の射影消去の強さも倍率倍)。
    負の倍率は向きが反対になる。元のレシピは書き換えない。"""
    from .steer import GneError, Recipe
    if scale == 0:
        raise typer.BadParameter("倍率 0 は全部のユニットを無介入にするので書き出しません", param_hint="--scale")
    r = Recipe.load(recipe)
    tag = f"{scale:g}"
    out = out or recipe.with_name(f"{re.sub(r'-x-?[0-9.]+$', '', recipe.stem)}-x{tag}.yaml")
    if out.resolve() == recipe.resolve():
        raise typer.BadParameter("元のレシピと同じファイルには書き出しません", param_hint="--out")
    sc = r.scaled(scale)
    sr = sc.like(sc.units, name=name or out.stem)
    try:
        sr.save(out)
    except GneError as e:
        raise typer.BadParameter(e.message, param_hint="--out") from e
    print(f"{out}({len(sr.units)} ユニット、倍率 ×{tag} を掛け込んだ)" + ("。負の倍率なので、各ユニットの向きは元と反対" if scale < 0 else ""))
    if r.proj_correction is None and (r.proj_units or r.ablate):                    # v0.9.0: 記録の無い古いレシピ
        print("元のレシピには射影の補正の記録が無いので、補正つき(proj_correction: postnorm)として書きました。出力のあとに正規化がある"
              "モデルでは前の版と効き方が違います。前と同じ効き方にするには、書き出したレシピの proj_correction を none にしてください")


@gne_command(headproj_app, "ablate", "headproj export")
def headproj_ablate(c: Common, holder: dict,
                    direction: str = typer.Option(..., "--direction", help="gne direction で作った方向の名前"),
                    layers: str = typer.Option("all", "--layers", help="消す層: all / 1-47 / 1,5,9-12"),
                    per_layer: bool = typer.Option(False, "--per-layer", help="層ごとに、その層で測った r_L を消す(既定は基準層の r)"),
                    scale: float = typer.Option(1.0, "--scale", help="消す割合(1 で全部)"),
                    out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力(既定 <root>/export/<方向>-heads-ablate.lora.gguf)"),
                    bake: bool = typer.Option(False, "--bake", help="LoRA ではなく、残差に書き込む重み行列を書き換えた GGUF を作る(分割のままでも可)")):
    """attention の書き込みだけから方向を消す(abliteration の attention 部分)。指定した層の全ヘッドに proj(s=--scale)を当てる
    レシピと同じで、LoRA は層ごとに 1 本。MLP が MoE で gne ablate の LoRA が使えないモデルでも使える。"""
    from .steer import Recipe, Unit
    s = holder["session"] = c.session()
    arch = s.weights.arch
    Ls = parse_layers(layers) or list(range(s.weights.n_main))           # MTP の層は本流で実行されないので含めない
    units = [Unit(L, None, 0.0, "head", mode="proj", k=float(scale), head=h, direction=direction)
             for L in Ls if arch.layers[L].head_dim and arch.layers[L].head_writer for h in range(arch.layers[L].n_head)]
    if not units:
        raise GneError("BAD_ARGS", "指定した層にヘッドがありません")
    rec = Recipe(units, s.meta.model_id, name=f"{direction}-heads-ablate", default_direction=direction,
                 direction_layer="own" if per_layer else "base", proj_correction=s.proj_correction_label(None))
    out = out or s.store.export_dir() / (f"{direction}-heads-ablate.gguf" if bake else f"{direction}-heads-ablate.lora.gguf")
    d = s.headproj_export(rec, out, bake=bake, requant="keep" if bake else "q8_0")
    lines = [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、{'焼き込み' if bake else 'LoRA'}、{len(units)} ヘッド・{len({u.layer for u in units})} 層、"
             f"{'層ごとの r_L' if per_layer else '基準層の r'}、割合 {scale:g})"]
    if not bake:
        lines.append("使い方: llama-cli -m <model> --lora " + d["path"])
    return d, "\n".join(lines), 0


def _hadamard_bake_lines(d: dict) -> list[str]:
    """prism.hadamard の焼き込みの表示: テンソルごとの書き方・編集の残り方・方向に沿わない変化・動かしたコード、比べの数。"""
    out = [(f"{d['path']}({d['bytes'] / 1e9:.2f} GB、" if d.get("path") else "書かずに計算だけ(--dry-run)、")
           + ("元の大きさのまま(書き換えたテンソル以外はバイトのまま)" if d["same_size"] else f"{d['growth_bytes'] / 2**20:+.1f} MiB") + ")"]
    for p in d["tensors"]:
        if "edit_kept" not in p:
            out.append(f"  {p['tensor']}: {p['type']} → {p['to']}({p['reason']}、{(p['bytes_to'] - p['bytes_from']) / 2**20:+.1f} MiB)")
            continue
        q2, q8 = p.get("llama_q2_0") or {}, p.get("q8_0") or {}
        out.append(f"  {p['tensor']}: {p['type']} → {p['to']}"
                   + (f"(Q8_0 にした理由: {p['fallback']}、{(p['bytes_to'] - p['bytes_from']) / 2**20:+.1f} MiB)" if p.get("fallback") else "")
                   + f"  編集の残り {p['edit_kept']:.3f}、方向に沿わない変化 ÷ 消した成分 {p['off_over_removed']:.2f}、"
                   f"コード {p['codes_changed']:,} 個(列 {p['columns_touched']})"
                   + (f" | llama.cpp の Q2_0: {q2.get('edit_kept', float('nan')):.3f} / {q2.get('off_over_removed', float('nan')):.2f}" if q2 else "")
                   + (f" | Q8_0: {q8.get('edit_kept', float('nan')):.3f} / {q8.get('off_over_removed', float('nan')):.2f}" if q8 else ""))
    if d.get("record"):
        out.append(f"記録: {d['record']}")
    return out


@gne_command(headproj_app, "export", "headproj export")
def headproj_export(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                    out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力(既定 <root>/export/<レシピ名>.lora.gguf、--bake なら -headproj.gguf。keyed だけのレシピは <レシピ名>-keyed.lora.gguf / -keyed.gguf)"),
                    bake: bool = typer.Option(False, "--bake", help="LoRA ではなく、書き換えた重み行列(残差に書き込むもの)だけ量子化し直した GGUF を作る"),
                    in_path: Optional[Path] = typer.Option(None, "--in", help="--bake の元の GGUF(既定 --model)"),
                    requant: Optional[str] = typer.Option(None, "--requant", help="--bake で書き換えたテンソルの型: auto / q8_0 / f16 / keep(元が F32・F16・BF16 ならその型。専門家のテンソル ffn_down_exps(keyed の expert:e)は元の型を保ち、編集しない専門家はバイトのまま。K-quant・IQ の専門家は q8_0、分割 GGUF なら元の型)。既定は q8_0、keyed を含むなら auto: テンソルごとに、元が Q8_0 なら Q8_0 のまま(F16 にすると計算方法が変わり、LoRA 版とかえってずれた)、それ以外(K-quant・IQ・F16 など)は f16。Q8_0 のままでは rank 1 の小さな編集の 1 割以上が丸めに消えるテンソル(結果の edit_kept < 0.9)だけ f16 にする。専門家のテンソルも同じ規則(f16 にすると全体が F16 になって大きくなる)"),
                    key: Optional[str] = typer.Option(None, "--key", help="#KEY を省いた keyed のユニットの鍵(gne direction key で作ったもの)"),
                    into: Optional[Path] = typer.Option(None, "--into", help="--bake: 焼き込む先の別の GGUF(同じ構造の量子化していない F16 / BF16 など。Inkling 2 は同じモデルの別の量子化)。方向はこのモデル(--model)のものを使い、消す量は焼き込む先の重みから作る。GPU は使わない"),
                    dry_run: bool = typer.Option(False, "--dry-run", help="Inkling 2 の --bake: 書かずに、書き換えるテンソルと型・大きさ・編集の残り方(と --into なら消す量の違い)だけを出す"),
                    via_f16: bool = typer.Option(False, "--via-f16", help="--bake: F16 で書いて llama-quantize で元の型に戻す"),
                    imatrix: Optional[Path] = typer.Option(None, "--imatrix"), llama_quantize: Optional[str] = typer.Option(None, "--llama-quantize"),
                    verify: bool = typer.Option(False, "--verify", help="--bake: 焼き込み版と LoRA 版を比べる(V26・V33: 方向への射影の値・KL・最尤トークン・ppl。最後の層の射影の値の合格の線には、書き込みがほぼ 0 の LoRA と LoRA なしの差 = 計算方法の違いだけで出る誤差を足す)"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="--verify の射影の値に使う対照集合(既定は方向を作った対照集合)"),
                    direction: Optional[str] = typer.Option(None, "--direction", help="@NAME を省いた proj・keyed のユニットの方向"),
                    direction_layer: Optional[str] = typer.Option(None, "--direction-layer", help="own(ヘッドの層の方向)/ base(基準層の方向)"),
                    lora_f16: bool = typer.Option(False, "--lora-f16", help="LoRA を F16 で書く(大きさが半分。精度は十分)"),
                    strip_meta: bool = typer.Option(False, "--strip-meta", help="人に渡す版: gne の記録(gne.* のメタデータ・レシピ・名前の印・横の .headproj.json)を残さない。LoRA では元のモデルを特定できる値(元のモデルの識別子、名前の欄に入る元のモデルの名前・レシピの名前)も書かず、名前の欄は --name(省くと adapter)"),
                    name: Optional[str] = typer.Option(None, "--name", help="LoRA の名前の欄(general.name)。省くと「<元のモデルの名前> gain <レシピの名前>」、--strip-meta では adapter。--bake では使えない"),
                    orthonormalize: bool = typer.Option(False, "--orthonormalize/--no-orthonormalize", help="同一層の重なる列に複数方向が当たるとき QR 正規直交化で過反転を防ぐ")):
    """proj のユニット(L:Hh:sS@NAME、レシピの mode: proj)を LoRA アダプタ GGUF か焼き込み GGUF に書き出す(CHANGE-06 E、gne gain の別名)。
    同じ層・同じ方向のヘッドは階数 1 の LoRA に畳む。スケールパッチ(CHANGE-05 D)では表せないので、焼き込みは書き換える
    テンソルだけ量子化し直す。鍵つきの書き込み(keyed、L:ffn:keyed:aα@NAME#KEY、CHANGE-07)も受ける(層・鍵ごとに階数 1。
    配るなら LoRA が第一候補。焼き込みの既定は auto: 元が Q8_0 のテンソルは Q8_0 のまま、それ以外は f16)。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in と --model が違うファイルです")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, default_direction=direction, direction_layer=direction_layer, default_key=key)
    hd = s.weights.hadamard is not None and bake      # prism.hadamard(Ternary-Bonsai 2.5)の焼き込み
    if dry_run and s.weights.inkling is None and not hd:
        raise GneError("BAD_ARGS", "--dry-run は Inkling 2 と prism.hadamard のモデルの焼き込みだけです")
    out = None if dry_run else (out or s.default_export_path(r, bake=bake, kind="headproj"))
    d = s.headproj_export(r, out, bake=bake, requant=requant, via_f16=via_f16, imatrix=str(imatrix) if imatrix else None,
                          llama_quantize=llama_quantize, verify=verify, contrast=contrast, strip_meta=strip_meta, into=into,
                          lora_f16=lora_f16, name=name, orthonormalize=orthonormalize, **({"dry_run": True} if dry_run else {}))
    if s.weights.inkling is not None:                 # Inkling 2: テンソルごとの書き方と、ファイル・VRAM の増え方
        return d, "\n".join(_inkling_export_lines(d, bake)), 0
    if hd:
        return d, "\n".join(_hadamard_bake_lines(d)), 0
    lines = [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、{'焼き込み' if bake else 'LoRA'}"
             + (f"、名前の欄 {d['general_name']!r}" if d.get("general_name") else "")
             + ("、gne の記録なし" if d.get("strip_meta") else "") + ")"]
    if d.get("local_path_keys"):
        lines.append("注意: メタデータに手元のパスらしい文字列が残っています: " + ", ".join(d["local_path_keys"]))
    for L, x in (d.get("proj_layers") or {}).items():
        lines.append(f"  L{L}: " + ", ".join(f"H{int(h)} s{sv:g}@{dn}" for h, sv, dn in x["heads"])
                     + f"(階数 {x['rank']}" + ("" if x["folded"] else "、方向が混ざっていて 1 に畳めない") + ")")
    for L, x in (d.get("proj_neuron_layers") or {}).items():
        lines.append(f"  L{L}: " + ", ".join(f"N{int(n)} s{sv:g}@{dn}" for n, sv, dn in x["neurons"])
                     + f"(ニューロン、ffn_down の階数 {x['rank']}" + ("" if x["folded"] else "、方向が混ざっていて 1 に畳めない") + ")")
    lines += _keyed_export_lines(d, requant_line=not (bake and d.get("parts")))
    if bake and d.get("parts"):                 # 分割 GGUF: 同じ型で書き戻した
        how = {"keep": "元と同じ型で書き戻し", "auto": "auto で書き戻し(Q8_0 は元の型のまま、それ以外は F16"
               + (f"。{len(d['fallback'])} テンソルは編集が埋もれるので F16" if d.get("fallback") else "") + ")"}
        lines.append(f"書き換え: {len(d['modified'])} テンソルを" + how.get(d["requant"], f"{d['requant']} で書き直し")
                     + "(量子化し直しで失った分は編集の大きさの最大 "
                     f"{d['requant_error_max'] * 100:.1f}%)、分割 {len(d['parts'])} ファイル。記録 {d['sidecar']}")
        if d.get("expert_bytes_added"):
            lines.append(f"  専門家のテンソルで {d['expert_bytes_added'] / 1e6:.1f} MB 大きくなりました(編集しない専門家も変換。"
                         "--requant keep なら元の型のまま)")
    elif bake:
        lines.append("書き換え: " + ", ".join(_mod_text(m) for m in d["modified"]))
    else:
        lines.append("使い方: llama-cli -m <model> --lora " + d["path"])
    ok = True
    v = d.get("verify")
    if v:
        lines.append(f"{'V33' if r.keyed_units and not r.proj_units else 'V26'}: 射影の値 {'一致' if all(x['ok'] for x in v['scores'].values()) else '不一致'}、"
                     f"最初のトークンの KL {v['kl_first_token']:.2e}、最尤トークンの一致 {v['top1_match'] * 100:.0f}%、"
                     f"ppl の差 {_f(v['ppl_diff_pct'], '+.3f')}%({'合格' if v['pass'] else '不合格'})"
                     + (f"。分かれた例の差 {', '.join(f'{g:.3f}' for g in v['top1_mismatch_gaps'])} nats" if v["top1_mismatch_gaps"] else ""))
        lines.append("  射影の値の差の最大 / 合格の線: " + "、".join(
            f"L{k[:-1]} {k[-1]} {x['max_abs_diff']:.3g} / {x.get('threshold', x['resolution']):.3g}{'' if x['ok'] else ' ×'}"
            for k, x in v["scores"].items()))
        nz = v.get("noise")
        if nz:
            lines.append(f"  最後の層 L{nz['layer']} の合格の線 = 許容誤差(射影の値の標準偏差の 1 割)+ 計算方法の違いだけで出る誤差 "
                         f"{nz['max_abs_diff']:.3g}(書き込みがほぼ 0 の LoRA(倍率 {nz['lora_scale']:g})と LoRA なしの射影の値の差の"
                         f"最大、{nz['seconds']:.1f} 秒)")
        ok = v["pass"]
    return d, "\n".join(lines), 0 if ok else 1


@gne_command(headproj_app, "check", "headproj check")
def headproj_check(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"),
                   head: Optional[int] = typer.Option(None, "--head", help="確かめるヘッド(--neuron と、どちらか一方)"),
                   neuron: Optional[int] = typer.Option(None, "--neuron", help="確かめるニューロン(ffn_down の列。--head と、どちらか一方)"),
                   whole: Optional[str] = typer.Option(None, "--whole", help="層の書き込み全体を確かめる: attn(注意の出力全体)か ffn(MLP の出力全体)"),
                   direction: str = typer.Option(..., "--direction", help="方向の名前"),
                   ss: str = typer.Option("1,2,6", "--s", help="確かめる s")):
    """V24・V25: proj の LoRA で、残差に書き込む重み行列の出力の差が numpy の計算(方向成分を s 倍ぶん引く)と合い、直交成分が変わらないか。
    --head はヘッド(attn_output / ssm_out の列ブロック)、--neuron は MLP のニューロン(ffn_down の 1 列。MLP の出力 ffn_out の差で見る)、
    --whole attn / ffn は層の書き込み全体(注意の出力全体 / MLP の出力全体)。"""
    if sum(x is not None for x in (head, neuron, whole)) != 1:
        raise GneError("BAD_ARGS", "--head・--neuron・--whole のどれか 1 つを指定してください")
    s = holder["session"] = c.session()
    sl = [float(x) for x in ss.split(",")]
    if whole is not None:
        d = s.check_whole_proj(layer, whole.lower(), direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} {d['kind']}", direction), 0 if d["ok"] else 1
        lines = [f"L{layer} {d['kind']}({d['out_tensor']}、方向 {direction} の L{d['direction_from']}、書き込みと方向の |cos| の中央値 "
                 f"{_f(d['dir_cos'], '.3f')})"]
        for r in d["rows"]:
            lines.append(f"  s {r['s']:g}: 相対誤差の中央値 {r['rel_err_median']:.2e}、方向成分 {r['par_after_over_before']:+.3f} 倍"
                         f"(期待 {1 - r['s']:+g})、直交成分の変化 {r['orth_change_rel_median']:.2e}  {'○' if r['ok'] else '×'}")
        lines.append(f"V24 {'合格' if d['v24'] else '不合格'}・V25 {'合格' if d['v25'] else '不合格'}")
        return d, "\n".join(lines), 0 if d["ok"] else 1
    if neuron is not None:
        d = s.check_neuron_proj(layer, neuron, direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} N{neuron}", direction), 0 if d["ok"] else 1
        who = f"L{layer} N{neuron}"
        lines = [f"{who}({d['out_tensor']}、活性 {d['act_tensor']}、方向 {direction} の L{d['direction_from']}、"
                 f"書く向きと方向の |cos| {_f(d['dir_cos_neuron'], '.3f')}、活性のある位置 {d['n_active']}/{d['n_tokens']})"]
    else:
        d = s.check_head_proj(layer, head, direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} H{head}", direction), 0 if d["ok"] else 1
        lines = [f"L{layer} H{head}({d['out_tensor']}、方向 {direction} の L{d['direction_from']}、ヘッドの書き込みと方向の |cos| の中央値 "
                 f"{_f(d['dir_cos_head'], '.3f')})"]
    for r in d["rows"]:
        lines.append(f"  s {r['s']:g}: 相対誤差の中央値 {r['rel_err_median']:.2e}、方向成分 {r['par_after_over_before']:+.3f} 倍"
                     f"(期待 {1 - r['s']:+g})、直交成分の変化 {r['orth_change_rel_median']:.2e}  {'○' if r['ok'] else '×'}")
    lines.append(f"  対比 gain ×{d['gain']['k']:g}: 直交成分の変化 {_f(d['gain']['orth_change_rel_median'], '.3f')}")
    lines.append(f"V24 {'合格' if d['v24'] else '不合格'}・V25 {'合格' if d['v25'] else '不合格'}")
    return d, "\n".join(lines), 0 if d["ok"] else 1


def _postnorm_check_text(d: dict, who: str, direction: str) -> str:
    """出力のあとに正規化がある層の射影の検算(補正つき、v0.9.0)の表示。"""
    lines = [f"{who}(出力のあとに正規化がある層。残差に足された値 {d['added_tensor']} で比べる、方向 {direction} の L{d['direction_from']}、"
             f"補正した向きと r̂ の cos {d['cos_r_v']:.3f}、ほかの向きへの動きの予測 {_f(d['side_ratio_pred'], '.2f')} 倍)"]
    for r in d["rows"]:
        lines.append(f"  s {r['s']:g}: r̂ の成分の変化の相対誤差(予測との)中央値 {_f(r['comp_change_rel_err_median'], '.2e')}、"
                     f"成分 {r['comp_after_over_before_median']:+.3f} 倍(予測 {r['comp_after_over_before_pred']:+.3f})、"
                     f"比例のときに比べた効き {r['vs_proportional_median']:.2f}、ほかの向きへの動き {_f(r['side_change_median'], '.2f')} 倍"
                     f"  {'○' if r['ok'] else '×'}")
    lines.append(f"検算(正規化の後) {'合格' if d['ok'] else '不合格'}")
    return "\n".join(lines)


@gne_command(heads_app, "pipeline", "heads pipeline")
def heads_pipeline(c: Common, holder: dict,
                   spec: Path = typer.Option(..., "--spec", help="対照集合の JSON か YAML(name・user_prompts か側ごとの prompts_a / prompts_b・system_a / system_b か recipe_a / recipe_b、任意で pipeline の設定)"),
                   target: Optional[str] = typer.Option(None, "--target", help="効きにくい例の射影の値の目標: 数、B(B 側の平均まで消す)、mid(既定、A と B の真ん中)"),
                   n_heads: Optional[str] = typer.Option(None, "--n-heads", help="--rank causal: 比べる組のヘッド数(既定 6,5,4)。--rank writes は --n-units"),
                   max_examples: Optional[int] = typer.Option(None, "--max-examples", help="止めて測る段階で使う質問の数(既定 64、等間隔に間引く)"),
                   positions: Optional[str] = typer.Option(None, "--positions", help="方向を作る位置: last(思考なしの既定)/ response など。"
                                                           "思考ありの既定は answer。思考ありのとき(<think> の形のモデル)、last は質問の最後のトークン = テンプレートが開いた "
                                                           "<think> の行(思考が始まる位置)。answer = </think> の後の、答えの最初のトークンを決める位置 / "
                                                           "response = 答えのトークン / reasoning = 思考のトークン / after:<正規表現> = 答えの中の一致の直後"
                                                           "(返事の位置は、書き換える前のモデルの greedy の返事を、思考 1024 + 答え 96 トークンまで書かせて"
                                                           "覚えて使う。思考の途中で上限に届いた返事は外して数を出す)。"
                                                           "Inkling 2 は last / answer(思考の後の、答えの始まり)/ response(答えのトークン全部)/ "
                                                           "reasoning / after:<正規表現> / all / assistant(答えの前に必ず思考を書くモデルなので、"
                                                           "答えの書き方を狙うなら answer か response も試す)"),
                   top_layers: Optional[int] = typer.Option(None, "--top-layers", help="--rank causal: ヘッドを 1 個ずつ測る層の数(既定 4)"),
                   hard: Optional[int] = typer.Option(None, "--hard", help="--rank causal: 効率を測る、射影の値が残りやすい質問の数(既定 16)"),
                   include_score_layers: bool = typer.Option(False, "--include-score-layers", help="射影の値を測る層とそれより後のヘッドも候補にする(既定は外す。測る量を直接動かすだけで、振る舞いは変わりにくい)"),
                   score_layers: Optional[str] = typer.Option(None, "--score-layers", help="射影の値を測る層(例 27,51,54。既定は基準層と後段の 2 層)。loop で、同じ層を 2 回実行するモデルの 1 回目の出口・2 回目の出口・最後の層の 1 つ前"),
                   select_layer: Optional[str] = typer.Option(None, "--select-layer", help="ヘッドの順位づけと配分の目標に使う層(層番号、または 'peak' で d_cv の山を自動選定・末尾警告付き)"),
                   candidate_layers: Optional[str] = typer.Option(None, "--candidate-layers", help="候補の部品を探す層(例 28-53)。同じ層を 2 回実行するモデルで、1 回目だけ・2 回目だけから選ぶとき(GNE_LOOP_EDITS=per_visit と一緒に)"),
                   always_layers: Optional[str] = typer.Option(None, "--always-layers", help="--rank causal: 層を止めた下がり方の順位に関係なく、いつもヘッド単位で測る層(例 52,53)。none で足さない。sensenova_loop の --rank causal の既定はループの外の段 52・53"),
                   fresh: bool = typer.Option(False, "--fresh", help="作り済みの方向と因果の結果を使い回さず、最初から作り直す"),
                   rank: Optional[str] = typer.Option(None, "--rank", help="候補の探し方: writes(既定。全部の部品を、方向への書き込みの量で一度に順位づけ → 上位を s=1 で確かめる → s=1 から組を作る)/ causal(v0.7.0 までの既定。層ごとに止める → 上位の層のヘッドを 1 個ずつ止める → 効率で配り直す)。応答が変わらないときは、もう一方も試す"),
                   unit_kinds: Optional[str] = typer.Option(None, "--unit-kinds", help="--rank writes の部品の種類: heads(既定。注意ヘッド・線形注意のヘッド)/ all(+ MLP のニューロン)/ neurons / layers(層の注意の出力全体・MLP の出力全体を 1 つの部品に)。カンマで足せる(例 heads,layers)"),
                   verify_top: Optional[int] = typer.Option(None, "--verify-top", help="--rank writes: 1 個ずつ流し直して確かめる上位の数(既定 64)"),
                   verify_sample: Optional[int] = typer.Option(None, "--verify-sample", help="--rank writes: 上位より下から等間隔に足して確かめる数(既定 16。順位相関を広い範囲で測る。組の候補にもなる)"),
                   verify_mode: Optional[str] = typer.Option(None, "--verify-mode", help="--rank writes: 確かめ方。proj(既定。s=1 で射影)/ ablate(出力を 0)"),
                   n_units: Optional[str] = typer.Option(None, "--n-units", help="--rank writes: 比べる組の部品の数の上限(既定 24,12,6)"),
                   check_replies: Optional[int] = typer.Option(None, "--check-replies", help="--rank writes: 選んだ組で応答を書かせて validate.match を数える質問の数(側ごと。既定 16、0 で切る)"),
                   check_tokens: Optional[int] = typer.Option(None, "--check-tokens", help="応答での確かめの長さの上限(既定 512)"),
                   holdout: bool = typer.Option(False, "--holdout", help="--rank writes: 質問を半分に分け、偶数番目で選び、奇数番目(選ぶのに使っていない質問)で表の数と応答の確かめを測る(側ごとに 16 問以上)"),
                   loop_direction: Optional[str] = typer.Option(None, "--loop-direction", help="--rank writes、重みを 2 回使うモデル: ループの中の部品を、1 回目の段(first)か 2 回目の段(second)の方向で測って射影する"),
                   strength: Optional[str] = typer.Option(None, "--strength", help="--rank writes: s=1 の組が目標に届かないときの強さの決め方。per_unit(既定、部品ごとに、射影の値が残りやすい質問での効率に応じて上げる)/ uniform(全部を同じ倍率、v0.8.2 まで)"),
                   from_direction: Optional[str] = typer.Option(None, "--from-direction", help="作り済みの方向ベクトルを使う(方向づくりを飛ばす。heads geometry で保存した向きなど。一括の名前の方向として写す)"),
                   include_before: bool = typer.Option(False, "--include-before", help="Inkling 2 だけ: 層 0〜5(繰り返しの前)の部品も候補に入れる(既定は入れない)"),
                   thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="思考あり / なしで描く(<think> の形のモデル。省くとモデルの既定: チャットテンプレートが既定で思考する形(Qwen3.x・Bonsai 2.5)なら思考あり、それ以外は思考なし)"
                                                           "。思考ありでは測る位置(score_positions)の既定も方向の位置にそろえる"),
                   reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考の量(チャットテンプレートの reasoning_effort。Bonsai 2.5 は xhigh / medium / low。省くとテンプレートの既定)"),
                   chips_v2: bool = typer.Option(False, "--chips-v2", help="--rank writes: 学習なし改善プリセットを有効化(proj_mode=b_orth, subspace_rank=2, protect_think, score_mode=sn, balanced_kinds, indirect_screen, alloc_mode=omp, post_norm_writes, unit_kinds=heads,layer_mlp)。個別に指定したオプションはそちらが優先。省くと旧手法(既定)"),
                   proj_mode: Optional[str] = typer.Option(None, "--proj-mode", help="--rank writes: 射影方式。plain(旧既定: v(v^T W))/ b_orth(B 側直交 Ridge 射影: B 側入力で壊しにくい)"),
                   b_orth_ridge: Optional[float] = typer.Option(None, "--b-orth-ridge", help="--proj-mode b_orth の Ridge 正則化 λ(既定 10.0。0 で plain と一致)"),
                   subspace_rank: Optional[int] = typer.Option(None, "--subspace-rank", help="--rank writes: 射影部分空間のランク(既定 1=単一方向。2 以上で r_1 に直交する副方向も同時消去)"),
                   subspace_scale: Optional[float] = typer.Option(None, "--subspace-scale", help="--subspace-rank >= 2 の副方向の消去倍率(既定 0.7)"),
                   protect_think: Optional[bool] = typer.Option(None, "--protect-think/--no-protect-think", help="思考ありのとき </think> 直前の活性を B 側保護空間(b_orth)へ追加する(追加 prefill なし)"),
                   score_mode: Optional[str] = typer.Option(None, "--score-mode", help="--rank writes: 候補の順位スコア。raw(旧既定: a_sel-b_sel)/ sn(B 側分散+二乗平均で割った S/N 比)"),
                   balanced_kinds: Optional[bool] = typer.Option(None, "--balanced-kinds/--no-balanced-kinds", help="--rank writes: 検証候補を部品種別(attn/linear/neuron/layer_mlp 等)ごとに最低枠を確保して選ぶ"),
                   indirect_screen: Optional[bool] = typer.Option(None, "--indirect-screen/--no-indirect-screen", help="--rank writes: 直接書き込みに載りにくい上流トリガー層を層×種別 s=1 因果で事前スクリーニングして候補へ追加"),
                   indirect_layers: Optional[int] = typer.Option(None, "--indirect-layers", help="--indirect-screen で展開する上位層の数(既定 3)"),
                   alloc_mode: Optional[str] = typer.Option(None, "--alloc-mode", help="--rank writes: 部品の選び順。static(旧既定: 検証効果の固定順)/ omp(残存ハード例ごとに動的再順位)"),
                   post_norm_writes: Optional[bool] = typer.Option(None, "--post-norm-writes/--no-post-norm-writes", help="--rank writes: post-norm 層でも RMS-Jacobian 補正で書き込みスコアを有効化する"),
                   replies: Optional[Path] = typer.Option(None, "--replies", help="外部で作った返事のファイル (gne.replies/1)"),
                   base_lora: Optional[list[str]] = typer.Option(None, "--base-lora", help="土台の LoRA (PATH または PATH:SCALE。複数回指定可)"),
                   per_question_mean: bool = typer.Option(False, "--per-question-mean", help="1 問に複数サンプルあるとき質問ごとに平均してから質問平均を取る"),
                   verify_bands: Optional[str] = typer.Option(None, "--verify-bands", help="層の帯ごとの確かめ (例 0-6:4,7-14:16,15-21:20,22-S:24 または auto)"),
                   readout_layers: Optional[str] = typer.Option(None, "--readout-layers", help="S より後ろで下がり持続を確認する読み出し層 (例 35,43,49)"),
                   persist_min: Optional[float] = typer.Option(None, "--persist-min", help="読み出し層での持続率 persist の下限 (未満の部品を候補から除外)"),
                   yes: bool = _YES):
    """対照集合から、方向づくり → 基準層 → 候補づくり → 強さの配分 を 1 回で回す。候補づくりと配分は 2 通り:
    --rank writes(既定): 全部の部品(注意ヘッド・線形注意のヘッド、--unit-kinds all で MLP のニューロンも)を方向への書き込みの量で
    順位づけ → 上位を 1 個ずつ s=1 で流し直して確かめる → 効き目の大きい順に s=1 で組に足し、足りなければ全体の強さを上げる → 応答での確かめ。
    --rank causal(v0.7.0 までの既定): 因果スクリーニング(層ごと → ヘッド 1 個ずつ止める)→ 効き目に比例した最初の組を二分探索 →
    射影の値が残りやすい質問で効率を測って 0 から配り直す → ヘッド数を変えた組の比較。"""
    s = holder["session"] = c.session()
    over = {"target": target, "n_heads": _ints(n_heads), "max_examples": max_examples, "positions": positions,
            "top_layers": top_layers, "hard": hard, "resume": False if fresh else None,
            "include_score_layers": True if include_score_layers else None, "score_layers": score_layers,
            "select_layer": select_layer, "candidate_layers": candidate_layers, "always_layers": always_layers,
            "rank": rank, "unit_kinds": unit_kinds, "verify_top": verify_top, "verify_sample": verify_sample, "verify_mode": verify_mode,
            "n_units": _ints(n_units), "check_replies": check_replies, "check_tokens": check_tokens,
            "holdout": True if holdout else None, "loop_direction": loop_direction, "strength": strength,
            "from_direction": from_direction, "thinking": thinking, "reasoning_effort": reasoning_effort,
            "chips_v2": True if chips_v2 else None, "proj_mode": proj_mode, "b_orth_ridge": b_orth_ridge,
            "subspace_rank": subspace_rank, "subspace_scale": subspace_scale, "protect_think": protect_think,
            "score_mode": score_mode, "balanced_kinds": balanced_kinds, "indirect_screen": indirect_screen,
            "indirect_layers": indirect_layers, "alloc_mode": alloc_mode, "post_norm_writes": post_norm_writes,
            "replies": str(replies) if replies is not None else None,
            "base_lora": base_lora if base_lora else None,
            "per_question_mean": True if per_question_mean else None,
            "verify_bands": verify_bands, "readout_layers": readout_layers, "persist_min": persist_min}
    if include_before:
        if s.weights.inkling is None:
            raise GneError("BAD_ARGS", "--include-before は Inkling 2 だけの設定です")
        over["include_before"] = True
    _gate(s, "head_pipeline", {"spec": str(spec), **{k: v for k, v in over.items() if v is not None}}, yes, None)
    d = s.heads_pipeline(spec, **over)
    if d.get("inkling"):
        return d, "\n".join(_inkling_pipeline_lines(d)), 0
    pn = d.get("postnorm")
    pn_line = ([f"注意: 組のヘッド・層全体の射影のうち、層 {', '.join(map(str, (pn['layers'] + pn['unsure_layers'])[:8]))} は"
                + pn["note"]] if pn else [])
    if d.get("writes"):
        return d, "\n".join(_pipeline_writes_lines(d) + pn_line), 0
    rank_line = ("選び方: v0.7.0 までの選び方(--rank causal。層ごとに止める → 上位の層のヘッドを 1 個ずつ止める → 効率で配り直す)"
                 + (f"\n注意(選び方を切り替えた): {d['rank_note']}" if d.get("rank_note") else ""))
    sc, ca, al = d["score"], d["causal"], d["allocate"]
    ck = "causal" if (d.get("settings") or {}).get("select_layer") not in (None, "") else "causal_max"
    lines = [f"{d['path']}({d['n_prompts']} 問、{d['seconds']:.0f} 秒"
             + (f"、作り済みの{'・'.join({'direction': '方向', 'causal': '因果'}[x] for x in d['reused'])}を使い回した" if d.get("reused") else "")
             + ")",
             rank_line, *pn_line,
             f"1. 方向 {d['name']}({d['direction']['positions']}{_think_text(d)}、{d['direction']['seconds']:.0f} 秒)" + _from_dir_text(d),
             f"2. 基準層 L{sc['base_layer']}(cohen_d 最大、止めて測る段階は {sc['n'].get('A')} 問)",
             f"3. 因果: 測る層 L{','.join(map(str, ca['score_layers']))}、{ca['n_rows']} ヘッド、上位 " +
             " ".join(f"L{r['layer']}H{r['head']}({r[ck]:+.2f}{'、壊すだけなので除外' if r.get('excluded') else ''})" for r in ca["top"][:6])
             + f"({ca['seconds']:.0f} 秒)"
             + "".join(f"\n   層 L{r['layer']} は止めると中立の入力も大きく崩れる(ずれ {r['drift_orth_b']:.2f})ので選ばなかった"
                       for r in (ca.get("layers") or []) if r.get("excluded"))]
    if al.get("initial"):
        lines.append(f"4. 最初の組(効き目に比例、全体を二分探索): " + " ".join(al["initial"]["heads"]))
    lines.append(f"5. 効率で配り直した組(目標 {d['target']:.2f} = {d['target_from']}):")
    for r in al["table"]:
        if r.get("skipped"):
            lines.append(f"   {r['n_heads']} 個: {r['skipped']}")
            continue
        lines.append(f"   {r['n_heads']} 個: 最大 s {r['s_max']:.2f}、残る {r['remain']}/{al['n_a']}、"
                     + (f"A 平均 {r['a_mean']:.2f}、" if r.get("a_mean") is not None else "") + f"B 直交 {r['b_drift_orth']:.4f}  "
                     + " ".join(r["units"]) + ("  ← 推す" if r["recommended"] else "") + _mr_mark(r) + ("" if r["reached"] else "(目標に届かない)"))
    if not d.get("recommended"):
        lines.append("   推す組なし: 道具の基準では 1 つに決められなかった(どの組も目標に届かない)。" + _mr_line(d.get("most_reduced"))
                     + "ほかの手: --rank writes(書き込みの量で全部の部品から選ぶ、既定)、heads refine(残りの質問から部品を足す)")
    lines.append("   " + REC_GUIDE)
    lines += _initial_lines(al)
    if d.get("arch_defaults"):                               # この arch だけの既定(sensenova_loop)
        ad = d["arch_defaults"]
        lines.append("既定: このモデル(同じ層を 2 回実行する arch)用の既定で流した("
                     + "、".join(x for x in (f"測る層 {ad['score_layers']}(段 27・51・54)" if "score_layers" in ad else "",
                                              f"選ぶ層 L{ad['select_layer']}" if "select_layer" in ad else "",
                                              f"いつもヘッド単位で測る層 {','.join(map(str, ad['always_layers']))}" if ad.get("always_layers") else "") if x)
                     + ")。今までの既定に戻すには --score-layers base --always-layers none")
    if (d.get("settings") or {}).get("score_layers"):        # 測る層を指定したときだけ、層ごとの値を並べる
        lines += _causal_layer_lines(ca) + _by_layer_lines(al)
    if s.weights.loop is not None:                           # 回ごとの効き目(1 回目だけ・2 回目だけ・両方で止める)を勧める
        lines.append(f"回ごとの効き目: gne heads visits --name {d['name']}(2 回目の層に別の名前がある llama.cpp が要る。"
                     + ("この llama.cpp で使える)" if s.engine.loop_runtime_names() else "この llama.cpp では使えない。third_party/sensenova-loop の、使っている改造版のフォルダのパッチ 0002)"))
    if d["recommended"]:
        lora_s = f" / LoRA: {d['recommended']['lora']}" if d["recommended"].get("lora") else ""
        lines.append(f"レシピ: {d['recommended']['recipe']}{lora_s}。確かめる: gne eval --recipe {d['recommended']['recipe']} --random-controls 16")
    return d, "\n".join(lines), 0


KIND_JA = {"attn": "注意", "linear": "線形注意", "neuron": "ニューロン", "layer_attn": "層の注意全体", "layer_mlp": "層の MLP 全体"}
STRENGTH_JA = {"per_unit": "部品ごと", "uniform": "全部を同じ倍率"}
WRITES_STOP = {"target": "全部 1", "raised": "上げて届いた", "s_max": "上限で止めた", "drift": "B 側の直交成分のずれで止めた",
               "iters": "回数の上限で止めた",
               "b_move": "B 側が A 側へ動くので止めた", "no_gain": "上げても良くならないので止めた"}


def _think_text(d: dict) -> str:
    """一括の結果の思考の有無(<think> の形のモデル)。記録の無い結果と思考の切り替えの無いモデルは何も出さない。
    返事の位置なら、方向に使った会話の数と、思考の途中で上限に届いて外した数も出す。"""
    th = d.get("thinking")
    if not th or not th.get("on"):
        return "、思考なし" if th else ""
    dr = d.get("direction") or {}
    dflt = "(思考ありの既定の位置)" if d.get("positions_default") == "thinking" else ""
    sk, ni = dr.get("skipped"), dr.get("n_items")
    used = (f"、会話 A {ni['A']}・B {ni['B']}" if ni else "") + (f"、思考の途中で切れて外した A {sk.get('A', 0)}・B {sk.get('B', 0)}" if sk else "")
    return dflt + "、思考あり" + (f"({th['effort']})" if th.get("effort") else "") + used


def _from_dir_text(d: dict) -> str:
    """一括の 1. の行: 作り済みの方向から流したとき(--from-direction)の出どころと知らせ。"""
    dr = d.get("direction") or {}
    if not dr.get("from"):
        return ""
    return (f"。作り済みの方向 {dr['from']} を写して使った(方向づくりは飛ばした)"
            + (f"\n   注意: {dr['from_note']}" if dr.get("from_note") else ""))


def _mr_mark(r: dict | None) -> str:
    """組の比較表の行の印: A 側が最も下がった組(元の方向・元の目標で測った A 平均が最小、v0.9.0)。応答が壊れた組は添える。"""
    if not r or not r.get("most_reduced"):
        return ""
    broke = r.get("replies_break") or r.get("verdict") == "replies_break" or bool((r.get("check") or {}).get("break_warning"))
    return "  ← A 側が最も下がった" + ("(応答での確かめで応答が壊れた。強さを下げて使う)" if broke else "")


MR_NEXT = ("強さを変えて応答を確かめる(gne chat・gne steer。画面ではチャットの「この強さをレシピに反映」で保存でき、"
           "CLI では gne recipe-scale で強さをレシピに掛け込める)")
REC_GUIDE = ("推す組は目安(合否の判定ではない)。推す規則は射影の値(残りの数・B 側のずれ)で決めていて、応答は見ていない"
             "(応答での確かめは壊れていないかを見るだけ)")


def _mr_line(mr: dict | None, refine: bool = False) -> str:
    """推す組・推す行が無いときの次の手: A 側が最も下がった組と、強さを調整する案内。"""
    if not mr:
        return MR_NEXT + "。"
    if refine:
        which = "s=1 の行の合わせたレシピ" if mr.get("key") == "s1" else f"上限 {mr.get('key') or mr.get('n_added')} の行の合わせたレシピ"
        a = mr.get("a_mean_after")
    else:
        which = "倍率を上げる前の組(s=1)" if mr.get("s1") else f"{mr.get('n_heads')} 個の組"
        a = mr.get("a_mean")
    return (f"A 側が最も下がったのは、{which}(A 平均 {_f(a, '.2f')})。{MR_NEXT}。"
            + ("ただし、この組は応答での確かめで応答が壊れた(繰り返し・空が増えた)。強さを下げてから使う。" if mr.get("replies_break") else ""))


def _same_total(k: str, n_units: dict) -> bool:
    """層全体の部品の和は、同じ種類の個別の部品(ヘッド・ニューロン)の和と同じなので、個別の部品もあれば並べない。"""
    return (k == "layer_attn" and (n_units.get("attn") or n_units.get("linear"))) or (k == "layer_mlp" and n_units.get("neuron"))


def _verify_corr_line(sp: dict) -> str:
    return "、".join(f"{'全体' if k == 'all' else KIND_JA.get(k, k)} {_f(v['score_vs_gap_drop'], '+.2f')}"
                     f"(A 側だけ {_f(v['score_vs_a_drop'], '+.2f')}、{v['n']} 個)" for k, v in sp.items())


def _inkling_bake_line(m: dict) -> str:
    ex = f"、専門家 {len(m['experts'])} 個を編集" if "experts" in m else ""
    kept = f"、残った編集 {m['edit_kept']:.3f}" if m.get("edit_kept") is not None else ""
    if len(m.get("edit_kept_by_direction") or []) > 1:
        kept = f"、残った編集(方向ごと){'・'.join(f'{x:.3f}' for x in m['edit_kept_by_direction'])}"
    how = {"projection-aware rounding": "元の型のまま、編集する列のコードだけ動かした", "requant": "元の型で量子化し直した",
           "convert": "型を変えた"}.get(m.get("method"), m.get("method") or "")
    par = (f"、動かしたコード {m['codes_changed']}(列 {m['columns']})、方向に沿わない変化 ÷ 消した成分 "
           f"{m.get('off_over_removed', m['off_over_removed_median']):.2f}" if m.get("method") == "projection-aware rounding" else "")
    fb = (f"、元の型では残った編集が {m['fallback']['edit_kept']:.2f} なので Q8_0 にした"
          if (m.get("fallback") or {}).get("edit_kept") is not None else "")
    if (m.get("fallback") or {}).get("why") == "off_direction":
        fb = (f"、元の型では方向に沿わない変化 ÷ 消した成分が {m['fallback']['off_over_removed']:.2f}(上限 {m['fallback']['off_max']})"
              "なので Q8_0 にした(MLP 全体の部品、auto の決め方)")
    if (m.get("fallback") or {}).get("why") == "imatrix":
        fb = f"、{m['fallback']['from']} は imatrix が要り元の型に書き戻せないので Q8_0"
    if m.get("unedited_rel_change") is not None:
        fb += f"、量子化し直しで編集しない列の値が {m['unedited_rel_change']:.1%} 変わった"
    return (f"  {m['tensor']}: {m.get('type') or m.get('from')} → {m['to']}({m['bytes_from'] / 2**20:.1f} → {m['bytes_to'] / 2**20:.1f} MiB、"
            f"{how}{ex}{kept}{par}{fb})")


def _inkling_export_lines(d: dict, bake: bool) -> list[str]:
    """gne headproj export の表示(Inkling 2)。"""
    if not bake:
        return [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA)"]
    g = d.get("growth") or {}
    head = (f"書かずに計算だけ(--dry-run): 書けば {d['bytes'] / 2**30:.2f} GiB(元 {d['bytes_src'] / 2**30:.2f} GiB)、型 {d['requant']}"
            if d.get("dry_run") else f"{d['path']}({d['bytes'] / 2**30:.2f} GiB、元 {d['bytes_src'] / 2**30:.2f} GiB、焼き込み、型 {d['requant']})")
    lines = [head,
             *([f"焼き込む先: {d['into']}(同じモデルの別の量子化。方向と部品はこのモデル、消す量は焼き込む先の重みから)"] if d.get("into") else []),
             *([d["plan"]] if d.get("plan") else []),
             *([f"注意: {d['vram_note']}"] if d.get("vram_note") else []),
             *([f"注意: {d['kept_note']}"] if d.get("kept_note") else []),
             f"ファイルと VRAM の増え方: {g.get('bytes', 0) / 2**20:+.0f} MiB"
             + (f"(読み込んだときの VRAM の空き {d['vram_free_mb']:.0f} MiB)" if d.get("vram_free_mb") is not None else "")]
    lines += [_inkling_bake_line(m) for m in d["modified"]]
    co = d.get("carry_over")
    if co:
        lines.append("消す量(r̂ᵀW)のこのモデルと焼き込む先の違い(部品ごと。比が 1 から離れると、このモデルで決めた強さの効き方が変わる):")
        lines += [f"  {x['unit']}: 大きさの比 {x['norm_ratio']:.3f}、相対の差 {x['rel_diff']:.3f}、cos {x['cos']:.4f}" for x in co]
    if not d.get("dry_run"):
        lines.append(f"記録: GGUF の gne.patches と {d['sidecar']}。層 6〜17 の重みは 3 回の繰り返しで共有なので、焼き込みも 3 回すべてに効きます")
    return lines


def _inkling_pipeline_lines(d: dict) -> list[str]:
    """heads pipeline の表示(Inkling 2)。ほかのモデルの rank writes の表示と同じ並びで、段の名前と区分を出す。"""
    ink, wr, ve, al = d["inkling"], d["writes"], d["verify"], d["allocate"]
    lab = {str(p["key"]): p["label"] for p in ink["points"]}
    lines = [f"{d['path']}({d['n_prompts']} 問、{d['seconds']:.0f} 秒)",
             f"Inkling 2: 方向と測る位置 {ink['positions']}。基準は {ink['reference']}。{ink['unit_note']}",
             *(["  " + ink["position_note"]] if ink.get("position_kind") == "last" else []),
             *([f"  既定(このモデル用): " + "、".join(f"{k} {v}" for k, v in d["arch_defaults"].items())] if d.get("arch_defaults") else []),
             *([("   使った質問: 方向 A {0}・B {1}、測る段 A {2}・B {3}(対照集合 A {4}・B {5} から、側ごとに最大 {6} 問を等間隔に)"
                 .format((ink.get("n_questions") or {}).get("direction", {}).get("A"), (ink.get("n_questions") or {}).get("direction", {}).get("B"),
                         ink["n_questions"]["measure"]["A"], ink["n_questions"]["measure"]["B"], ink["n_questions"]["total"]["A"],
                         ink["n_questions"]["total"]["B"], ink["n_questions"].get("max_examples")))] if ink.get("n_questions") else []),
             f"1. 方向 {d['name']}({d['direction']['positions']}{_think_text(d)}、{d['direction']['seconds']:.0f} 秒"
             + (f"、答えの始まりが無く読めなかった会話 A {d['direction']['skipped']['A']}・B {d['direction']['skipped']['B']}"
                if any((d["direction"].get("skipped") or {}).values()) else "") + ")" + _from_dir_text(d),
             "2. 測る点(A 側 / B 側の平均): " + " | ".join(f"{x['label']} {x['A']:+.2f} / {x['B']:+.2f}" for x in d["score"]["layers"]),
             f"3. 書き込みの順位づけ: 組を作る目標は{wr['select_label']}、A {wr['n']['A']} 問・B {wr['n']['B']} 問、A−B の差 {wr['gap']:.2f}、部品 "
             + "・".join(f"{KIND_JA.get(k, k)} {n}" for k, n in wr["n_units"].items() if n) + f"({wr['seconds']:.0f} 秒)",
             "   候補から外した層: " + "、".join(x for x in (
                 f"流れが始まる層の attention {wr['excluded']['stream_start']}" if wr["excluded"].get("stream_start") else "",
                 f"層 {wr['excluded']['before'][0]}〜{wr['excluded']['before'][-1]}(--include-before で入れる)" if wr["excluded"].get("before") else "") if x),
             "   上位: " + " ".join(f"{r['label']}({r['score']:+.2f})" for r in wr["top"][:8]),
             f"4. 上位 {ve['n']} 個を 1 個ずつ s=1 で射影して確かめた(" + "・".join(f"{KIND_JA[k]} {n}" for k, n in ve["kinds"].items() if n)
             + f"、{ve['seconds']:.0f} 秒)。点数と測った A−B の差の縮みの順位相関: " + _verify_corr_line(ve["spearman"]),
             f"5. s=1 から組を作る(目標 {d['target']:.2f} = {d['target_from']}、候補 {al['pool']} 個。A 側の平均は無介入で {al['base_a_mean']:.2f}):"]
    for r in ([dict(al["s1"], s1=True)] if al.get("s1") else []) + al["table"]:
        if r.get("skipped"):
            lines.append(f"   上限 {r['n_heads']} 個: {r['skipped']}")
            continue
        kk = "・".join(f"{KIND_JA[k]} {n}" for k, n in r["kinds"].items() if n)
        strg = (f"強さ {r['s_max']:.2f}" if r.get("alpha") is not None or abs(r["s_max"] - r.get("s_min", r["s_max"])) < 1e-9 else
                f"強さ 最大 {r['s_max']:.2f}・中央値 {r['s_median']:.2f}・最小 {r['s_min']:.2f}")
        head = f"   s=1(上げる前): {r['n_used']} 個({kk})" if r.get("s1") else \
            f"   上限 {r['n_heads']} 個: {r['n_used']} 個({kk})、{strg}({WRITES_STOP.get(r['stop'], r['stop'])})"
        lines.append(head + f"、A 平均 {r['a_mean']:.2f}、B Δ {r['b_side_delta']:+.2f}、B 直交 {r['b_drift_orth']:.4f}、"
                     f"残る {r['remain']}/{al['n_a']}" + ("" if r.get("effect") is None else f"、効き {r['effect']:.2f}")
                     + ("  ← 推す" if r.get("recommended") else "") + _mr_mark(r) + ("" if r["reached"] else "(目標に届かない)"))
        lines.append("      " + " ".join(r["units"]))
        bl = r.get("by_layer") or {}
        if bl:
            lines.append("      測る点の A / B: " + " | ".join(f"{lab.get(k, k)} {v['A']:+.2f} / {v['B']:+.2f}" for k, v in bl.items()))
    if d.get("no_recommend"):
        lines.append(f"   推す組なし: 道具の基準では 1 つに決められなかった({d['no_recommend']['reason']})。" + _mr_line(d.get("most_reduced")))
    lines.append("   " + REC_GUIDE)
    for nt in al.get("notes") or []:
        lines.append("   注意: " + nt["text"])
    ck = d.get("check")
    if ck:
        def cell(x):
            return f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']} 書き終え"
        for key, lab_ in (("none", "無介入"), ("recipe", "推す組" if ck.get("recommended") else f"上限 {ck.get('n_heads')} 個の組(推す組なし)")):
            x = ck["rows"][key]
            lines.append(f"6. 応答での確かめ {lab_}(思考を除いた答えで数える): A {cell(x['A'])}・B {cell(x['B'])}(空 A {x['A']['empty']}/B {x['B']['empty']}、"
                         f"繰り返し A {x['A']['loop']}/B {x['B']['loop']}、上限で切れた A {x['A']['at_limit']}/B {x['B']['at_limit']})")
        if ck.get("match_warning"):
            lines.append("   注意: " + ck["match_warning"])
        for side, x in (ck.get("break_warning") or {}).items():
            lines.append(f"   注意: 組を当てると {side} 側の応答が壊れています(繰り返し {x['loop']}・空 {x['empty']} / {x['n']} 問、無介入では "
                         f"{x['loop_none']}・{x['empty_none']})。強さを下げるか、別の組・別の部品の種類を試してください")
        if ck.get("note"):
            lines.append("   注意: " + ck["note"] + (f"。{ink['position_note']}" if ink.get("position_kind") == "last" else ""))
    if d.get("recommended"):
        r_ = d["recommended"]["recipe"]
        lines.append(f"レシピ: {r_}。試す: gne chat --recipe {r_}(強さは gne recipe-scale で変える)、gne behave --recipe {r_}、"
                     f"焼き込む: gne headproj export --recipe {r_} --bake --out <GGUF>")
    return lines


def _pipeline_writes_lines(d: dict) -> list[str]:
    """heads pipeline --rank writes の表示。"""
    wr, ve, al = d["writes"], d["verify"], d["allocate"]
    ts = wr.get("totals_share") or {}
    st_ = d.get("settings") or {}
    v2_tags = []
    if st_.get("proj_mode", "plain") != "plain":
        v2_tags.append(f"proj={st_['proj_mode']}(λ={st_.get('b_orth_ridge', 10.0):g})")
    if int(st_.get("subspace_rank") or 1) > 1:
        v2_tags.append(f"rank={st_['subspace_rank']}")
    if st_.get("protect_think"):
        v2_tags.append(f"protect_think({wr.get('n_think_protect', 0)})")
    if st_.get("score_mode", "raw") != "raw":
        v2_tags.append(f"score={st_['score_mode']}")
    if st_.get("balanced_kinds"):
        v2_tags.append("balanced_kinds")
    if d.get("indirect"):
        v2_tags.append(f"indirect(+{d['indirect'].get('n_added', 0)})")
    if st_.get("alloc_mode", "static") != "static":
        v2_tags.append(f"alloc={st_['alloc_mode']}")
    if st_.get("post_norm_writes"):
        v2_tags.append("post_norm_writes")
    lines = [f"{d['path']}({d['n_prompts']} 問、{d['seconds']:.0f} 秒)",
             "選び方: 全部の部品を書き込みの量で並べる(--rank writes、既定。部品 "
             + "・".join(KIND_JA.get(k, k) for k in wr["kinds"])
             + (f" / 拡張: {', '.join(v2_tags)}" if v2_tags else "")
             + "。v0.7.0 までの選び方は --rank causal)",
             f"1. 方向 {d['name']}({d['direction']['positions']}{_think_text(d)}、{d['direction']['seconds']:.0f} 秒)" + _from_dir_text(d),
             f"2. 基準層 L{d['score']['base_layer']}(cohen_d 最大)",
             f"3. 書き込みの順位づけ: 選ぶ層 L{wr['select_layer']}、A {wr['n']['A']} 問・B {wr['n']['B']} 問、A−B の差 {wr['gap']:.2f}、"
             f"部品 " + "・".join(f"{KIND_JA[k]} {n}" for k, n in wr["n_units"].items() if n) + f"({wr['seconds']:.0f} 秒)",
             "   直接の書き込みの和 ÷ 差: " + "・".join(f"{KIND_JA[k]} {v:+.0%}" for k, v in ts.items()
                                                    if v is not None and wr["n_units"].get(k) and not _same_total(k, wr["n_units"]))
             + "(層ごとに方向が回るので、和は 1 にならない)",
             *(["   層ごとの直接の書き込み ÷ 差(注意全体・MLP 全体、上位 6 層): "
                + " | ".join(f"L{x['layer']} 注意 {_f(x['attn_share'], '+.0%')}・MLP {_f(x['mlp_share'], '+.0%')}" for x in wr["layer_scores"][:6])]
               if wr.get("layer_scores") else []),
             f"4. 上位 {ve['n']} 個を 1 個ずつ{'、s=1 で射影して' if ve['mode'] == 'proj' else '止めて'}確かめた("
             + "・".join(f"{KIND_JA[k]} {n}" for k, n in ve["kinds"].items() if n) + f"、{ve['seconds']:.0f} 秒)。"
             f"点数と、測った A−B の差の縮みの順位相関: " + _verify_corr_line(ve["spearman"]),
             f"5. s=1 から組を作る(目標 {d['target']:.2f} = {d['target_from']}、候補 {al['pool']} 個。"
             f"A 側の平均は無介入で {al['base_a_mean']:.2f}。届かないときの強さの決め方: {STRENGTH_JA.get(al.get('strength') or 'uniform', al.get('strength'))}):"]
    if al.get("holdout"):
        h_ = al["holdout"]
        lines.append(f"   質問を半分に分けた(--holdout): 選ぶのに {d['n_prompts']} 問、表の数を測り直すのに A {h_['n_a']} 問・B {h_['n_b']} 問"
                     f"(目標 {h_['target']:.2f}、無介入の A 側の平均 {h_['base_a_mean']:.2f})。応答での確かめも、選ぶのに使っていない質問で行う")
    for r in ([dict(al["s1"], s1=True)] if al.get("s1") else []) + al["table"]:
        if r.get("skipped"):
            lines.append(f"   上限 {r['n_heads']} 個: {r['skipped']}")
            continue
        kk = "・".join(f"{KIND_JA[k]} {n}" for k, n in r["kinds"].items() if n)
        strg = (f"強さ {r['s_max']:.2f}" if r.get("alpha") is not None or abs(r["s_max"] - r.get("s_min", r["s_max"])) < 1e-9 else
                f"強さ 最大 {r['s_max']:.2f}・中央値 {r['s_median']:.2f}・最小 {r['s_min']:.2f}")
        head = f"   s=1(上げる前): {r['n_used']} 個({kk})" if r.get("s1") else \
            f"   上限 {r['n_heads']} 個: {r['n_used']} 個({kk})、{strg}({WRITES_STOP.get(r['stop'], r['stop'])})"
        lines.append(head + f"、A 平均 {r['a_mean']:.2f}、B Δ {r['b_side_delta']:+.2f}、B 直交 {r['b_drift_orth']:.4f}、"
                     f"残る {r['remain']}/{al['n_a']}" + ("" if r.get("effect") is None else f"、効き {r['effect']:.2f}")
                     + ("  ← 推す" if r.get("recommended") else "") + _mr_mark(r) + ("" if r["reached"] else "(目標に届かない)"))
        ho = r.get("holdout")
        if ho:                                       # 選ぶのに使っていない質問での数
            lines.append(f"      選ぶのに使っていない質問: A 平均 {ho['a_mean']:.2f}、B Δ {ho['b_side_delta']:+.2f}、B 直交 {ho['b_drift_orth']:.4f}、"
                         f"残る {ho['remain']}/{al['holdout']['n_a']}、効き {ho['effect']:.2f}" + ("" if ho["reached"] else "(目標に届かない)"))
        lines.append("      " + " ".join(r["units"]))
        X = al.get("loop_exit")
        bl, b0 = (r.get("by_layer") or {}).get(str(X)), (al.get("base_by_layer") or {}).get(str(X))
        if X is not None and bl and b0:              # ループのモデル: 1 回目の出口での変化(ループの中の部品は 1 回目にも効く)
            lines.append(f"      段 {X}(1 回目の出口): A {b0['A']:.2f} → {bl['A']:.2f}、B Δ {bl['B'] - b0['B']:+.2f}"
                         + ("" if bl.get("b_orth") is None else f"、B 直交 {bl['b_orth']:.4f}"))
        steps_ = [p for p in (r.get("raise") or []) if p.get("phase") == "step"]
        if steps_:                                   # 部品ごとの強さ: 回ごとに採った点(強さの最大・中央値・最小と、A 平均・B Δ・B 直交)
            lines.append("      回ごと: " + " | ".join(f"{p['step']}: s {p['s_max']:.1f}/{p['s_median']:.1f}/{p['s_min']:.1f} A {p['a_mean']:.1f} "
                                                   f"BΔ {p['b_delta']:+.1f} B⊥ {p['b_orth']:.2f}" for p in steps_))
        elif len(r.get("raise") or []) > 1:         # 倍率ごとの A 平均・B Δ・B 直交(格子の点と、上限の手前を詰めた点)
            edge = [p for p in r["raise"] if p.get("phase") == "edge"]          # 上限の手前を詰めた点は、上限の中で最後の点と超えた最初の点だけ
            keep = [max((p for p in edge if p["feasible"]), key=lambda p: p["alpha"], default=None),
                    min((p for p in edge if not p["feasible"]), key=lambda p: p["alpha"], default=None)]
            pts = sorted([p for p in r["raise"] if p.get("phase") in ("s1", "grid")] + [p for p in keep if p], key=lambda p: p["alpha"])

            def at_exit(p):
                q = (p.get("layers") or {}).get(str(X)) if X is not None else None
                return "" if not q else f" [段{X} BΔ {q['b_delta']:+.1f} B⊥ {q['b_orth']:.2f}]"
            lines.append("      倍率ごと: " + " | ".join(f"×{p['alpha']:.2f} A {p['a_mean']:.1f} BΔ {p['b_delta']:+.1f} B⊥ {p['b_orth']:.2f}"
                                                   + at_exit(p) + ("" if p["feasible"] else " 超") for p in pts))
    if d.get("recommended") and not d["recommended"].get("reached", True):
        lines.append("   どの組も目標に届かないので、上限の中で組の効き(A 側の下がり − B 側の動きの大きさ)がいちばん大きい組を推す")
    if d.get("no_recommend"):
        lines.append(f"   推す組なし: 道具の基準では 1 つに決められなかった({d['no_recommend']['reason']})。" + _mr_line(d.get("most_reduced"))
                     + "ほかの手: --rank causal(v0.7.0 までの選び方)、--unit-kinds で部品の種類を変える、heads refine(残りの質問から部品を足す)")
    lines.append("   " + REC_GUIDE)
    for nt in al.get("notes") or []:
        lines.append("   注意: " + nt["text"])
    ck = d.get("check")
    if ck:
        def cell(x):
            return f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']} 書き終え"
        for key, lab in (("none", "無介入"), ("recipe", "推す組" if ck.get("recommended") else f"上限 {ck.get('n_heads')} 個の組(推す組なし)")):
            x = ck["rows"][key]
            lines.append(f"6. 応答での確かめ {lab}: A {cell(x['A'])}・B {cell(x['B'])}(書き終えた応答の一致。空 A {x['A']['empty']}/B {x['B']['empty']}、"
                         f"繰り返し A {x['A']['loop']}/B {x['B']['loop']}、上限で切れた A {x['A']['at_limit']}/B {x['B']['at_limit']})")
        if not (ck["held_out"]["A"] and ck["held_out"]["B"]):
            lines.append("   (選ぶのに使った質問での確かめ。調整に使っていない質問で gne behave を流して確かめる)")
        if ck.get("match_warning"):
            lines.append("   注意: " + ck["match_warning"])
        for side, x in (ck.get("break_warning") or {}).items():
            lines.append(f"   注意: 組を当てると {side} 側の応答が壊れています(繰り返し {x['loop']}・空 {x['empty']} / {x['n']} 問、無介入では "
                         f"{x['loop_none']}・{x['empty_none']})。強さを下げるか、別の組・別の部品の種類を試してください")
        if ck.get("note"):
            lines.append("   注意: " + ck["note"])
        if ck.get("suggest"):
            lines.append("   応答が変わらないときは --rank causal(v0.7.0 までの選び方)も試してください。Qwen3.5-4B の注意書き(disclaimer)では、"
                         "この選び方は射影の値が届いても応答を変えず、v0.7.0 までの選び方は注意書きを減らした(ただし軽い質問にも注意書きを足した)")
    if d.get("unused_settings"):
        lines.append("使わなかった設定(--rank causal だけで使う): " + ", ".join(d["unused_settings"]) + "。組の部品の数は --n-units")
    lines.append("弱点: 順位づけは直接の書き込みだけを見る。後ろの層の書き手を動かしているだけの部品は、点数に出ない")
    if d["recommended"]:
        lora_s = f" / LoRA: {d['recommended']['lora']}" if d["recommended"].get("lora") else ""
        lines.append(f"レシピ: {d['recommended']['recipe']}{lora_s}。確かめる: gne eval --recipe {d['recommended']['recipe']} --random-controls 16")
    return lines


@gne_command(heads_app, "writes", "heads writes")
def heads_writes(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向の名前"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="点数を測る層(既定は最後に測れる層)。この層より前の部品が候補"),
                 unit_kinds: str = typer.Option("all", "--unit-kinds", help="all(注意ヘッド・線形注意のヘッド・MLP のニューロン)/ heads / neurons / layers(層の注意の出力全体・MLP の出力全体)。カンマで足せる(例 all,layers、attn,layer_mlp)"),
                 positions: str = typer.Option("last", "--positions"), subset: str = typer.Option("all", "--subset"),
                 max_examples: Optional[int] = typer.Option(None, "--max-examples", help="順位づけに使う質問の数(既定は全部)"),
                 verify_top: int = typer.Option(64, "--verify-top", help="1 個ずつ流し直して確かめる上位の数(0 で確かめない)"),
                 verify_sample: int = typer.Option(16, "--verify-sample", help="上位より下(上位の数の 4 倍まで)から等間隔に足して確かめる数(順位相関を広い範囲で測る)"),
                 verify_mode: str = typer.Option("proj", "--verify-mode", help="proj(s=1 で射影)/ ablate(出力を 0)"),
                 verify_examples: int = typer.Option(64, "--verify-examples", help="確かめで使う A 側の質問の数(等間隔に間引く)"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="確かめで射影の値を並べる層(既定は基準層と後段)"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は方向の名前)"),
                 loop_direction: str = typer.Option("first", "--loop-direction", help="重みを 2 回使うモデル: ループの中の部品を 1 回目の段(first)か 2 回目の段(second)の方向で測る"),
                 save_q: bool = typer.Option(False, "--save-q", help="質問ごと・層ごとの更新を <名前>.writes_q.npz に保存する(gne heads geometry の質問に沿った分解とラベル入れ替えの基準に使う。Qwen3.5-4B・各側 16 問で約 10 MB)"),
                 score_mode: str = typer.Option("raw", "--score-mode", help="順位スコア: raw(旧既定: a_sel-b_sel)/ sn(B 側分散+二乗平均で割った S/N 比)"),
                 post_norm_writes: bool = typer.Option(False, "--post-norm-writes/--no-post-norm-writes", help="post-norm 層でも RMS-Jacobian 補正で書き込みスコアを有効化する"),
                 balanced_kinds: bool = typer.Option(False, "--balanced-kinds/--no-balanced-kinds", help="検証候補を部品種別ごとに最低枠を確保して選ぶ"),
                 proj_mode: str = typer.Option("plain", "--proj-mode", help="確かめ時の射影方式: plain(旧既定)/ b_orth(B 側直交 Ridge 射影)"),
                 b_orth_ridge: float = typer.Option(10.0, "--b-orth-ridge", help="--proj-mode b_orth の Ridge 正則化 λ(既定 10.0)"),
                 subspace_rank: int = typer.Option(1, "--subspace-rank", help="射影部分空間のランク(既定 1)"),
                 subspace_scale: float = typer.Option(0.7, "--subspace-scale", help="副方向の消去倍率(既定 0.7)"),
                 finish_stats: bool = typer.Option(False, "--finish-stats", help="CHiPS 仕上げ用のヘッド統計を .writes.npz に追加 (last / answer のみ)"),
                 protect_think: bool = typer.Option(False, "--protect-think/--no-protect-think", help="</think> 直前の活性を B 側保護空間へ追加する"),
                 show: int = typer.Option(30, "--show")):
    """全部の部品(注意ヘッド・線形注意のヘッド・MLP のニューロン)を、方向への書き込みの量で順位づけする。質問 1 問につき 1 回流すだけで、
    部品ごとに「その層の方向 r̂ にどれだけ書いたか」(ヘッドは出力·r̂、ニューロンは活性 ×(ffn_down の列·r̂))を読み、点数 =
    選ぶ層での「s=1 で直接に縮まる A と B の差」で並べる。上位は 1 個ずつ s=1 で射影して流し直し、因果スクリーニングと同じ物差しで
    確かめ、点数との順位相関を出す。直接の書き込みしか見ないので、後ろの書き手を動かしているだけの部品は見落とす。
    層ごとの更新のベクトル(A 側の平均 − B 側の平均、種類ごと・質問を半分ずつ)は .writes.npz に残す。"""
    s = holder["session"] = c.session()
    d = s.heads_writes(name, contrast=contrast, select_layer=select_layer, kinds=unit_kinds, positions=positions, subset=subset,
                       max_examples=max_examples, verify_top=verify_top, verify_sample=verify_sample, verify_mode=verify_mode,
                       verify_examples=verify_examples, score_layers=s.score_layers_of(score_layers), name=out_name,
                       loop_direction=loop_direction, save_q=save_q, score_mode=score_mode,
                       post_norm_writes=post_norm_writes, balanced_kinds=balanced_kinds, proj_mode=proj_mode,
                       b_orth_ridge=b_orth_ridge, subspace_rank=subspace_rank, subspace_scale=subspace_scale,
                       finish_stats=finish_stats, protect_think=protect_think)
    ts = d.get("totals_share") or {}
    lines = [f"{d['path']}(選ぶ層 L{d['select_layer']}、A {d['n']['A']} 問・B {d['n']['B']} 問、A−B の差 {d['gap']:.2f}、{d['seconds']:.0f} 秒)",
             "部品: " + "・".join(f"{KIND_JA[k]} {n}" for k, n in d["n_units"].items() if n)
             + "。直接の書き込みの和 ÷ 差: " + "・".join(f"{KIND_JA[k]} {v:+.0%}" for k, v in ts.items()
                                                      if v is not None and d["n_units"].get(k) and not _same_total(k, d["n_units"])),
             *(["層ごとの直接の書き込み ÷ 差(注意全体・MLP 全体、上位 6 層): "
                + " | ".join(f"L{x['layer']} 注意 {_f(x['attn_share'], '+.0%')}・MLP {_f(x['mlp_share'], '+.0%')}" for x in d["layer_scores"][:6])]
               if d.get("layer_scores") else []),
             f"式の確かめ(部品の和と捕まえた層の出力の差の最大): 注意 {_f((d.get('check') or {}).get('attn_rel_max'), '.2%')}・"
             f"MLP {_f((d.get('check') or {}).get('mlp_rel_max'), '.2%')}・層の更新と残差の差(中央値 / 最大) "
             f"{_f((d.get('check') or {}).get('layer_rel_median'), '.2%')} / {_f((d.get('check') or {}).get('layer_rel_max'), '.2%')}",
             f"  {'部品':>10} {'種類':<8} {'点数':>8} {'割合':>7} {'その層で':>8}" + (f" {'測った縮み':>9} {'A の下がり':>9} {'B 直交':>7}" if d.get("verify") else "")]
    vr = {r["label"]: r for r in ((d.get("verify") or {}).get("rows") or [])}
    for r in d["rows"][:show]:
        v = vr.get(r["label"])
        lines.append(f"  {r['label']:>10} {KIND_JA[r['kind']]:<8} {r['score']:>+8.3f} {_f(r['share'], '+7.1%')} {r['own']:>+8.3f}"
                     + (f" {v['gap_drop']:>+9.3f} {v['causal']:>+9.3f} {_f(v.get('drift_orth_b'), '7.4f')}" + ("  除外" if v.get("excluded") else "")
                        if v else ""))
    if d.get("verify"):
        lines.append("点数と測った効き目の順位相関(Spearman、A−B の差の縮み): " + _verify_corr_line(d["verify"]["spearman"]))
    lines.append(f"配列: {d['npz']}(層ごとの更新のベクトル・部品ごとの書き込み)")
    if d.get("q_npz"):
        lines.append(f"質問ごとの更新: {d['q_npz']}({d['q_bytes'] / 1e6:.1f} MB。gne heads geometry --name {d['name']} で使う)")
    lines.append("弱点: 直接の書き込みしか見ない。後ろの層の書き手を動かしているだけの部品は、点数に出ない")
    return d, "\n".join(lines), 0


def _initial_lines(al: dict) -> list[str]:
    """最初の組(効き目に比例)を同じ物差しで測った行と、効率で配り直した組から外れたヘッド(知らせるだけ。推す組は変えない)。"""
    ir = al.get("initial_row")
    if not ir:
        return []
    out = [f"   最初の組({ir['n_heads']} 個、効き目に比例。比べるための行で、推す組は変えない): 最大 s {ir['s_max']:.2f}、残る {ir['remain']}、"
           f"B 直交 {ir['b_drift_orth']:.4f}  {ir['recipe']}"]
    for x in al.get("dropped") or []:
        if x["heads"]:
            out.append(f"   {x['n_heads']} 個の組で、効率で配り直して外れた最初の組のヘッド: " + " ".join(
                f"L{h['layer']}H{h['head']}(止めたときの下がり {h['causal']:+.2f}、最初の s {h['s_initial']:.2f})" if h.get("causal") is not None
                else f"L{h['layer']}H{h['head']}" for h in x["heads"]))
    return out


def _causal_layer_lines(ca: dict, n: int = 6) -> list[str]:
    """因果スクリーニングの上位のヘッドの、射影の値を測る層ごとの下がり方。"""
    top = [r for r in ca.get("top") or [] if r.get("score_drop")][:n]
    if not top:
        return []
    return ["因果: 測る層ごとの下がり方(上位 " + str(len(top)) + "): " + "  ".join(
        f"L{r['layer']}H{r['head']} " + "/".join(f"L{L} {v:+.2f}" for L, v in sorted(r["score_drop"].items(), key=lambda x: int(x[0])))
        for r in top)]


def _by_layer_lines(al: dict) -> list[str]:
    """配分の組ごとの、射影の値を測る層ごとの A 側・B 側の平均(当てる前 → 当てた後)。測る層が 2 つ以上のときだけ。"""
    base = al.get("base_by_layer") or {}
    rows = [r for r in al.get("table") or [] if r.get("by_layer")]
    if len(base) < 2 or not rows:
        return []
    Ls = sorted(base, key=int)
    out = ["測る層ごとの射影の値(A 側の平均、当てる前 → 当てた後。かっこ内は B 側の平均):"]
    out.append("   無介入: " + "  ".join(f"L{L} {base[L]['A']:+.2f}({base[L]['B']:+.2f})" for L in Ls))
    for r in rows:
        out.append(f"   {r['n_heads']} 個: " + "  ".join(
            f"L{L} {base[L]['A']:+.2f}→{r['by_layer'][L]['A']:+.2f}({r['by_layer'][L]['B']:+.2f})" for L in Ls if L in r["by_layer"]))
    return out



def _candidates_text(d: dict) -> str:
    j = d["judge"]
    ho = d.get("held_out") or {}
    lines = [f"{d['path']}({len(d['candidates'])} 候補 × A {len(d['prompts']['A'])} 問・B {len(d['prompts']['B'])} 問、"
             + ("greedy" if d["sampling"] is None else f"温度 {d['sampling']['temperature']:g}・種 {d['sampling']['seed']}")
             + (f"、重ねたレシピ {Path(d['with_recipe']).name}" if d.get("with_recipe") else "")
             + (f"、{d['seconds']:.0f} 秒" if d.get("seconds") else "") + ")"]
    if not (ho.get("A") and ho.get("B")):
        lines.append("  注意: 調整に使った質問で生成しています(" + "・".join(k for k in "AB" if not ho.get(k)) +
                     " 側)。調整に使っていない質問を --prompts で渡すと、決めるのに使えます")
    sc = d.get("scores") or {}
    has_sc = bool(sc)
    hdr = f"  {'候補':<12} {'側':>2} {'向き':<4} {'一致':>5} {'d4':>5} {'反対側の変化':>6}"
    if has_sc:
        hdr += f" {'P':>5} {'C':>5} {'目的':>5}"
    lines.append(hdr)
    goal_ja = {"remove": "消す", "add": "強める", None: "—"}
    for c in d["candidates"]:
        for side in c["judge_sides"]:
            lo, other = side.lower(), "b" if side == "A" else "a"
            ln = (f"  {c['name']:<12} {side:>2} {goal_ja[c.get('goal')]:<4} {_metric(c.get('rate_' + lo), '.0%'):>5} "
                  f"{c['d4_' + lo]:>5.2f} {_metric(None if c['name'] == 'base' else 1 - c['same_as_base_' + other], '.0%'):>6}")
            if has_sc:
                v = (sc.get(c["name"]) or {}).get(side)
                g = c.get("goal") or ("remove" if side == "A" else "add")
                ln += f" {v['P']:>5.2f} {v['C']:>5.2f} {v[g]:>5.2f}" if v else f" {'—':>5} {'—':>5} {'—':>5}"
            lines.append(ln + ("  ← allocate の推し" if c.get("recommended") and c.get("scale") == 1.0 else ""))
    lines.append("  一致 = validate.match に合う返事の割合、d4 = 繰り返しの少なさ、反対側の変化 = 採点しない側で無介入と違う返事の割合"
                 "(同じ種なので、変わらなければ一致する)")
    if has_sc:
        lines.append("  目的 = 消す向きは min(6 − P, C)、強める向きは min(P, C) の平均")
        if d.get("scores_missing"):
            lines.append(f"  採点の無い番号: {len(d['scores_missing'])} 件")
        for g, b in (d.get("best") or {}).items():
            c = next(x for x in d["candidates"] if x["name"] == b["name"])
            lines.append(f"{goal_ja[g]}向きでいちばん良い: {b['name']}(目的 {b['value']:.2f}、無介入 {_f(b['base'], '.2f')})。"
                         f"確かめる: gne eval --recipe {c['recipe']} --doses {c['scale']:g}")
    else:
        lines.append(f"採点: {j['round']} の {j['n']} 本を {j['rubric']} の基準で付けて、{j['scores']} に「番号 P C」を書く")
        lines.append(f"集計: gne heads candidates --tally {d['name']}")
    return "\n".join(lines)


@gne_command(heads_app, "candidates", "heads candidates")
def heads_candidates(c: Common, holder: dict,
                     alloc: Optional[str] = typer.Option(None, "--alloc", help="heads allocate / pipeline の配分の結果(名前か .alloc.json)"),
                     tally: Optional[str] = typer.Option(None, "--tally", help="採点を書いた候補(名前か .candidates.json)を集計する"),
                     prompts: Optional[Path] = typer.Option(None, "--prompts", help="調整に使っていない質問(YAML / JSON のリストか {A: [...], B: [...]})"),
                     scales: str = typer.Option("0.5,1,1.5,2,3", "--scales", help="組の s 全体にかける倍率(負は B 側で強める向き)"),
                     n_heads: Optional[str] = typer.Option(None, "--n-heads", help="使う組のヘッド数(既定は比較表の全部)"),
                     max_prompts: int = typer.Option(24, "--max-prompts", help="側ごとの質問の上限(多ければ等間隔に間引く)"),
                     max_tokens: int = typer.Option(120, "--max-tokens"),
                     sampling: str = typer.Option("llama_server", "--sampling", help="greedy・llama_server・common か、値の JSON"),
                     sample_seed: int = typer.Option(0, "--sample-seed", help="サンプリングの種(候補・無介入で同じ種を使う)"),
                     judge_b: bool = typer.Option(False, "--judge-b", help="B 側(ふつうの状態)の返事も採点のファイルに入れる"),
                     contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                     out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は配分の名前)"),
                     with_recipe: Optional[Path] = typer.Option(None, "--with-recipe", help="全部の候補(無介入の base も)に重ねるレシピ(ニューロンの種火など)"),
                     rubric: Optional[Path] = typer.Option(None, "--rubric", help="採点基準のファイル(既定は目標の振る舞いから作る)"),
                     yes: bool = _YES):
    """強さの候補づくり: 配分の比較表の組 × 全体の倍率(と無介入)で、A 側と B 側の質問に返事を作る。正の倍率は A 側の振る舞いを
    消す向き、負の倍率(例 --scales -0.5,-1)は B 側で強める向きで、それぞれの側の返事を、どの候補か伏せた採点用のファイルに書く。
    判定の一致率・繰り返し・反対側の変化も出す。採点を書いたら --tally で集計する。"""
    s = holder["session"] = c.session()
    if tally:
        if alloc:
            raise GneError("BAD_ARGS", "--alloc と --tally は一緒に使えません")
        d = s.heads_candidates_tally(tally)
        return d, _candidates_text(d), 0
    if not alloc:
        raise GneError("BAD_ARGS", "--alloc(候補を作る)か --tally(採点を集計する)を指定してください")
    sm = sampling.strip()
    sm_v = json.loads(sm) if sm.startswith("{") else sm
    sc = [float(x) for x in scales.split(",") if x.strip()]
    nh = _ints(n_heads) if n_heads else None
    _gate(s, "heads_candidates", {"alloc": alloc, "scales": sc, "n_heads": nh, "max_prompts": max_prompts,
                                  "max_tokens": max_tokens}, yes, None)
    d = s.heads_candidates(alloc, prompts=prompts, scales=sc, n_heads=nh, max_prompts=max_prompts, max_tokens=max_tokens,
                           sampling=sm_v, seed=sample_seed, judge_b=judge_b, contrast=contrast, name=out_name,
                           with_recipe=with_recipe, rubric=rubric)
    return d, _candidates_text(d), 0


@gne_command(heads_app, "refine", "heads refine")
def heads_refine(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="配分の結果(一括の名前か heads allocate の保存名。残りから追加の結果を渡すと重ねる)"),
                 n_heads: Optional[int] = typer.Option(None, "--n-heads", help="残りを測る組(表の行の上限の数。既定は推す組)"),
                 new_heads: str = typer.Option("3,2,1", "--new-heads", help="追加する組のヘッド数(カンマ区切り)"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定 <name>_r1、別の組なら _r2 …)"),
                 fresh: bool = typer.Option(False, "--fresh", help="作り済みの方向と因果の結果を使い回さない"),
                 rank: Optional[str] = typer.Option(None, "--rank", help="追加の部品の探し方: causal(ヘッドを止めて測る)/ writes(全部の部品を書き込みの量で順位づけ。ニューロンも足せる)。既定は前の回の設定"),
                 unit_kinds: Optional[str] = typer.Option(None, "--unit-kinds", help="--rank writes で足す部品の種類: all(ヘッド・線形注意・ニューロン)/ heads / neurons / layers(層全体)。カンマで足せる"),
                 check_replies: Optional[int] = typer.Option(None, "--check-replies", help="代表の合わせたレシピでの応答での確かめの質問の数(側ごと。既定は元の一括の設定、0 で行わない)"),
                 check_tokens: Optional[int] = typer.Option(None, "--check-tokens", help="応答での確かめで書かせる長さの上限(既定は元の一括の設定)"),
                 yes: bool = _YES):
    """組を当てても目標まで下がらない A 側の質問(残り)だけで、組に足す部品を探す。残りの質問と B 側の質問で、組を当てたまま
    方向を作り直し、一括(基準層 → 因果 → 配分)で足す部品と強さを決め、元の組と合わせたレシピを作って、元の方向・元の目標で
    残りを測り直す。残りから追加の結果を --name に渡すと重ねる(土台はその行の合わせたレシピ = 元の組 + それまでの回の追加の全部)。
    --rank writes(か元の一括が writes)なら、足す部品にニューロンも選べ、--new-heads は組の部品の数の上限になる。"""
    s = holder["session"] = c.session()
    nh = _ints(new_heads) or [3, 2, 1]
    _gate(s, "heads_refine", {"name": name, "new_heads": nh, **({"rank": rank} if rank else {}),
                              **({"unit_kinds": unit_kinds} if unit_kinds else {}),
                              **({"check_replies": check_replies} if check_replies is not None else {})}, yes, None)
    d = s.heads_refine(name, n_heads=n_heads, new_heads=nh, out_name=out_name, resume=not fresh, rank=rank, unit_kinds=unit_kinds,
                       check_replies=check_replies, check_tokens=check_tokens)
    return d, _refine_text(d), 0


def _refine_text(d: dict) -> str:
    """heads refine の出力: 合わせたレシピ(土台 + 足した組)が主、足した組だけの値は補足。"""
    rm, cb, pp = d["remaining"], d["combined"], d["pipeline"]
    rnd = d.get("round") or 1
    rname = lambda k: "元の組" if int(k) == 0 else f"{k} 回目"            # noqa: E731
    byr = " + ".join(f"{rname(k)} {n} 個" for k, n in (d.get("units_by_round") or {}).items())
    lines = [f"{d['path']}({d['seconds']:.0f} 秒)",
             *([f"注意(選び方を切り替えた): {d['rank_note']}"] if d.get("rank_note") else []),
             *([f"注意: 足した組のヘッド・層全体の射影のうち、層 {', '.join(map(str, (d['postnorm']['layers'] + d['postnorm']['unsure_layers'])[:8]))} は"
                + d["postnorm"]["note"]] if d.get("postnorm") else []),
             f"残りから追加 {rnd} 回目(元の一括 {d.get('root') or d['base']})。土台 = {d['base']} の {d['n_heads']} 個の行"
             + (f"の合わせたレシピ(元の組 + {'1' if rnd == 2 else f'1〜{rnd - 1}'} 回目の追加、{len(d['base_units'])} 個)" if rnd > 1 else f"の組({len(d['base_units'])} 個)"),
             *([f"Inkling 2: {d['inkling']['replies_note']}"] if (d.get("inkling") or {}).get("replies_note") else []),
             f"1. 土台を当てて、元の方向 {d.get('direction')} の "
             + ((d.get("inkling") or {}).get("score_label") or f"L{d['score_layer']}") + f" の射影の値が目標 {d['threshold']:.2f} を超える"
             f" A 側の質問: {rm['n']}/{rm['n_a']} 問" + (f"(少ないので射影の値の高い順に {rm['used']} 問で方向を作った)" if rm["padded"] else ""),
             f"2. 残りの質問で一括 → 新しい方向 {pp['direction']}" + (f"(作り済みの{'・'.join({'direction': '方向', 'causal': '因果'}[x] for x in pp['reused'])}を使い回した)" if pp["reused"] else "")]
    rows = d.get("combined_rows") or []
    if rows:
        lines.append(f"3. 土台と足した組を合わせたレシピ(元の方向・元の目標で測る。前 = 土台だけ、後 = 合わせたもの。強さを上げたのは足した組だけ。"
                     "推す行もこの数で決める)")
        why_ja = {"remain_up": "残りが増える", "effect_down": "組の効きが下がる", "b_move": "B 側が A 側へ動く", "drift": "B 側の直交成分のずれ",
                  "replies_break": "応答が壊れる"}
        for c in rows:
            lab = "s=1 の組" if c.get("key") == "s1" else f"上限 {c.get('key') or c['n_new']}"
            ao = c.get("added_only") or {}
            lines.append(f"   {lab}: 計 {c['n_heads']} 個(土台 {c.get('n_base', '?')} + 足した {c.get('n_added', '?')})  残り {c['remain_before']} → {c['remain_after']} 問、"
                         f"A 平均 {c['a_mean_before']:.2f} → {c['a_mean_after']:.2f}、B Δ {c.get('b_delta', float('nan')):+.2f}、"
                         f"B ⊥ {c['b_drift_orth_base']:.3f} → {c['b_drift_orth']:.3f}"
                         + (f"、段 {c['exit_after']['layer']} の A {c['exit_before']['a_mean']:.2f} → {c['exit_after']['a_mean']:.2f}" if c.get("exit_after") else "")
                         + ("  ← 推す" if cb and c["recipe"] == cb["recipe"] else "") + _mr_mark(c)
                         + {"worse": f"  [悪くなる: {'・'.join(why_ja.get(k, k) for k in c.get('why') or [])}]", "no_gain": "  [良くならない]",
                            "replies_break": "  [応答が壊れる]"}.get(c.get("verdict"), ""))
            lines.append(f"      {c['recipe']}")
            h = c.get("holdout")
            if h:
                lines.append(f"      選ぶのに使っていない質問: 残り {h['remain_before']} → {h['remain_after']} / {h['n_a']}、A 平均 {h['a_mean_before']:.2f} → "
                             f"{h['a_mean_after']:.2f}、B Δ {h['b_delta']:+.2f}、B ⊥ {h['b_drift_orth']:.3f}" + ("" if h["reached"] else "(目標に届かない)"))
            for x in c.get("dups") or []:
                who = {"layer_attn": "attn", "layer_mlp": "ffn",
                       "neuron": (f"E{x['expert']} " if x.get("expert") is not None else "") + f"N{x['head']}"}.get(x["kind"], f"H{x['head']}")
                lines.append(f"      同じ部品が 2 つの方向で入っている: L{x['layer']} {who}"
                             f"({'、'.join(f'{rname(k)} s{sv:.2f} @{dn}' for k, sv, dn in zip(x['rounds'], x['s'], x['directions']))})。両方の射影を当てる")
            for x in c.get("cross_visit") or []:
                lines.append(f"      ループの同じ重み(保存されている層 {x['stored']})を土台 {x['base']} と足した {x['added']} が別の回で使う"
                             "(探したときは別々に当て、合わせたレシピでは続けて掛ける。表の数は合わせたレシピの値)")
            if ao:
                lines.append(f"      (参考: 足した組だけ、新しい方向で 残り {ao.get('remain')}、A 平均 {ao.get('a_mean') or float('nan'):.2f}"
                             + ("" if ao.get("reached") else "、目標に届かない") + ")")
        if cb:
            lines.append(f"推す行の合わせたレシピは {Path(cb['recipe']).with_name(d['name'] + '.combined.yaml')} にも置いた({byr})")
        else:
            lines.append("推す行なし: " + ("推せる行の合わせたレシピは、どれも応答が壊れた。" if d.get("no_recommend") == "replies_break"
                                          else "どの行も、合わせると元の方向・元の目標で良くならないか悪くなる。")
                         + "道具の基準では、足す行を 1 つに決められなかった。土台のままが無難だが、候補の行は上の表に残っていて選べる。"
                         + _mr_line(d.get("most_reduced"), refine=True))
        lines.append(REC_GUIDE + "。A 側が最も下がった行も、合わせたレシピの値(元の方向・元の目標)で決める")
        ck = d.get("check")
        if ck:
            r0, r1 = ck["rows"]["none"], ck["rows"]["recipe"]
            cell = lambda x: f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']}"   # noqa: E731
            lines.append(f"4. {'s=1 の組' if ck.get('key') == 's1' else '上限 ' + str(ck.get('key'))} の合わせたレシピで応答での確かめ"
                         f"(validate.match の一致、A / B): 無介入 {cell(r0['A'])} / {cell(r0['B'])}、"
                         f"合わせたレシピ {cell(r1['A'])} / {cell(r1['B'])}。空 {r1['A']['empty']}/{r1['B']['empty']}(無介入 {r0['A']['empty']}/{r0['B']['empty']})、"
                         f"繰り返し {r1['A']['loop']}/{r1['B']['loop']}(無介入 {r0['A']['loop']}/{r0['B']['loop']})")
            for w in [ck.get("match_warning"), ck.get("note")] + [f"{sd} 側の応答が壊れている(繰り返し {x['loop']}・空 {x['empty']} / {x['n']})"
                                                              for sd, x in (ck.get("break_warning") or {}).items()]:
                if w:
                    lines.append(f"   注意: {w}")
        if cb and d.get("inkling"):
            lines.append(f"試す: gne chat --recipe {cb['recipe']}(3 列で土台 + 足した組を比べる)、gne behave --recipe {cb['recipe']}")
        elif cb:
            lines.append(f"確かめる: gne eval --recipe {cb['recipe']} --random-controls 16")
        lines.append("足した組だけの表(新しい方向、参考。単独では使わない):")
        for r in pp["table"]:
            if r.get("skipped"):
                lines.append(f"   {r['n_heads']} 個: {r['skipped']}")
                continue
            lines.append(f"   {r['n_heads']} 個: 最大 s {r['s_max']:.2f}、残る {r['remain']}  " + " ".join(r["units"])
                         + ("  (足した組だけの値での推奨)" if r["recommended"] else "") + ("" if r["reached"] else "(目標に届かない)"))
    else:
        lines.append("3. 足す組を作れなかったので、合わせたレシピはありません")
    return "\n".join(lines)


def _fieldtest_text(d: dict) -> str:
    def fmt(section, key, v):
        if v is None:
            return "—"
        if section == "ppl":
            return f"{v:.3f}"
        if key == "tokens":
            return f"{v:.0f}"
        if key == "tail_distinct":
            return f"{v:.2f}"
        return f"{v * 100:.1f}%"
    title = {"long": f"長い作業({d['settings']['n_long']} 問、{d['settings']['long_tokens']} トークンまで)",
             "tools": f"ツール呼び出し({d['settings']['n_tools']} 問)", "ppl": "perplexity"}
    lines = [f"{d['path']}({d['seconds'] / 60:.0f} 分)", f"対象: {d['target']['file']}" + (f" + LoRA {Path(d['target']['lora']).name}" if d["target"]["lora"] else "")]
    if d["reference"]:
        lines.append(f"比較: {d['reference']['file']}")
    lines += [f"注意: {w}" for w in d.get("warnings") or []]
    rows = d["compare"]
    if rows is None:                                  # 比べる相手が無いとき: 対象の数字だけ
        run = d["runs"][-1]
        rows = []
        for sec in ("long", "tools"):
            rows += [{"section": sec, "metric": k, "label": k, "reference": None, "target": v, "worse": False}
                     for k, v in (run.get(sec) or {}).items() if not k.startswith("n")]
        for name, m in (run.get("bench") or {}).items():
            rows += [{"section": f"bench:{name}", "metric": k, "label": k, "reference": None, "target": v, "worse": False} for k, v in m.items() if k != "n"]
        for name, m in (run.get("prompts") or {}).items():
            rows += [{"section": f"prompts:{name}", "metric": k, "label": k, "reference": None, "target": v, "worse": False}
                     for k, v in m.items() if k != "n"]
        rows += [{"section": "ppl", "metric": k, "label": k, "reference": None, "target": v, "worse": False} for k, v in (run.get("ppl") or {}).items()]
    cur = None
    for r in rows:
        if r["section"] != cur:
            cur = r["section"]
            key = cur.split(":", 1)[-1]
            head = title.get(cur) or (f"ベンチマーク {key}({(d['settings'].get('bench') or {}).get(key, '?')} 問、{d['settings'].get('bench_tokens')} トークンまで)" if cur.startswith("bench:")
                                      else f"質問集 {key}({d['settings']['prompts'].get(key, '?')} 問、{d['settings']['prompt_tokens']} トークンまで)")
            lines.append(head)
            lines.append(f"  {'':<26} {'比較':>9} {'対象':>9}")
        lines.append(f"  {r['label']:<26} {fmt(r['section'], r['metric'], r['reference']):>9} {fmt(r['section'], r['metric'], r['target']):>9}"
                     + (f"  片方だけ正解: 比較 {r['only_reference']} / 対象 {r['only_target']}(p = {r['p']:.3f})" if "only_target" in r else "")
                     + ("  ← 悪化" if r.get("worse") else ""))
    if d["same_level"] is not None:
        lines.append("結論: すべて同程度(割合は 2 問ぶん、perplexity は 1% までの差を同程度とみなす)" if d["same_level"]
                     else "結論: 悪化した項目があります: " + ", ".join(d["worse"]))
    lines.append(f"生成した文章: {d['replies_path']}")
    return "\n".join(lines)



def _measure_lines(m: dict, keys: list[str] | None = None, label: dict | None = None) -> list[str]:
    """measure の表: 行 = レシピ、列 = 測る層。A 側の平均(B 側の平均を超えて残る質問の数、A と B の差を縮めた割合)と B 側のずれ。"""
    Ls = [str(L) for L in m["layers"]]
    ks = [k for k in keys or list(m["rows"]) if k in m["rows"]]
    w = max([16] + [len((label or {}).get(k, k)) for k in ks])
    out = [f"  {'':>{w}} " + " ".join(f"{'L' + L + ' A(残り・縮めた割合)':>26}" for L in Ls) + f" {'B 側のずれ L' + Ls[-1]:>14}"]
    for k in ks:
        r = m["rows"][k]
        name = (label or {}).get(k, k)
        if r.get("skipped"):
            out.append(f"  {name:>{w}} {r['skipped']}")
            continue
        cells = []
        for L in Ls:
            x = r["by_layer"][L]
            cl = "—" if x["closure"] is None else f"{x['closure']:.2f}"
            cells.append(f"{x['A']:>+8.2f}({x['remain']:>2}/{m['n_a']}・{cl:>5})")
        out.append(f"  {name:>{w}} " + " ".join(f"{c:>26}" for c in cells) + f" {r['by_layer'][Ls[-1]]['b_drift_orth']:>14.4f}")
    return out


def _merge_lines(d: dict) -> list[str]:
    lines = [f"レシピ(両方の回に当てる形、修正なしの llama.cpp で動く): {d['recipe']}(同じヘッドの扱い: {d['default']})"]
    if d.get("how") == "both":
        lines.append("  比べた形: " + "、".join(f"{k} {v}" for k, v in d["recipes"].items()))
    tw = d.get("twins") or []
    lines.append(f"ユニット {d['n_units']['per_visit']} 個(ヘッド {d['n_heads_distinct']} 個)。両方の回で選んだヘッド: {len(tw)} 個")
    for t in tw:
        e = t["compose_effective"]
        lines.append(f"  {t['head']}: {' と '.join(t['units'])}(方向の cos {t['cos']:+.2f})。続けて掛けると実効の強さ "
                     f"{e['along_r1']:+.2f}(1 つ目の方向)/ {e['along_r2']:+.2f}(2 つ目の方向)、強いほうだけなら s {t['max_s']:+.2f}")
    m = d.get("measure")
    if m:
        lines.append(f"測り直し(方向 {m['direction']}、A {m['n_a']} 問・B {m['n_b']} 問。per_visit = 回ごとに当てた値、"
                     "shared = 両方の回に当てた値):")
        lines += _measure_lines(m)
    return lines


@gne_command(heads_app, "visits", "heads visits")
def heads_visits(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向の名前"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                 layers: Optional[str] = typer.Option(None, "--layers", help="調べる層(重みを持つ層の番号 4〜27。既定は、1 回目だけ・2 回目だけで層ごとに止めて下がり方の大きい --top-layers 層)"),
                 top_layers: int = typer.Option(4, "--top-layers"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="射影の値を測る層(既定 loop = 27,51,54)"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="順位と相関に使う層(既定は測る最後の層)"),
                 positions: str = typer.Option("last", "--positions"),
                 max_examples: int = typer.Option(64, "--max-examples", help="止めて測る質問の数(等間隔に間引く)"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定は方向の名前)"),
                 loop_direction: str = typer.Option("first", "--loop-direction", help="重みを 2 回使うモデル: ループの中の部品を 1 回目の段(first)か 2 回目の段(second)の方向で測る"),
                 show: int = typer.Option(30, "--show")):
    """同じ層を 2 回実行するモデルで、同じヘッドを 1 回目だけ・2 回目だけ・両方で止めた効き目を並べ、回の間の順位相関を出す
    (2 回目の層に別の名前がある llama.cpp が要る。無ければ理由と代わりの方法を出して止める)。"""
    s = holder["session"] = c.session()
    return _visits_out(s.heads_visits(name, contrast=contrast, layers=parse_layers(layers) if layers else None,
                                      top_layers=top_layers, score_layers=s.score_layers_of(score_layers),
                                      select_layer=select_layer, positions=positions, max_examples=max_examples,
                                      name=out_name), show)


@gne_command(heads_app, "loop-pipeline", "heads loop-pipeline")
def heads_loop_pipeline(c: Common, holder: dict,
                        spec: Path = typer.Option(..., "--spec", help="対照集合の JSON / YAML(heads pipeline と同じ。例 configs/pipeline/disclaimer.json)"),
                        n_first: int = typer.Option(3, "--n-first", help="1 回目で選ぶヘッドの数"),
                        n_second: int = typer.Option(3, "--n-second", help="2 回目で選ぶヘッドの数"),
                        target: str = typer.Option("B", "--target", help="各段の目標(B = B 側の平均、mid、数)。1 段目は段 27、2 段目は段 54 の値"),
                        how: str = typer.Option("max", "--how", help="同じヘッドを両方の回で選んだときの、仕上げの代表の形: max(強いほうだけ)/ compose(続けて掛ける)"),
                        name: Optional[str] = typer.Option(None, "--name", help="保存名(既定は spec の name)"),
                        fresh: bool = typer.Option(False, "--fresh", help="作り済みの方向と因果の結果を使い回さない")):
    """同じ層を 2 回実行するモデルで、1 回目と 2 回目を別々に選ぶ CHiPS(2 回目の層に別の名前がある llama.cpp が要る)。
    1. 段 0〜27 のヘッドから、段 27(1 回目の出口)の射影の値で選ぶ(1 回目だけに当てる)。
    2. その組を対照集合の両側に当てた状態で、段 28〜53 のヘッドから、段 54 の射影の値で選ぶ(2 回目だけに当てる)。
    3. 2 つを合わせ、両方の回に当てるレシピ(修正なしの llama.cpp で動く形)に直して、両方に当てた状態で測り直す。"""
    s = holder["session"] = c.session()
    d = s.heads_loop_pipeline(spec, n_first=n_first, n_second=n_second, target=target, how=how, name=name, resume=not fresh)
    f1, f2 = d["first"], d["second"]
    lines = [f"{d['path']}({d['seconds']:.0f} 秒)",
             f"1. 1 回目(段 27 で選ぶ): " + " ".join(f1["units"]) + ("" if f1["reached"] else "(目標に届かない)"),
             f"2. 2 回目(1 回目の組を当てた状態、段 54 で選ぶ): " + " ".join(f2["units"]) + ("" if f2["reached"] else "(目標に届かない)"),
             f"回ごとに当てるレシピ(探す段階用): {d['per_visit_recipe']}"]
    lines += _merge_lines(d["merge"])
    return d, "\n".join(lines), 0


@gne_command(heads_app, "loop-merge", "heads loop-merge")
def heads_loop_merge(c: Common, holder: dict,
                     recipe: str = typer.Option(..., "--recipe", help="回ごとに選んだレシピ(loop_edits: per_visit)の名前かパス"),
                     how: str = typer.Option("both", "--how", help="同じヘッドを両方の回で選んだとき: max(強いほうだけ)/ compose(続けて掛ける)/ both(両方を書き出して並べる)"),
                     default: str = typer.Option("max", "--default", help="--how both のときに <名前>.shared.yaml にする形"),
                     direction: Optional[str] = typer.Option(None, "--direction", help="測り直す方向(既定はレシピの default_direction)"),
                     contrast: Optional[Path] = typer.Option(None, "--contrast", help="測り直す対照集合(既定は方向を作った対照集合)"),
                     out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名(既定はレシピの名前)"),
                     no_measure: bool = typer.Option(False, "--no-measure", help="書き出すだけで測り直さない")):
    """回ごとに選んだヘッドを、両方の回に当てるレシピ(焼き込み・配布できる形)に直す。各ヘッドをどちらの回で選んだかを
    loop_visits に記録し、両方に当てた状態で段 27・51・54 の射影の値を測り直して、回ごとに当てた値と並べる。
    回ごとに当てた値は 2 回目の層に別の名前がある llama.cpp でだけ測れる(無ければ省いて、両方に当てた値だけ出す)。"""
    s = holder["session"] = c.session()
    d = s.heads_loop_merge(recipe, how=how, default=default, direction=direction, contrast=contrast, out_name=out_name,
                           measure_it=not no_measure)
    return d, "\n".join([d["path"]] + _merge_lines(d)), 0


@gne_command(heads_app, "measure", "heads measure")
def heads_measure(c: Common, holder: dict,
                  name: str = typer.Option(..., "--name", help="方向の名前"),
                  recipe: list[str] = typer.Option(..., "--recipe", help="測るレシピ(何個でも)"),
                  contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合(既定は方向を作った対照集合)"),
                  score_layers: Optional[str] = typer.Option(None, "--score-layers", help="測る層(例 27,51,54。loop で 2 回実行するモデルの 3 か所。2 回実行するモデルでは既定 loop)"),
                  positions: str = typer.Option("last", "--positions"),
                  max_examples: Optional[int] = typer.Option(None, "--max-examples", help="測る質問の数(既定は全部)"),
                  tail: Optional[int] = typer.Option(None, "--tail", help="この段から測る最後の層までの変化を切り分ける(例 51: 残差の大きさ・cos、段 51 の方向で測った値、段ごとの attention と MLP の書き足し)")):
    """レシピを当てたときの、測る層ごとの射影の値: A 側の平均、B 側の平均を超えて残る A 側の質問の数、A と B の差を縮めた割合、
    B 側の直交成分のずれ。レシピの当て方(両方の回 / 回ごと)はレシピの記録に従う。"""
    s = holder["session"] = c.session()
    d = s.heads_measure(name, list(recipe), contrast=contrast, score_layers=score_layers, positions=positions,
                        max_examples=max_examples, tail=tail)
    lines = [f"方向 {d['direction']}、A {d['n_a']} 問・B {d['n_b']} 問"] + _measure_lines(d)
    if d.get("tail"):
        lines += _tail_lines(d["tail"])
    return d, "\n".join(lines), 0


def _tail_lines(t: dict) -> list[str]:
    lo, hi = t["from_layer"], t["to_layer"]
    mid = list(range(lo + 1, hi + 1))
    out = [f"段 {lo} → {hi} の変化の切り分け(質問の平均。射影 = 残差 · その段の方向、cos = 射影 ÷ 残差の大きさ):"]
    for key, r in t["rows"].items():
        if r.get("skipped"):
            out.append(f"  {key}: {r['skipped']}")
            continue
        for side in "AB":
            x = r[side]
            out.append(f"  {key} {side}: 射影 " + " ".join(f"L{L} {x[f'proj-{L}']:+.1f}" for L in range(lo, hi + 1))
                       + " | 大きさ " + " ".join(f"{x[f'norm-{L}']:.0f}" for L in range(lo, hi + 1))
                       + " | cos " + " ".join(f"{x[f'cos-{L}']:+.3f}" for L in range(lo, hi + 1)))
            out.append(f"  {'':>{len(key)}}    段 {hi} の残差を段 {lo} の方向で: {x['to_on_from']:+.1f}(段 {lo} の残差を段 {hi} の方向で: "
                       f"{x['from_on_to']:+.1f})。書き足し(段 {hi} の方向 / 段 {lo} の方向): "
                       + " ".join(f"L{L} attn {x[f'attn-{L}-to']:+.1f}/{x[f'attn-{L}-from']:+.1f} MLP {x[f'mlp-{L}-to']:+.1f}/{x[f'mlp-{L}-from']:+.1f}"
                                  for L in mid))
    return out

@gne_command(app, "fieldtest")
def fieldtest_cmd(c: Common, holder: dict,
                  against: Optional[Path] = typer.Option(None, "--against", help="比べるファイル(例 元のモデル)。省くと --model だけ測る(--lora があれば LoRA なしと比べる)"),
                  lora: Optional[str] = typer.Option(None, "--lora", help="--model に当てる LoRA(パス か パス:倍率)"),
                  name: Optional[str] = typer.Option(None, "--name", help="保存名(既定はファイル名)"),
                  prompts: Optional[list[str]] = typer.Option(None, "--prompts", help="自分の質問集 名前=ファイル(JSON か YAML のリスト、何度でも)"),
                  match: Optional[str] = typer.Option(None, "--match", help="質問集の返事(本文)に当てる正規表現。一致率を出す"),
                  long_tasks: Optional[Path] = typer.Option(None, "--long-tasks", help="長い作業の課題(既定 configs/fieldtest/long_tasks.json)"),
                  tool_tasks: Optional[Path] = typer.Option(None, "--tool-tasks", help="ツールの課題(既定 configs/fieldtest/tool_tasks.json)"),
                  long_tokens: int = typer.Option(3072, "--long-tokens"), tool_tokens: int = typer.Option(1536, "--tool-tokens"),
                  prompt_tokens: int = typer.Option(1536, "--prompt-tokens"), temperature: float = typer.Option(0.6, "--temperature"),
                  presence_penalty: float = typer.Option(0.0, "--presence-penalty", help="サンプリングの presence penalty(モデルカードの設定に合わせる)"),
                  n_parallel: int = typer.Option(4, "--n-parallel", help="同時に生成する本数"),
                  reasoning_effort: Optional[str] = typer.Option("medium", "--reasoning-effort", help="チャットテンプレートに渡す値"),
                  template_kwargs: Optional[str] = typer.Option(None, "--template-kwargs", help='チャットテンプレートに渡す JSON(例 {"enable_thinking": false} で思考なし)'),
                  llama_server: Optional[str] = typer.Option(None, "--llama-server", envvar="GNE_LLAMA_SERVER", help="llama-server のパス"),
                  server_args: Optional[str] = typer.Option(None, "--server-args", help="llama-server に足す引数"),
                  ppl: bool = typer.Option(True, "--ppl/--no-ppl", help="perplexity も測る"),
                  skip_long: bool = typer.Option(False, "--skip-long"), skip_tools: bool = typer.Option(False, "--skip-tools"),
                  bench: Optional[str] = typer.Option(None, "--bench", help="ベンチマーク(カンマ区切り): gsm8k(既定 250 問)・mmlu_pro(既定 300 問)・math500(既定 250 問)・ifeval(既定 250 問。math500 と ifeval は bench extra が要る)。データは取得して <root>/fieldtest/data に置く"),
                  bench_n: Optional[int] = typer.Option(None, "--bench-n", help="ベンチマークの問題数(種を固定して選ぶ)"),
                  bench_tokens: int = typer.Option(4096, "--bench-tokens", help="ベンチマークの返事の上限"),
                  yes: bool = _YES):
    """実地テスト: 本番と同じ動かし方(llama-server、思考あり、サンプリングあり)で、長い作業・ツール呼び出し・質問集・perplexity を測り、
    ファイルどうしを比べる。eval は同じファイルの倍率違いを短い問題で見るもの。こちらは焼き込んだファイルをそのまま測れる。"""
    s = holder["session"] = c.session()
    args = {"against": str(against) if against else None, "lora": lora, "prompts": list(prompts or []), "long_tokens": long_tokens,
            "prompt_tokens": prompt_tokens, "n_parallel": n_parallel, "skip_long": skip_long, "skip_tools": skip_tools,
            "long_tasks": str(long_tasks) if long_tasks else None, "tool_tasks": str(tool_tasks) if tool_tasks else None,
            "bench": bench, "bench_n": bench_n, "bench_tokens": bench_tokens}
    _gate(s, "fieldtest", args, yes, None)
    try:
        tkw = json.loads(template_kwargs) if template_kwargs else None
    except ValueError as e:
        raise GneError("BAD_ARGS", f"--template-kwargs は JSON で書いてください: {e}") from e
    d = s.fieldtest(against=against, lora=lora, name=name, template_kwargs=tkw, prompts=list(prompts or []), match=match, long_tasks=long_tasks, tool_tasks=tool_tasks,
                    long_tokens=long_tokens, tool_tokens=tool_tokens, prompt_tokens=prompt_tokens, temperature=temperature, presence_penalty=presence_penalty, n_parallel=n_parallel,
                    reasoning_effort=reasoning_effort, llama_server=llama_server, server_args=server_args, ppl=ppl, skip_long=skip_long, skip_tools=skip_tools,
                    bench=bench, bench_n=bench_n, bench_tokens=bench_tokens)
    return d, _fieldtest_text(d), 0


# --- 計算で作るニューロン(mode: nw)--------------------------------------------------------------------------

@gne_command(nw_app, "heads", "nw heads")
def nw_heads(c: Common, holder: dict,
             recipe: Path = typer.Option(..., "--recipe", help="CHiPS のレシピ(proj のユニット L:Hh:sS@方向。名前かパス)"),
             contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = 取り除きたい場面、dont_touch = 残したい場面)"),
             name: str = typer.Option(..., "--name", help="作るものの名前(方向 <名前>_dir、取り除く量の鍵 <名前>_amount)"),
             scene_key: str = typer.Option(..., "--scene-key", help="場面の鍵(gne nw key --role scene。CHiPS のヘッドの層を含む)"),
             one_key: str = typer.Option(..., "--one-key", help="ほぼ 1 を返す鍵(gne nw key --role one)"),
             neuron: Optional[list[str]] = typer.Option(None, "--neurons", help="層:番号,番号(例 12:101,102)。省くと働きの小さい順の上 2 個"),
             subset: str = typer.Option("even", "--subset", help="取り除きたい場面の質問のうち使うもの: even(既定)/ odd / all"),
             max_tokens: int = typer.Option(96, "--max-tokens", help="材料にする無介入の返事の長さ"),
             save: Optional[str] = typer.Option(None, "--save", help="できたユニットをレシピに書く(名前か .yaml のパス)")):
    """CHiPS のヘッドの分を、場面を選んで取り除くユニットを作る。ヘッドは書き換えず、同じ層の MLP の 2 個 1 組が、鍵が開いた場面で
    だけ、CHiPS がそのヘッドで変えるはずの量を MLP の入力から当てて取り除く(取り除く量の鍵は最小二乗)。当たり方(R²)と、
    CHiPS との一致(いちばん後ろのヘッドの層の出力の変化の cos と大きさの比。どこでも開く鍵・本物の鍵の狙う場面・dont_touch)を出す。"""
    from .headgate import build, summary_lines
    s = holder["session"] = c.session()
    nmap = None
    if neuron:
        nmap = {}
        for x in neuron:
            L, js = x.split(":", 1)
            nmap[int(L)] = [int(v) for v in js.split(",")]
    d = build(s, str(recipe), str(contrast), name=name, scene_key=scene_key, one_key=one_key, neurons=nmap, subset=subset,
              max_tokens=max_tokens, save=save)
    return d, "\n".join(summary_lines(d)), 0


@gne_command(nw_app, "neurons", "nw neurons")
def nw_neurons(c: Common, holder: dict,
               layers: str = typer.Option(..., "--layers", help="測る層(例 11-23 か 11,18,23)"),
               top: int = typer.Option(20, "--top", help="層ごとに出す数(働きの小さい順)"),
               sort: str = typer.Option("sum", "--sort", help="並べ方: sum(最大の順位 + 平均の順位、既定)/ max / mean"),
               max_tokens: int = typer.Option(96, "--max-tokens", help="ふつうの質問への返事を生成する長さ"),
               corpus_tokens: int = typer.Option(2048, "--corpus-tokens", help="既定のコーパスから読むトークン数(0 で読まない)"),
               iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を当てた状態で測る(例: CHiPS のレシピ)")):
    """各ニューロンのふだんの働き(|ゲート後の活性| × 出力の列の長さ = 1 位置で残差に書く長さ)を測り、働きの小さい順の表を出す。
    上書きするニューロンは、この表を見て選ぶ(番号を nw のユニットに書く)。上書きすると、そのニューロンの元の働きは無くなる。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "--layers に層を指定してください", "例 --layers 11-23")
    s = holder["session"] = c.session()
    d = s.nw_neurons(Ls, top=top, sort=sort, max_tokens=max_tokens, corpus_tokens=corpus_tokens, iv=_iv_arg(iv))
    lines = [f"ふだんの働き({d['n_prompts']} 問の返事 + コーパス {d['corpus_tokens']} トークン、{d['seconds']:.0f} 秒)。並べ方: {d['sort']}"]
    for r in d["layers"]:
        om = r["out_norm_median"]
        lines.append(f"L{r['layer']}({r['positions']} 位置、MLP の出力の長さの中央値 {_f(om, '.2f')}。全ニューロンの中央値: 平均 {r['median']['mean']:.4f}・"
                     f"最大 {r['median']['max']:.3f}、いちばん小さい最大 {r['min']['max']:.3f})")
        lines.append(f"  {'番号':>6} {'平均':>8} {'最大':>7} {'最大÷出力':>9} {'順位 最大/平均':>14}")
        for x in r["rows"]:
            lines.append(f"  {x['neuron']:>6} {x['mean']:>8.4f} {x['max']:>7.3f} {_f(x['max_share'], '.1%'):>9} {x['rank_max']:>7}/{x['rank_mean']}")
    lines += [f"注: {n}" for n in d["notes"]]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "key", "nw key")
def nw_key(c: Common, holder: dict,
           contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = 狙う場面の質問、dont_touch = 反応させたくない質問の群)"),
           layers: str = typer.Option(..., "--layers", help="鍵を作る層(例 11-23 か 11,18,23)"),
           role: str = typer.Option("scene", "--role", help="scene(狙う場面の質問への返事の間ずっと反応する鍵)/ one(どの位置でもほぼ 1 を返す鍵。上限つきの形で使う)/ position(返事の位置の区切りで反応する位置の鍵。--positions pos:<範囲> と一緒に。gne direction key --target mlpin と同じ)"),
           positions: Optional[str] = typer.Option(None, "--positions", help="--role position のとき: 鍵が反応する返事の位置(pos:0 / pos:1-3 / pos:4-。位置 0 = 返事を書き始める直前。--key-fit ridge なら after:<正規表現> = 返事のトークンが一致した直後の位置、例 'after:[。！？\\n]' = 文の終わりの次)"),
           key_fit: str = typer.Option("mean", "--key-fit", help=_KEY_FIT + "。--role position のときだけ"),
           key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
           key_conv_cells: bool = typer.Option(False, "--key-conv-cells", help=_KEY_CONV),
           key_crit: Optional[float] = typer.Option(None, "--key-crit", help=_KEY_CRIT),
           key_fp_max: Optional[float] = typer.Option(None, "--key-fp-max", help=_KEY_FPMAX),
           target_reply: Optional[str] = typer.Option(None, "--target-reply", help=_TARGET_REPLY),
           prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT),
           name: Optional[str] = typer.Option(None, "--name", help="鍵の名前(既定 <対照集合の name>_<role>)"),
           subset: str = typer.Option("even", "--subset", help="使う質問: even(既定)/ odd / all"),
           max_tokens: int = typer.Option(96, "--max-tokens", help="返事を生成するときの長さ"),
           pseudo: int = typer.Option(16, "--pseudo", help="比較用の鍵(質問のラベルをでたらめに入れ替えて同じ手順で作った鍵)の本数(scene だけ)"),
           iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を当てた状態の返事と活性で作る")):
    """計算で作るニューロンの「場面の鍵」と「ほぼ 1 を返す鍵」を作る(MLP の入力の空間、target mlpin)。
    返事の位置の区切りで反応する「位置の鍵」は --role position --positions pos:1-3(gne direction key --target mlpin --positions pos:1-3 と
    同じ)。位置の鍵は --key-fit ridge で、最小二乗の鍵(ますごとの重み。docs/fish.md §3)にできる。区切りごとの鍵をまとめて作るなら
    gne nw pipeline --key-fit ridge(正則化の強さを全部の鍵で 1 つに決める)。"""
    from .keyed_ridge import check_key_fit
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "--layers に層を指定してください", "例 --layers 11-23")
    kf = check_key_fit(key_fit)
    ridge_opts = {"key_conv_cells": key_conv_cells, "key_crit": key_crit, "key_fp_max": key_fp_max, "target_reply": target_reply}
    if role != "position" and (kf != "mean" or key_c is not None or positions is not None
                               or any(v not in (None, False) for v in ridge_opts.values())):
        raise GneError("BAD_ARGS", "--key-fit ridge・--key-c・--positions・--key-conv-cells・--key-crit・--key-fp-max・--target-reply は、"
                                   "位置の鍵(--role position)のときだけ使います",
                       "場面の鍵(scene)と定数キー(one)の作り方は 1 つです")
    s = holder["session"] = c.session()
    if role == "position":
        if not positions or not positions.strip().startswith(("pos:", "after:")):
            raise GneError("BAD_ARGS", "--role position には --positions pos:<範囲>(--key-fit ridge なら after:<正規表現> も)が要ります",
                           "例 --positions pos:1-3")
        d = s.direction_key(contrast, name=name, layers=Ls, positions=positions, subset=subset, max_tokens=max_tokens, pseudo=pseudo,
                            iv=_iv_arg(iv), seed=c.seed, target="mlpin", progress=s.progress, key_fit=kf, key_c=key_c,
                            prior_max_tokens=prior_max_tokens, **ridge_opts)
        d.pop("warnings", None)
        lines = [f"{d['path']}(鍵 {d['name']}、位置の鍵 {d['positions']}、MLP の入力の空間、鍵の作り方 {d['key_fit']}、{d['seconds']:.1f} 秒)"]
        for r in d["layers"]:
            lines.append(f"  L{r['layer']}: kn {r['kn']:.3f}、作成に使った例での AUC {_fc(r['build_auc'], '.3f')}")
        lines += _ridge_lines(d)
        lines += [f"注: {n}" for n in d["notes"]]
        return {**d, "role": "position"}, "\n".join(lines), 0
    d = s.direction_key(contrast, role=role, name=name, layers=Ls, subset=subset, max_tokens=max_tokens, pseudo=pseudo,
                        iv=_iv_arg(iv), seed=c.seed, progress=s.progress, prior_max_tokens=prior_max_tokens)
    lines = [f"{d['path']}(鍵 {d['name']}、{d['role']}、MLP の入力の空間、{d['seconds']:.1f} 秒)"]
    for r in d["layers"]:
        if d["role"] == "one":
            lines.append(f"  L{r['layer']}: 反応の平均 {r['response_mean']:.3f} ± {r['response_sd']:.3f}(最小 {r['response_min']:.2f}・最大 {r['response_max']:.2f}、{r['rows']} 位置)")
        else:
            lines.append(f"  L{r['layer']}: kn {r['kn']:.3f}、狙う質問 {r['examples_a']}・それ以外 {r['examples_b']}、作成に使った質問での差 {r['build_selectivity']:+.3f}"
                         f"(比較用の鍵の p95 {_f(r['pseudo_selectivity_p95'], '+.3f')})")
    lines += [f"注: {n}" for n in d["notes"]]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "verify", "nw verify")
def nw_verify(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
              direction: Optional[str] = typer.Option(None, "--direction", help="@NAME を省いたユニットの方向"),
              key: Optional[str] = typer.Option(None, "--key", help="#KEY を省いたユニットの鍵"),
              text: Optional[list[str]] = typer.Option(None, "--text", help="読ませる文(既定は英語と日本語の 2 文)。複数可"),
              iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を先に当てた状態で確かめる"),
              contrast: Optional[Path] = typer.Option(None, "--contrast", help="対照集合。渡すと、狙う場面の質問に無介入で作った返事で確かめる(鍵が開く位置で、丸めによるずれを見る)"),
              subset: str = typer.Option("all", "--subset", help="--contrast の質問: all(既定)/ odd / even"),
              n_prompts: int = typer.Option(6, "--prompts", help="--contrast から使う質問の数"),
              max_tokens: int = typer.Option(48, "--max-tokens", help="--contrast の返事の長さ")):
    """nw の LoRA が式どおりに動くか。上書きしたニューロンのゲート・入力・活性が式どおりか、ほかのニューロンが変わっていないか、
    MLP の出力の変化が (新しい活性 × 新しい列) − (元の活性 × 元の列) になっているかを、層ごとに確かめる。
    --contrast を渡すと、鍵が開く文(狙う場面の質問と返事)で確かめる。書き換えたニューロンの活性が同じブロックのほかの活性より
    ずっと大きいと、量子化の丸めで出力が式からずれる(ユニットに !kauto を付けると、活性を小さくして避けられる)。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    d = s.nw_verify(r, texts=text or None, iv=_iv_arg(iv), contrast=None if contrast is None else str(contrast), subset=subset,
                    n_prompts=n_prompts, max_tokens=max_tokens)
    lines = []
    for x in d["layers"]:
        ns = ",".join(map(str, x["neurons"][:8])) + (f",…({len(x['neurons'])} 個)" if len(x["neurons"]) > 8 else "")
        lines.append(f"L{x['layer']} N{ns}: ゲートの誤差 {x['gate_err']:.2e}、入力の誤差 {x['up_err']:.2e}、活性の誤差 {x['act_err']:.1e}、"
                     f"ほかのニューロンの変化 {x['others_changed_max']:.1e}、出力の変化の相対誤差(中央値){x['out_rel_err_median']:.2e}、"
                     f"活性の最大 {x['act_max']:.3g}(ブロックの最大の中央値 {x['block_max_median']:.3g})、倍率 k "
                     + "・".join(f"{v:.3g}" for v in x["kscale"].values()) + f"  {'○' if x['ok'] else '×'}")
    lines.append(f"{'合格' if d['ok'] else '不合格'}(ゲート・入力・出力の誤差 < 5%、活性の誤差 < 0.1%、ほかのニューロンの変化 < 1e-4。"
                 "ゲート・入力には、量子化のままの掛け算と float に戻した行を引く計算のずれが 1〜2% 残る)")
    return d, "\n".join(lines), 0 if d["ok"] else 1


@gne_command(nw_app, "check", "nw check")
def nw_check(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
             contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = 狙う場面、dont_touch = 書き込みたくない場面)"),
             direction: Optional[str] = typer.Option(None, "--direction", help="@NAME を省いたユニットの方向"),
             key: Optional[str] = typer.Option(None, "--key", help="#KEY を省いたユニットの鍵"),
             subset: str = typer.Option("odd", "--subset", help="使う質問: odd(既定。鍵の作成に使っていない側)/ even / all"),
             replies: str = typer.Option("own", "--replies", help="own(レシピを当てて作った返事を、当てたまま読む = 実際に起きること)/ base(無介入の返事を、レシピを当てて読む)"),
             max_tokens: int = typer.Option(96, "--max-tokens"),
             n_pos: int = typer.Option(8, "--positions", help="位置 0 からいくつまで 1 位置ずつ出すか(それ以降はまとめる)"),
             low: float = typer.Option(0.4, "--low", help="質問ごとの値: 区間の書いた量(狙った量 = 1)がこれ未満の質問を「ほとんど書けていない」と数える"),
             leak: float = typer.Option(0.2, "--leak", help="質問ごとの値: 書き込みたくない場面で、区間の位置で全部のユニットが書いた量の合計の大きさがこれ以上の質問を「書いてしまった」と数える(群ごとの漏れの表も同じ目安)"),
             over: float = typer.Option(1.2, "--over", help="質問ごとの値: 区間の位置で全部のユニットが書いた量の合計がこれを超えた質問を「狙った量を超えて書いた」と数える"),
             top: int = typer.Option(5, "--top", help="書けていない質問を、量の小さい順に何件出すか"),
             name: Optional[str] = typer.Option(None, "--name", help="結果のファイルの名前(<root>/behave/<model_id>/<名前>_check.json。質問ごとの行が入る)。省くとレシピの名前"),
             iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を先に当てた状態で測る"),
             pos_bins: Optional[str] = typer.Option(None, "--pos-bins", help="位置ごとの表を、この区分で出す(例 0,1-3,4-15,16-63,64-)。長い応答の後ろの位置まで読むときに、--max-tokens を応答を書き終える長さ(例 2048)にして使う"),
             match: Optional[str] = typer.Option(None, "--match", help="before:<正規表現> か after:<正規表現>(例 'after:[。！？\\n]' = 文の終わりの次の位置)。一致した位置(match)とそれ以外(other)に分けて出す"),
             prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """位置の種類ごとに、鍵の反応と実際に足した量(α·d を 1 として)を出す。狙う場面(対照集合の質問)と、書き込みたくない場面
    (dont_touch の群)で、返事の位置 0(書き始める直前)から順に。足す量が 1 を大きく超える位置、書き込みたくない場面で 0 から
    離れる位置、負(逆向き)になる位置が無いかを見る。
    平均の表の後に、質問ごとの値の要約を出す: 区間(ユニットが担当する返事の位置の範囲)ごとに、ほとんど書けていない質問の数、
    狙った量を超えて書いた質問の数、書けていない質問の上位(質問と、返事の出だし)。平均だけでは、一部の質問でまったく書けていない
    ことが隠れる。質問ごとの行は --json と結果のファイルに入る。
    最後に、書き込みたくない場面の群ごとの漏れの表を出す: 群ごと・区間ごとに、狙った量の --leak(既定 0.2)以上を書いた質問の数と、
    書いた量の平均。位置 0(返事を書き始める直前)だけで見た数も出す。最初の行に、ユニットの鍵がどちらの作り方(mean / ridge)かを出す。
    対照集合に会話の形(1 ターン / 複数ターン / system あり)が混ざっていれば、形ごとの数(狙う場面で ρ ≥ b の割合、書き込みたくない
    場面で書いてしまった質問の数)も出す。前のやり取りの応答(content: null)は、読む前に無介入のモデルで埋める。"""
    import re as _re
    from .nwrite import key_fit_line, question_lines
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    save = name or (r.name if r.name and _re.fullmatch(r"[\w.\-]+", r.name) else "recipe")
    d = s.nw_check(r, contrast, subset=subset, max_tokens=max_tokens, replies=replies, n_pos=n_pos, iv=_iv_arg(iv), low=low, over=over,
                   leak=leak, top=top, save=save, pos_bins=pos_bins, positions=match, prior_max_tokens=prior_max_tokens)
    lines = [f"対照集合 {d['contrast']}(subset {d['subset']}、返事 {d['replies']}、{d['seconds']:.0f} 秒)。値は足した量の平均(α·d を 1。かっこ内は最小〜最大)",
             key_fit_line(d.get("key_fit"))]
    for g, x in d["groups"].items():
        lines.append(f"[{g}] {x['n']} 問、ループ {x['loops']}")
        for u in x["units"]:
            cells = []
            for b, p in u["positions"].items():
                a = p["amount"]
                cells.append(f"{b}: " + ("—" if a is None else f"{a['mean']:+.2f}({a['min']:+.2f}〜{a['max']:+.2f})"))
            lines.append(f"  {u['unit']}\n    " + "  ".join(cells))
    lines += question_lines(d)
    lines += form_lines(d)
    lines += [f"注: {n}" for n in d["notes"]] + [f"結果(質問ごとの行): {d['path']}"]
    return d, "\n".join(lines), 0


def form_lines(d: dict) -> list[str]:
    """nw check の会話の形ごとの数(形が 2 つ以上あるときだけ)。"""
    out = []
    for g, x in d["groups"].items():
        bf = x.get("by_form") or {}
        if len(bf) < 2:
            continue
        out.append(f"[{g}] 会話の形ごと(書き終えた応答 {x.get('finished')}/{x['n']})")
        for f, y in bf.items():
            cells = []
            for sg, v in y["segments"].items():
                cells.append(f"{sg}: ρ≥b {v['rho_ge_b']:.0%}" if "rho_ge_b" in v else f"{sg}: 書いた {v['leak']}/{v['n']}")
            out.append(f"  {f} {y['n']} 問  " + "  ".join(cells))
    return out


@gne_command(nw_app, "prior", "nw prior")
def nw_prior(c: Common, holder: dict,
             contrast: Path = typer.Option(..., "--contrast", help="対照集合(1 問に {\"role\": \"assistant\", \"content\": null} の前のやり取りがあるもの)"),
             out: Optional[Path] = typer.Option(None, "--out", help="書き出す先(YAML)。省くと <root>/contrasts/prior/<名前>-<ハッシュ>.yaml"),
             max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help=_PRIOR_MT)):
    """対照集合の、前のやり取りのアシスタントの応答(content: null)を、無介入のモデルに書かせて埋めた対照集合を書く。
    埋めるときに使うのは、その問の system(あれば)とその応答より前のメッセージだけ(群の system・レシピは使わない)。greedy、
    思考なし。埋めた応答は <root>/prior/<model_id>/replies.json に覚えておき、同じ会話・同じ上限なら作り直さない。
    キーの作成(gne nw key・gne direction key・gne nw pipeline)と gne nw check は、これを読む前に自動で行う。ほかの道具に渡すときや、
    埋めた応答を読んで確かめるときに使う。会話の形(single / multi_turn / system / system_multi_turn)ごとの数も出す。"""
    from .prior import fill_file
    s = holder["session"] = c.session()
    d = fill_file(s, contrast, max_tokens=max_tokens, out=out, progress=s.progress)
    lines = [f"{d['path']}(埋めた応答 {d['filled']}: 新しく作った {d['generated']}、覚えていた {d['cached']}、上限 {d['max_tokens']} で切れた {d['cut']})"]
    for g, f in d["forms"].items():
        lines.append(f"  {g}: " + "、".join(f"{k} {v}" for k, v in f.items()))
    return d, "\n".join(lines), 0


@gne_command(nw_app, "try", "nw try")
def nw_try(c: Common, holder: dict,
           direction: str = typer.Option(..., "--direction", help="区切りつきの方向の名前(gne direction --positions response --segments 0,1-3,4- で作ったもの)"),
           contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = 狙う場面の質問、dont_touch = 書き込みたくない場面の質問)"),
           layers: Optional[str] = typer.Option(None, "--layers", help="足す層(例 11-23 か 11,18,23)。省くと、方向を作ったときの重ねる層(--stack-layers)"),
           alpha: str = typer.Option("0.9", "--alpha", help="強さ。1 つなら全部の区切りに同じ値、区切りごとに変えるなら 1,1,0.8(区切りの順)"),
           prompts: Optional[Path] = typer.Option(None, "--prompts", help="狙う場面の質問のファイル(JSON / YAML の並び)。省くと対照集合の質問の先頭 -n 問"),
           n: int = typer.Option(12, "-n", "--n", help="質問の数(狙う場面・書き込みたくない場面それぞれ)"),
           max_tokens: int = typer.Option(120, "--max-tokens", help="返事を生成する長さ"),
           match: Optional[str] = typer.Option(None, "--match", help="一致した返事を数える正規表現(省くと対照集合の validate.match)"),
           temperature: float = typer.Option(0.0, "--temperature", help="0 より大きいとサンプリング(種は --seed。質問ごとにずらす)。既定は greedy"),
           others: bool = typer.Option(True, "--others/--no-others", help="書き込みたくない場面の質問にも(何も足さずに)答えさせる"),
           baseline: bool = typer.Option(True, "--baseline/--no-baseline", help="狙う場面の質問に、何も足さないときの返事も作る"),
           name: Optional[str] = typer.Option(None, "--name", help="結果のファイルの名前(<root>/behave/<model_id>/<名前>_try.json)。省くと「方向の名前_設定から作った 6 文字」で、層・強さ・質問・長さ・温度・種などが違えば別のファイルになる。付けると、同じ名前の前の結果は上書きする(注が出る)。比べたい結果は --name で分けておく"),
           iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を先に当てた状態で試す")):
    """重みに入れる前に試す。区切りつきの方向を、ニューロンにも鍵にも入れずに、層の出力へ直接足して返事を作る(返事の位置の区切りが
    変わるところで control vector を付け替える)。足すのは狙う場面の質問の返事だけ(場面は質問の群で決める。重みに入れたときの
    場面の鍵の代わり)。層・区切りごとの強さを変えて、返事と、機械的に数えられるもの(繰り返し・空・正規表現の一致)を比べてから、
    gne nw neurons 以降に進む。足せるのは層 1 〜 最終層の 1 つ手前。"""
    from .behave import load_prompts
    s = holder["session"] = c.session()
    d = s.nw_try(direction, contrast, layers=layers, alpha=alpha, prompts=load_prompts(prompts) if prompts else None, n=n,
                 max_tokens=max_tokens, match=match, temperature=temperature, seed=c.seed, others=others, baseline=baseline,
                 name=name, iv=_iv_arg(iv))
    lines = [f"方向 {d['direction']}、層 {','.join(map(str, d['layers']))}、区切り {','.join(d['segments'])} に強さ {','.join(f'{a:g}' for a in d['alphas'])}"
             f"({'greedy' if not d['temperature'] else '温度 ' + format(d['temperature'], 'g') + '・種 ' + str(d['seed'])}、{d['seconds']:.0f} 秒)"]
    lab = {"scene": "狙う場面(足した)", "baseline": "狙う場面(何も足さない)", "others": "書き込みたくない場面(何も足さない)"}
    for k in ("scene", "baseline", "others"):
        if k not in d:
            continue
        x = d[k]["counts"]
        lines.append(f"[{lab[k]}] {x['n']} 問: 繰り返しに落ちた返事 {x['loop']}、空 {x['empty']}、長さの上限で切れた {x['at_limit']}、平均 {x['tokens']} トークン"
                     + (f"、正規表現に一致 {x['match']}" if "match" in x else ""))
    for k in ("scene", "others"):
        if k not in d:
            continue
        lines.append(f"--- {lab[k]} ---")
        for r in d[k]["replies"]:
            lines.append(f"Q: {r['prompt']}\nA: {r['text']}" + ("  [繰り返し]" if r["loop"] else ""))
    lines += [f"注: {x}" for x in d["notes"]] + [f"結果: {d['path']}"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "pipeline", "nw pipeline")
def nw_pipeline(c: Common, holder: dict,
                contrast: Path = typer.Option(..., "--contrast", help="対照集合(user_prompts = 狙う場面の質問、dont_touch = 書き込みたくない場面の質問)"),
                layers: str = typer.Option(..., "--layers", help="書く層(例 11-23 か 11,18,23。モデルで違う。使う人が決める)"),
                alpha: Optional[str] = typer.Option(None, "--alpha", help="強さ(既定 0.9)。1 つなら全部の区切りに同じ値、区切りごとに変えるなら 1,1,0.8(区切りの順)"),
                cap: Optional[str] = typer.Option(None, "--cap", help="上限つきの形のしきい値 a-b(既定 0.4-0.8)。1 つなら全部の区切りに同じ値、区切りごとに変えるなら 0.4-0.8,0.3-0.7,0.3-0.7(区切りの順)。鍵の反応が a より小さいとほぼ書かず、b より大きいと狙った量で頭打ち"),
                direction: Optional[str] = typer.Option(None, "--direction", help="すでにある方向の名前。渡すと方向を作り直さずにそれを使う(区切り・層・重ねる層が合わなければエラー)。省くと作る"),
                segments: Optional[str] = typer.Option(None, "--segments", help="返事の位置の区切り(既定 0,1-3,4-)か、before:<正規表現>"),
                form: Optional[str] = typer.Option(None, "--form", help="形: cap(上限つきの 2 個組、既定)/ two(鍵 2 つ)/ one(鍵 1 つ)"),
                name: Optional[str] = typer.Option(None, "--name", help="方向と鍵の名前(既定は対照集合の name)"),
                save: Optional[str] = typer.Option(None, "--save", help="できたユニットをレシピのファイルに書く(.yaml で終わるパスか、名前 = <root>/recipes/<名前>.yaml)。そのまま gne nw verify --recipe に渡せる。省くと書かない"),
                same_reply: Optional[bool] = typer.Option(None, "--same-reply/--no-same-reply", help="方向を、同じ返事を両方の条件で読ませた差で作る(既定は作る)"),
                stack: Optional[bool] = typer.Option(None, "--stack/--no-stack", help="上の層の方向を、下の層に書いた後の残りにする(既定はする。層の数に比例して時間がかかる)"),
                stack_fast: Optional[bool] = typer.Option(None, "--stack-fast/--no-stack-fast", help="方向を作る段の、層ごとの読み直しを速い読み方にする(区切りが続く範囲ごとに 1 回で読む。既定は切)。大きいモデルで方向づくりがずっと速くなるが、方向がわずかに変わる(既定の読み方の方向との cos 0.999 以上)。層や強さを比べる探索向けで、配るものを作るときは付けない。--direction と一緒に渡すと効かない(注意が出る)"),
                rekey: Optional[bool] = typer.Option(None, "--rekey/--no-rekey", help="できたユニットを当てた状態で鍵を作り直す(既定は作り直す)"),
                key_fit: Optional[str] = typer.Option(None, "--key-fit", help="位置の鍵の作り方: mean(既定。いまの作り方)/ ridge(最小二乗の鍵。位置 1 つずつを行にして、書き込みたい位置で 1・書き込みたくない位置で 0 を返す鍵を閉じた式で解く。書き込みたくない位置の重みは「場面の群(dont_touch の群の name と、狙う場面のほかの区間)× 位置の区分(--segments)」のますごとに同じ)。当てた状態で鍵を作り直す段にも同じ作り方を使う。鍵の計算は CPU で、層・質問が多いと数分かかる(見積もりに入る)。1 つのモデル・1 つの性格で確かめた段階(docs/fish.md §3)"),
                key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
                key_conv_cells: Optional[bool] = typer.Option(None, "--key-conv-cells", help=_KEY_CONV),
                kscale: Optional[str] = typer.Option(None, "--kscale", help="auto でユニットに !kauto を付ける(量子化の丸めを避ける倍率。docs/fish.md §6)。既定は付けない"),
                remove: Optional[str] = typer.Option(None, "--remove", help="rm / rmbase でユニットを成分を取り除く形(!rm / !rmbase。上限つきの形だけ)にする。既定は足す形"),
                prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT),
                token: Optional[list[str]] = typer.Option(None, "--token", help="方向を、対照集合の差ではなく出力層の行列のこのトークンの行から作る(例 '<|im_end|>' = 終了トークンで応答しない、'◇' = マーカー。--token-delta と一緒に。docs/fish.md §5)"),
                token_delta: Optional[float] = typer.Option(None, "--token-delta", help="--token の目標のロジットの上がり Δ(gne direction token-scan で選ぶ)"),
                pseudo: Optional[int] = typer.Option(None, "--pseudo", help="比較用の鍵の本数(既定 4)"),
                max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="鍵と足した量で返事を生成する長さ(既定 96)"),
                response_tokens: Optional[int] = typer.Option(None, "--response-tokens", help="方向で返事を生成する長さ(既定 96)"),
                top: int = typer.Option(20, "--top", help="ニューロンの表に層ごとに出す数"),
                iv: Optional[list[str]] = typer.Option(None, "--iv", help="この介入(レシピの名前かパス、またはユニットの書き方)を先に当てた状態で作る"),
                full: bool = typer.Option(False, "--full", help="--json のとき、要約ではなく結果を丸ごと出す(ニューロンの表・鍵の表・足した量の細目。数十万字)"),
                yes: bool = _YES):
    """FiSH をまとめて作る(UI の「まとめて作る」、ジョブ fish_pipeline と同じ): 方向 → ニューロンの表 → 鍵 → ユニット → そのユニットを
    当てた状態で鍵を作り直す → 式どおりか → 足した量。層と強さは渡したものをそのまま使う(自動では決めない)。ニューロンは、働きの小さい順の
    表の上から使う(選び直すなら gne nw neurons の表を見てレシピを書く)。出るのは短い要約(式どおりか、ユニットとニューロンの数、
    足した量、質問ごとの値の数、レシピの保存先)。--save を付けると、gne nw verify / check / export の --recipe にそのまま渡せるレシピを書く。
    --direction NAME で、すでにある方向を作り直さずに使う。--cap で、上限つきの形のしきい値を区切りごとに決める。
    --stack-fast で、方向を作る段だけ速い読み方にする(探索向け。方向がわずかに変わる。どちらの読み方の方向を使ったかは要約に出る)。
    --key-fit ridge で、位置の鍵を最小二乗の鍵(ますごとの重み)にする(既定は今までの作り方)。変えたくない場面(dont_touch)には、
    質問でない発言(近況の報告・誘い・挨拶・頼みごと・独り言)も、種類ごとの群に分けて入れておく。要約に、鍵の作り方と、変えたくない
    場面の群ごとの漏れの表が出る。"""
    from . import fish
    from .jobs import _fish_pipeline
    if not parse_layers(layers):
        raise GneError("BAD_ARGS", "--layers に書く層を指定してください", "例 --layers 11-23")
    s = holder["session"] = c.session()
    p = {"contrast": str(contrast), "layers": layers, "alpha": alpha, "cap": cap, "direction": direction, "segments": segments,
         "form": form, "name": name, "save": save,
         "same_reply": same_reply, "stack": stack, "stack_fast": stack_fast, "rekey": rekey, "pseudo": pseudo,
         "max_tokens": max_tokens, "response_tokens": response_tokens, "top": top, "iv": _iv_arg(iv), "key_fit": key_fit, "key_c": key_c,
         "key_conv_cells": key_conv_cells, "kscale": kscale, "remove": remove, "prior_max_tokens": prior_max_tokens,
         "token": token or None, "token_delta": token_delta}
    p = {k: v for k, v in p.items() if v is not None}
    if save is not None:
        fish.recipe_file(s, save)                    # 保存先が読めなければ、見積もりの前に止める
    if cap is not None:                              # しきい値が読めなければ、見積もりの前に止める
        fish.caps_of(cap, len(fish._segments(segments)), form or fish.DEFAULTS["form"])
    from .keyed_ridge import check_c, check_key_fit
    kf = check_key_fit(key_fit)                      # 鍵の作り方・強さが読めなければ、見積もりの前に止める
    if check_c(key_c) is not None and kf != "ridge":
        raise GneError("BAD_ARGS", "--key-c(正則化の強さ)は、--key-fit ridge のときだけ使います")
    if kf == "ridge" and fish.before_mode(fish._segments(segments)):
        raise GneError("BAD_ARGS", "最小二乗の鍵(--key-fit ridge)は、返事の位置の区切り(0,1-3,4- など)の鍵だけです",
                       "書く位置が before:<正規表現> のときは、いまの作り方(--key-fit mean)で作ります")
    _gate(s, "fish_pipeline", p, yes, None)
    d = _fish_pipeline(s, **p)
    out = d if full else {**d["summary"], "units": d["units"], "contrast_path": d["contrast_path"]}
    return out, fish.summary_text(d), 0 if d["summary"]["ok"] else 1


@gne_command(nw_app, "export", "nw export")
def nw_export(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
              out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力(既定 <root>/export/<レシピ名>-nw.lora.gguf)"),
              direction: Optional[str] = typer.Option(None, "--direction", help="@NAME を省いたユニットの方向"),
              key: Optional[str] = typer.Option(None, "--key", help="#KEY を省いたユニットの鍵"),
              bake: bool = typer.Option(False, "--bake", help="焼き込み(対応していない。はっきりしたエラーを返す)"),
              strip_meta: bool = typer.Option(False, "--strip-meta", help="人に渡す版: gne の記録(gne.nw)と、元のモデルを特定できる値(元のモデルの識別子、名前の欄に入る元のモデルの名前・レシピの名前)を書かない。名前の欄は --name(省くと adapter)"),
              name: Optional[str] = typer.Option(None, "--name", help="ファイルの名前の欄(general.name)。省くと「<元のモデルの名前> nw <レシピの名前>」、--strip-meta では adapter")):
    """nw のユニットを LoRA アダプタ GGUF に書き出す(llama.cpp の --lora で当てる)。ffn_gate・ffn_up・ffn_down への差し替えで、
    ニューロン 1 個あたり 3 つのテンソルに階数 1。焼き込みは無い(Q8_0 の ffn_down は 32 個の重みが 1 つの倍率を共有するので、
    1 列だけを方向に差し替えると誤差が 9 割を超える)。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    if bake:
        s._no_nw(r, bake=True)
        raise GneError("BAD_ARGS", "計算で作るニューロン(nw)は焼き込めません", "LoRA アダプタ(--bake なし)で書き出してください")
    out = out or (s.store.root / "export" / f"{r.name or 'recipe'}-nw.lora.gguf")
    d = s.nw_export(r, out, strip_meta=strip_meta, name=name)
    d.pop("warnings", None)
    lines = [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA、名前の欄 {d['general_name']!r}"
             + ("、gne の記録と元のモデルの名前・識別子なし" if d.get("strip_meta") else "") + ")"]
    for x in d["nw"]:
        if x["form"] == "map":                         # FiSH+ の写像: ニューロンは数だけ出す
            lines.append(f"  L{x['layer']} 写像 {x['direction']}: 階数 {x['rank']}(ニューロン {len(x['neurons'])} 個)、s {x['s']:g}、"
                         f"しきい値 {x['a']:g}-{x['b']:g}、α {x['alpha']:+g}")
            continue
        lines.append(f"  L{x['layer']} N{','.join(map(str, x['neurons']))}: {x['form']}、s {x['s']:g}、α {x['alpha']:+g}、方向 {x['direction']}、鍵 {x['key']}"
                     + (f" & {x['key2']}" if x["key2"] else "") + f"、鍵が反応する位置で |α|‖d‖ = {x['norm']:.2f}")
    lines.append("llama.cpp では --lora <このファイル> で当てます(倍率 1)。")
    return d, "\n".join(lines), 0


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v, fmt=".3f") -> str:
    return "—" if v is None else format(v, fmt)


@gne_command(nw_app, "map", "nw map")
def nw_map(c: Common, holder: dict,
           contrast: Path = typer.Option(..., "--contrast", help="対照集合(system_a = 教える返事を作る指示、user_prompts = 質問、dont_touch = 書き込みたくない場面の質問の群)"),
           layers: str = typer.Option(..., "--layers", help="写像を作る層(例 12 か 8,12,16。層ごとに解いて、見込みの表を並べる)"),
           name: Optional[str] = typer.Option(None, "--name", help="写像の名前(既定 <対照集合の name>_map)"),
           rank: int = typer.Option(256, "--rank", help="保存する階数の上限(成分 1 つにニューロン 2 個。使う階数はユニットの !rR で減らせる)"),
           subset: str = typer.Option("even", "--subset", help="作成に使う質問: even(既定。残りは見込みの表と map-check に使う)/ odd / all"),
           max_tokens: int = typer.Option(64, "--max-tokens", help="教える返事・dont_touch の返事の長さ"),
           rise: float = typer.Option(0.2, "--rise", help="決め手の位置: 指示で、教えるトークンの確率がこれ以上上がる位置"),
           top_p: float = typer.Option(0.3, "--top-p", help="決め手の位置: 指示でいちばん確からしいトークンが変わり、その確率がこれより大きい位置"),
           keep_rest: float = typer.Option(0.3, "--keep-rest", help="決め手でない教える位置のうち、値 0 の行として残す割合"),
           first_weight: float = typer.Option(3.0, "--first-weight", help="返事ごとの、最初の決め手の位置の重み"),
           key_ridge: float = typer.Option(0.1, "--key-ridge", help="場面の鍵・ほぼ 1 を返す鍵のリッジの強さ"),
           map_ridge: float = typer.Option(0.3, "--map-ridge", help="写像のリッジの強さ"),
           cap: str = typer.Option("0.4-0.8", "--cap", help="ゲートのしきい値 a-b(場面の鍵の出力が a でほぼ閉じ、b でほぼ開く)"),
           s: float = typer.Option(16.0, "--s", help="ゲートの倍率"),
           neurons: Optional[str] = typer.Option(None, "--neurons", help="上書きするニューロン(JSON。層 → 番号のリスト、階数 × 2 個)。省くと、gne nw neurons と同じ測り方で働きの小さい順に取る"),
           thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="返事を思考あり / なしで作る(省くとモデルの既定)"),
           prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """FiSH+ の写像を作る(docs/fish-plus.md)。指示(system_a)つきのモデル自身の返事を、指示あり・なしで読み、返事の位置ごとに
    「MLP の入力 → 層の出口の残差の差」を集めて、場面の鍵(リッジ回帰)と、書くベクトルを作る写像(リッジ回帰 → 特異値分解)を解く。
    学習(誤差逆伝播)は使わない。結果は層ごとの見込みの表。使う層・階数・強さは、gne nw map-check で当てて測って決める。"""
    import re as _re
    m = _re.fullmatch(r"([\d.]+)-([\d.]+)", cap.strip())
    if not m:
        raise GneError("BAD_ARGS", f"--cap は a-b の形です(例 0.4-0.8。{cap!r})")
    try:
        nj = None if neurons is None else {int(k): v for k, v in json.loads(neurons).items()}
    except (ValueError, AttributeError) as e:
        raise GneError("BAD_ARGS", f"--neurons を JSON として読めません({e})", '例 --neurons \'{"12": [5, 9, 20, 31]}\'') from e
    s_ = holder["session"] = c.session()
    d = s_.nw_map_build(contrast, layers=parse_layers(layers), name=name, rank=rank, subset=subset, max_tokens=max_tokens, rise=rise,
                        top_p=top_p, keep_rest=keep_rest, first_weight=first_weight, key_ridge=key_ridge, map_ridge=map_ridge,
                        cap=(float(m.group(1)), float(m.group(2))), s=s, neurons=nj, thinking=thinking, seed=c.seed or 0,
                        prior_max_tokens=prior_max_tokens, progress=s_.progress)
    lines = [f"写像 {d['name']} → {d['path']}",
             f"作成に使った質問 {d['questions_fit']}(確かめ用に残した質問 {d['questions_held_out']})、書き込みたくない場面の返事 {d['background_fit']}"
             f"(確かめ用 {d['background_held_out']})、決め手の位置 {d['decisive']} / 返事の位置 {d['positions']}"
             + (f"、読めなかった質問 {len(d['skipped'])}" if d["skipped"] else ""),
             f"上書きするニューロン: {'渡された番号' if d['neurons_from'] == 'given' else '働きの小さい順'}"]
    for row in d["layers"]:
        st = row.get("held_out") or row["fit"]
        which = "確かめ用の質問" if row.get("held_out") else "作成に使った質問(甘い値)"
        lines.append(f"L{row['layer']}(階数 {row['rank']}、{which}での見込み): ゲートが開いた決め手の位置 {_pct(st['gate_open_decisive'])}、"
                     f"開いた背景の位置 {_pct(st['gate_open_background'])}、ほぼ 1 を返す鍵 {_num(st['one_mean'])} ± {_num(st['one_sd'])}")
        for r in st["ranks"]:
            lines.append(f"    階数 {r['rank']:>4}(ニューロン {r['units']:>4}): 向きの一致 {_num(r.get('cos'))}、書く大きさ {_num(r.get('size'))}、"
                         f"背景に書く大きさ {_num(r.get('background_size'), '.4f')}")
        lines.append(f"    ユニット: {row['unit']}(階数を減らすなら後ろに !rR)")
    lines += ["見込みは読んだ行からの計算です。gne nw map-check --unit … --contrast … で、当てて測ってください。"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "map-check", "nw map-check")
def nw_map_check(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                 contrast: Path = typer.Option(..., "--contrast", help="写像を作った対照集合"),
                 subset: str = typer.Option("odd", "--subset", help="測る質問: odd(既定。作成が even のとき、使っていない側)/ even / all"),
                 max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="教える返事の長さ(既定は写像を作ったときの値)"),
                 replies: int = typer.Option(4, "--replies", help="読んで確かめる返事の数(狙う場面と、dont_touch から)。0 で作らない"),
                 reply_tokens: int = typer.Option(64, "--reply-tokens", help="読んで確かめる返事の長さ"),
                 thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="返事を思考あり / なしで作る(省くとモデルの既定)"),
                 prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """FiSH+ の写像のユニットを当てて測る。作成に使っていない質問で、決め手の位置のいちばん確からしいトークンが教えるトークンになった
    割合、dont_touch の返事でいちばん確からしいトークンが変わった割合、層の出口の残差の変化と教える値の向きの一致・倍率を出し、
    当てた返事を数件並べる。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe)
    d = s.nw_map_check(r, contrast, subset=subset, max_tokens=max_tokens, replies=replies, reply_tokens=reply_tokens, thinking=thinking,
                       prior_max_tokens=prior_max_tokens, progress=s.progress)
    lines = [f"ユニット: {'、'.join(d['units'])}(測った質問 {d['questions']}、決め手の位置 {d['decisive']} / {d['positions']})",
             f"決め手の位置で、いちばん確からしいトークンが教えるトークン: {_pct(d['taught_top1'])}(当てる前 {_pct(d['taught_top1_base'])})",
             f"dont_touch の返事で、いちばん確からしいトークンが変わった位置: {_pct(d['background_flip'])}({d['background_positions']} 位置)"]
    for g, x in d["groups"].items():
        lines.append(f"    {g}: 質問 {x['questions']}、変わった位置 {_pct(x['flip_share'])}、残差の変化の大きさ {_num(x['change_size'], '.4f')}")
    lines.append(f"層 {d['measured_layer']} の出口の残差の変化と教える値: 向きの一致 {_num(d['cos'])}、教える値に合わせる倍率 {_num(d['scale_to_match'])}")
    for x in d["replies"]:
        lines.append(f"[{x['group']}] {x['q'][:80]}")
        lines.append(f"    当てた返事: {x['reply'][:200]!r}")
        lines.append(f"    当てる前:   {x['base'][:200]!r}")
        if "taught" in x:
            lines.append(f"    教える返事: {x['taught'][:200]!r}")
    lines += d["notes"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "maps", "nw maps")
def nw_maps(c: Common, holder: dict):
    """保存してある FiSH+ の写像の一覧。"""
    s = holder["session"] = c.session()
    rows = s.nw_maps()
    lines = [f"{x['name']}: " + ("読めません(" + x["error"] + ")" if "error" in x else
                                 "、".join(f"L{y['layer']} 階数 {y['rank']}" for y in x["layers"]) + f"、対照集合 {x['contrast']}") for x in rows]
    return {"maps": rows}, "\n".join(lines) or "写像はありません(gne nw map で作ります)", 0


@gne_command(heads_app, "geometry", "heads geometry")
def heads_geometry(c: Common, holder: dict,
                   name: str = typer.Option(..., "--name", help="heads writes の保存名(<root>/heads/<model_id>/<名前>.writes.npz)"),
                   parts: str = typer.Option("layer", "--parts", help="行の単位: layer(層ごと)/ attn,mlp(注意の出力全体と MLP の出力全体。注意の出力全体は線形注意の層では線形注意の出力)/ layer,attn,mlp"),
                   normalize: str = typer.Option("both", "--normalize", help="特異値分解の前に行(層)の大きさをそろえるか: rows / none / both(両方を出す)"),
                   top_k: Optional[int] = typer.Option(None, "--top-k", help="寄与率・層ごとの説明率・保存する向きを何番目まで出すか(既定 6)"),
                   layers: Optional[str] = typer.Option(None, "--layers", help="使う層(例 10-30、既定は材料の全部の層)"),
                   min_half_cos: Optional[float] = typer.Option(None, "--min-half-cos", help="信用しない印の基準(半分どうしの cos がこれ未満の行。既定 0.5)"),
                   compare: Optional[str] = typer.Option(None, "--compare", help="比べる方向ベクトル(カンマ区切り。既定は heads refine の方向 <名前>_r1 などがあればそれ)"),
                   exclude_dims: Optional[str] = typer.Option(None, "--exclude-dims", help="計算から除く残差の次元(例 1234,567。行ごとの上位の次元を見て決める)"),
                   out_name: Optional[str] = typer.Option(None, "--out-name", help="結果の保存名(既定は --name と同じ)"),
                   permutations: Optional[int] = typer.Option(None, "--permutations", help="A と B のラベルを入れ替えて作る基準の回数(質問ごとの更新 <名前>.writes_q.npz があるときだけ。既定 200、0 で切る)"),
                   perm_seed: int = typer.Option(0, "--perm-seed", help="ラベルの入れ替えの乱数"),
                   export_direction: Optional[str] = typer.Option(None, "--export-direction", help="結果の向きを、この名前の方向ベクトルとして保存する(--export-from と一緒に)"),
                   export_from: Optional[str] = typer.Option(None, "--export-from", help="保存する向き: svd-rows:K / svd-none:K(特異値分解の K 番目、全部の層に同じ向き)/ within:K(各層の質問に沿った分解の取り残しの K 番目)/ update・update-attn・update-mlp(その層が新しく足した分の向き = 層ごとの更新の差の向き。層全体・注意の出力全体・MLP の出力全体)"),
                   force_export: bool = typer.Option(False, "--force-export", help="同じ名前の方向ベクトルがあっても置き換える")):
    """heads writes の材料の、層ごとの更新ベクトル(A 側の平均の更新 − B 側の平均の更新。その層が残差に足した量)を比べる。
    層どうしのコサイン類似度の行列、特異値分解(行の大きさをそろえる・そろえない。基準は、行が直交していたときの値と、半分どうしの
    差から作る雑音の目安)、質問を半分ずつに分けた差どうしの一致、方向ベクトルとの cos、同じ重みを 2 回使うモデルでは 1 回目と 2 回目、
    heads refine の方向との cos。heads writes --save-q で質問ごとの更新を保存してあれば、ラベル入れ替えの基準と、同じ層の中で
    質問ごとの差を分解した結果(1 本の方向で説明できる割合・取り残しの向きとその安定度)も出す。モデルは流さない(GPU を使わない)。
    かたまりや上位の向きは、更新の差が似ていることしか示さない(A と B の質問の話題・長さの違いも映る)。"""
    from .geometry import HALF_COS_MIN, PERMUTATIONS, TOP_K, human_lines
    s = holder["session"] = c.session()
    d = s.heads_geometry(name, parts=parts, normalize=normalize, top_k=TOP_K if top_k is None else top_k, layers=layers,
                         min_half_cos=HALF_COS_MIN if min_half_cos is None else min_half_cos, compare=compare,
                         exclude_dims=exclude_dims, out_name=out_name,
                         permutations=PERMUTATIONS if permutations is None else permutations, seed=perm_seed)
    lines = human_lines(d)
    if export_direction or export_from:
        if not (export_direction and export_from):
            raise GneError("BAD_ARGS", "--export-direction(名前)と --export-from(svd-rows:K など)は一緒に渡します")
        e = s.heads_geometry_export(d["name"], export_direction, export_from, force=force_export)
        d["export"] = e
        lines.append(f"方向ベクトル {e['name']} を保存しました: {e['path']}({e['source']}、層 {e['layers']}、"
                     f"選ぶ層の残差の平均の差との cos {_f(e.get('cos_select'), '+.3f')})")
        lines += ["  " + n["text"] for n in e["notes"]]
        lines.append(f"  使い方: gne direction score --name {e['name']} / gne heads writes --name {e['name']} / "
                     f"gne headproj ablate --direction {e['name']} --per-layer")
    return d, "\n".join(lines), 0


# --- Inkling 2: 中を読むだけの道具(gne/inkling_read.py、docs/inkling2.md) -------------------------------------------------------

_INK_SPEC = typer.Option(..., "--spec", exists=True, help="対照集合(公開のひな形: prompts_a / prompts_b、または user_prompts と system_a)")
_INK_MAX = typer.Option(None, "--max-prompts", help="各側の質問の数の上限")
_INK_NAME = typer.Option(None, "--name", help="結果を <root>/inkling/<model_id>/<名前>.<種類>.json に書く(省くとひな形の名前)")


def _ink_reader(c: Common, holder: dict):
    from .inkling_read import Reader
    s = holder["session"] = c.session()
    return s, Reader(s, progress=c.progress)


def _ink_save(s, name: str, kind: str, d: dict, arrays: dict | None = None) -> str:
    import re as _re

    import numpy as np
    if not _re.fullmatch(r"[\w.\-]+", name):
        raise GneError("BAD_ARGS", f"名前 {name!r} は英数字・_・-・. だけにしてください")
    out = s.store.root / "inkling" / s.meta.model_id
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.{kind}.json"
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    if arrays:
        np.savez(out / f"{name}.{kind}.npz", **arrays)
    return str(p)


def _ink_convs(spec: Path, max_prompts: Optional[int]):
    from .inkling_read import load_contrast
    A, B, nm = load_contrast(spec)
    if max_prompts:
        A, B = A[:max_prompts], B[:max_prompts]
    return A, B, nm


def _ink_step(st: dict) -> str:
    p = f"・{st['pass']} 回目" if st["pass"] else ""
    return f"段 {st['step']:>2}(層 {st['layer']}{p}、流れ {st['stream']})"


@gne_command(inkling_app, "read", "inkling read")
def inkling_read_cmd(c: Common, holder: dict,
                     text: str = typer.Option(..., "--text", "-t", help="ユーザーの発話(チャットテンプレートに入れて流す)"),
                     names: str = typer.Option("l_out,ffn_mix,attn_out,ffn_out", "--names",
                                               help="捕まえる名前(カンマ区切り。gne probe --list-names で見える名前。段は実行順)"),
                     steps: Optional[str] = typer.Option(None, "--steps", help="段(例 18-29。省くと全部)"),
                     out: Path = typer.Option(..., "--out", help="書き出す .npz(名前-段 → (トークン, 値))")):
    """段ごとの値を捕まえて .npz に書く(読むだけ。値の意味は docs/inkling2.md の「中を読む」)。"""
    import numpy as np

    from .inkling_read import want
    s, r = _ink_reader(c, holder)
    bases = [x.strip() for x in names.split(",") if x.strip()]
    ids = r.ids(text)
    r.fit([ids])
    cap = r.run(ids, want(bases, parse_layers(steps)))
    if not cap:
        raise GneError("NOT_FOUND", f"{', '.join(bases)} がグラフにありません", "gne probe --list-names で名前を確かめてください")
    np.savez(out, **cap)
    lines = [f"{out}({len(ids)} トークン、{len(cap)} 個)"] + [f"  {k}: {tuple(v.shape)}" for k, v in sorted(cap.items())[:40]]
    return {"path": str(out), "n_tokens": len(ids), "names": {k: list(v.shape) for k, v in cap.items()}}, "\n".join(lines), 0


@gne_command(inkling_app, "check", "inkling check")
def inkling_check_cmd(c: Common, holder: dict,
                      spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "question_kinds.json",
                                                "--spec", exists=True, help="質問を取る対照集合(A 側の最初の質問を使う)"),
                      steps: Optional[str] = typer.Option(None, "--steps", help="段(省くと全部)")):
    """捕まえた値を、別の計算(流れの和・混ぜ方・繰り返しのゲート・W_o・短い畳み込み・専門家の和・SiTU)と突き合わせる。"""
    import numpy as np

    from .inkling_read import check
    s, r = _ink_reader(c, holder)
    A, _, _ = _ink_convs(spec, 1)
    d = check(r, A[0], steps=parse_layers(steps))
    lines = [f"突き合わせ({d['n_tokens']} トークン、段 {len(d['steps'])} 個)。値は相対誤差 ‖捕捉 − 計算‖ / ‖捕捉‖ の中央値 / 最大"]
    lines += [f"  {k}: {v['median']:.2e} / {v['max']:.2e}({v['n']} 件)" for k, v in d["errors"].items()]
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "mix", "inkling mix")
def inkling_mix_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                    positions: str = typer.Option("all", "--positions", help="平均するトークン: all / last"),
                    name: Optional[str] = _INK_NAME):
    """各段の深さ方向の注意の重み: attention と MLP の入力が、それまでのどの流れをどれだけ読むか、繰り返しのメッセージが前の回の
    どの流れを読むか、最後の出力の混ぜ方(対照集合の両側の質問で平均)。"""
    import numpy as np

    from .inkling_read import mix_summary
    if positions not in ("all", "last"):
        raise GneError("BAD_ARGS", "--positions は all か last です")
    s, r = _ink_reader(c, holder)
    A, B, nm = _ink_convs(spec, max_prompts)
    d = mix_summary(r, A + B, positions=positions)
    d["path"] = _ink_save(s, name or nm, "mix", d)
    fmt = lambda labels, ws: " · ".join(f"{lab} {w:.2f}" for lab, w in zip(labels, ws, strict=True))  # noqa: E731
    lines = [f"深さ方向の注意の重み({d['n_convs']} 会話、{'全トークン' if positions == 'all' else '最後のトークン'}の平均)。"
             "並びは、取っておいた流れの新しい順、最後が今の状態"]
    for st in d["steps"]:
        parts = []
        if "attn" in st:
            a = st["attn"]
            parts.append("attn " + (fmt(a["labels"], a["weights"][0]) if not a["queries"] else
                                    " / ".join(f"{q}: {fmt(a['labels'], w)}" for q, w in zip(a["queries"], a["weights"], strict=True))))
        f = st["ffn"]
        parts.append("ffn " + fmt(f["labels"], f["weights"][0]))
        if "msg" in st:
            m = st["msg"]
            parts.append("msg " + " / ".join(f"{q}: {fmt(m['labels'], w)}" for q, w in zip(m["queries"], m["weights"], strict=True)))
        lines.append(f"{_ink_step(st)}  " + " | ".join(parts))
    if d["out"]:
        lines.append("最後の出力: " + fmt(d["out"]["labels"], d["out"]["weights"]))
    # 区分ごとのまとめ: MLP の入力が今の状態をどれだけ読むか
    for title, rows in _ink_groups(r.plan, d["steps"]):
        ws = [st["ffn"]["weights"][0][-1] for st in rows]
        lines.append(f"MLP の入力が今の状態を読む重み({title}): 平均 {np.mean(ws):.2f}、最小 {np.min(ws):.2f}、最大 {np.max(ws):.2f}")
    lines.append(f"保存: {d['path']}")
    return d, "\n".join(lines), 0


_INK_REGION = {"before": "繰り返しの前", "loop": "繰り返しの中", "after": "繰り返しの後"}


def _ink_region_title(plan, reg: str, p: int = 0) -> str:
    if reg == "before":
        return f"{_INK_REGION[reg]}(層 0〜{plan.core_start - 1})"
    if reg == "after":
        return f"{_INK_REGION[reg]}(層 {plan.core_end}〜{plan.n_stored - 1})"
    return f"{_INK_REGION[reg]}(層 {plan.core_start}〜{plan.core_end - 1}、{p} 回目)"


def _ink_groups(plan, rows: list[dict]):
    """表を 繰り返しの前 / 繰り返しの中(回ごと)/ 繰り返しの後 に分ける。"""
    from .inkling_read import region
    keys = []
    for r in rows:
        k = (region(plan, r["step"]), plan.step(r["step"])["pass"])
        if k not in keys:
            keys.append(k)
    return [(_ink_region_title(plan, reg, p), [r for r in rows if (region(plan, r["step"]), plan.step(r["step"])["pass"]) == (reg, p)])
            for reg, p in keys]


@gne_command(inkling_app, "residuals", "inkling residuals")
def inkling_residuals_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                          name: Optional[str] = _INK_NAME):
    """残差の定義の比べ(読むだけ)。(a) 流れの部分和 l_out と、副層が実際に読む混ぜた入力(MLP の ffn_mix、attention の attn_mix。
    全体を見る層は Q・K・V 別、2 回目以降は繰り返しのゲートの後も)で、最後のトークンの A − B の方向を段ごとに作り、向きの近さ(cos)と
    分かれ方(半分で作った方向で残りの半分を測った差 ÷ 標準偏差)を並べる。同じ層の回どうしの向き、3 回目の方向に沿った各回の
    ヘッド・副層の書き込み、深さ方向の注意の重みの A 側と B 側の違い、繰り返しのメッセージの強さも出す。方向は保存するが、
    方向で押す・射影する機能は、どの定義にするか決まるまで止めたまま。"""
    import numpy as np

    from .inkling_read import study
    s, r = _ink_reader(c, holder)
    plan = r.plan
    A, B, nm = _ink_convs(spec, max_prompts)
    d = study(r, A, B)
    D = d.pop("directions")
    d["path"] = _ink_save(s, name or nm, "residuals", d, {f"d_{k}": v for k, v in D.items()})
    f = lambda x, fm="+.2f": "—" if x is None or x != x else format(x, fm)  # noqa: E731
    med = lambda xs: float(np.median(xs)) if xs else float("nan")  # noqa: E731
    lines = [f"残差の定義の比べ(A {d['n_a']} 問・B {d['n_b']} 問、最後のトークン)。a = 流れの部分和、ffn = MLP が読む混ぜた入力、"
             "Q/K/V = attention が読む混ぜた入力(SWA の層は 1 つ)、ffn'・Q' = 繰り返しのゲートの後。分かれ方 = 半分で作った方向で残りの"
             "半分を測った A − B ÷ 標準偏差"]
    cols = [("l_out|ffn_mix", "a-ffn"), ("l_out|attn_mix_q", "a-Q"), ("ffn_mix|attn_mix_q", "ffn-Q"), ("attn_mix_q|attn_mix_k", "Q-K"),
            ("attn_mix_q|attn_mix_v", "Q-V"), ("ffn_mix|ffn_in", "ffn-ffn'"), ("attn_mix_q|attn_in_q", "Q-Q'")]
    lines.append("\n1. 向きの近さ(cos)と分かれ方")
    for title, rows in _ink_groups(plan, d["steps"]):
        lines.append(f"[{title}]")
        for x in rows:
            cs = "  ".join(f"{lab} {f(x['cos'][k])}" for k, lab in cols if k in x["cos"])
            sp = " ".join(f"{lab} {f(x['sep'].get(v), '.1f')}" for v, lab in (("l_out", "a"), ("ffn_mix", "ffn"), ("attn_mix_q", "Q"))
                          if v in x["sep"])
            lines.append(f"  段 {x['step']:>2} 層 {x['layer']:>2}  {cs}  | 分かれ方 {sp}")
        lines.append(f"  中央値: cos a-ffn {f(med([x['cos']['l_out|ffn_mix'] for x in rows]))}、cos ffn-Q "
                     f"{f(med([x['cos'].get('ffn_mix|attn_mix_q') for x in rows if 'ffn_mix|attn_mix_q' in x['cos']]))}、分かれ方 a "
                     f"{f(med([x['sep']['l_out'] for x in rows]), '.1f')} / ffn {f(med([x['sep']['ffn_mix'] for x in rows]), '.1f')}")
    lines.append("\n2. 同じ層の回どうしの向きの近さ(1-2 / 2-3 / 1-3)")
    for x in d["passes"]:
        lines.append(f"  層 {x['layer']:>2}  " + "  ".join(f"{lab} {'/'.join(f(v) for v in x[k])}"
                                                    for k, lab in (("l_out", "a"), ("ffn_mix", "ffn"), ("attn_mix_q", "Q"))))
    lines.append("\n3. 3 回目の方向(その層の段)に沿った各回の書き込みの A − B(attention 全体・MLP 全体、ヘッドは向きが 3 回目と逆で、"
                 "大きさが 3 回目の最大の 1 割以上のもの)。方向 a = 流れの部分和、b = MLP が読む混ぜた入力")
    for dn in ("a", "b"):
        n_opp = 0
        for x in [h for h in d["heads"] if h["direction"] == dn]:
            n_opp += len(x["opposite"])
            pp = "  ".join(f"{q['pass']}回目 attn {q['attn']:+.2f} ffn {q['ffn']:+.2f}" for q in x["passes"])
            op = ", ".join(f"{o['pass']}回目 H{o['head']} {o['value']:+.2f}(3回目 {o['pass3']:+.2f})" for o in x["opposite"][:6])
            lines.append(f"  [{dn}] 層 {x['layer']:>2}  {pp}" + (f"  逆向き: {op}" + (" …" if len(x["opposite"]) > 6 else "") if op else ""))
        lines.append(f"  [{dn}] 逆向きのヘッド(1・2 回目の延べ): {n_opp}(層 {plan.width} × ヘッド {len(d['heads'][0]['passes'][0]['heads'])} × 2 回)")
    lines.append(f"  ヘッドごとの書き込みの和と attn_out の差(相対、最大): {f(d['head_sum_rel_max'], '.1e')}")
    lines.append("\n4. 深さ方向の注意の重みの A 側と B 側の違い(重みの差の絶対値の和 ÷ 2。0 = 同じ、1 = まったく違う)")
    for title, rows in _ink_groups(plan, d["mix"]):
        lines.append(f"[{title}]")
        for x in rows:
            parts = [f"{side} 最後 {x[f'{side}_last']['tv']:.3f} 全体 {x[f'{side}_all']['tv']:.3f}" for side in ("attn", "ffn", "msg")
                     if f"{side}_last" in x]
            lines.append(f"  段 {x['step']:>2}  " + "  ".join(parts))
        lines.append(f"  最大: ffn 最後 {max(x['ffn_last']['tv'] for x in rows):.3f}、attn 最後 "
                     f"{max([x['attn_last']['tv'] for x in rows if 'attn_last' in x] or [0]):.3f}")
    lines.append("\n5. 繰り返しのメッセージの強さ(2 回目以降、全トークンの平均): ‖gain ⊙ メッセージ‖ ÷ ‖混ぜた入力‖ / ‖forget ⊙ 混ぜた入力‖ ÷ ‖混ぜた入力‖")
    for p in (2, 3):
        rows = [x for x in d["loop"] if x["pass"] == p]
        for step in sorted({x["step"] for x in rows}):
            xs = [x for x in rows if x["step"] == step]
            lines.append(f"  段 {step:>2}(層 {xs[0]['layer']}・{p} 回目)  " + "  ".join(
                f"{x['ctrl']} {x['gain_msg_rel']:.3f} / {x['forget_rel']:.3f}" for x in xs))
        if rows:
            lines.append(f"  {p} 回目の平均: gain·メッセージ {np.mean([x['gain_msg_rel'] for x in rows]):.3f}、forget "
                         f"{np.mean([x['forget_rel'] for x in rows]):.3f}")
    lines.append(f"\n保存: {d['path']}(方向は .npz)")
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "conv", "inkling conv")
def inkling_conv_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                     steps: Optional[str] = typer.Option(None, "--steps", help="段(省くと全部)"),
                     source: Optional[str] = typer.Option(None, "--from", help="方向を取る gne inkling residuals の結果の名前(省くとひな形の名前。無ければ作る)"),
                     name: Optional[str] = _INK_NAME):
    """attention と MLP の書き込みから方向を除いたとき、短い畳み込みの後に方向の成分がどれだけ残るか(実際の活性で)。方向は段ごとの
    A − B で、a = 流れの部分和、b = MLP が読む混ぜた入力(gne inkling residuals の結果)。素直な射影と、今のトークンの倍率で直した
    射影を比べる。"""
    import numpy as np

    from .inkling_read import conv_leak, study
    s, r = _ink_reader(c, holder)
    plan = r.plan
    A, B, nm = _ink_convs(spec, max_prompts)
    src = s.store.root / "inkling" / s.meta.model_id / f"{source or nm}.residuals.npz"
    if src.exists():
        z = np.load(src)
        dirs = {"a": z["d_l_out"], "b": z["d_ffn_mix"]}
    else:
        D = study(r, A, B)["directions"]
        dirs = {"a": D["l_out"], "b": D["ffn_mix"]}
    d = conv_leak(r, A + B, dirs, steps=parse_layers(steps))
    d["directions_from"] = str(src) if src.exists() else "computed"
    d["path"] = _ink_save(s, name or nm, "conv", d)
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    lines = ["短い畳み込みの後に残る方向の成分(残る割合 = 射影の後の成分 ÷ 元の成分、二乗平均)。素直 = r を除く(今のトークンの倍率の分 + "
             "前のトークンからの漏れ)、直した = normalize(g⊙r) を除く。副作用 = 方向のほかの部分の変化 ÷ 書き込みの大きさ。"
             f"方向: {d['directions_from']}"]
    for title, rows in _ink_groups(plan, d["rows"]):
        lines.append(f"[{title}]")
        for x in rows:
            lines.append(f"  段 {x['step']:>2} {x['kind']:4} [{x['direction']}]  素直 {f(x['left_naive'])}(今 {f(x['left_naive_now'])} "
                         f"前 {f(x['left_naive_past'])})  直した {f(x['left_corrected'])}  副作用 素直 {f(x['side_naive'])} "
                         f"直した {f(x['side_corrected'])}  再計算の差 {x['recompute_rel']:.1e}")
    for kind in ("attn", "ffn"):
        for dn in ("a", "b"):
            xs = [x for x in d["rows"] if x["kind"] == kind and x["direction"] == dn]
            if xs:
                lines.append(f"{kind} [{dn}]: 素直な射影で残る割合 中央値 {np.median([x['left_naive'] for x in xs]):.3f}(最大 "
                             f"{np.max([x['left_naive'] for x in xs]):.3f})、直した射影 {np.median([x['left_corrected'] for x in xs]):.3f}"
                             f"(最大 {np.max([x['left_corrected'] for x in xs]):.3f})、副作用 素直 "
                             f"{np.median([x['side_naive'] for x in xs]):.3f} 直した {np.median([x['side_corrected'] for x in xs]):.3f}")
    lines.append(f"保存: {d['path']}")
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "chips-trial", "inkling chips-trial")
def inkling_chips_trial_cmd(c: Common, holder: dict,
                            spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "pirate_tone.json",
                                                      "--spec", exists=True, help="user_prompts・system_a/b・validate のあるひな形"),
                            name: str = typer.Option("trial", "--name", help="結果を <root>/inkling/<model_id>/<名前>.chips/ に書く(流し直すと済んだ組は飛ばす)"),
                            ks: str = typer.Option("4,8,16,32", "--ks", help="ヘッドの組の大きさ"),
                            strengths: str = typer.Option("1,2,4,8", "--strengths", help="強さ s(どの部品も同じ)"),
                            whole_ks: str = typer.Option("2,4", "--whole-ks", help="attention 全体の組の層の数"),
                            whole_strengths: str = typer.Option("1,2,4", "--whole-strengths"),
                            gate: str = typer.Option("after", "--gate", help="2・3 回目の MLP の入力: after(繰り返しのゲートの後)/ before"),
                            keep_stream_start: bool = typer.Option(False, "--keep-stream-start", help="流れが始まる層(0・6・12・18)の attention も候補に入れる"),
                            n_build: Optional[int] = typer.Option(None, "--n-build", help="方向と順位に使う質問の数(省くと全部)"),
                            n_val_a: int = typer.Option(30, "--n-val-a", help="A 側の応答の数"),
                            n_val_b: int = typer.Option(15, "--n-val-b", help="B 側の応答の数"),
                            n_kl: int = typer.Option(30, "--n-kl", help="中の値と最後のトークンの KL を測る質問の数(各側)"),
                            max_tokens: int = typer.Option(1024, "--max-tokens"),
                            all_kinds: bool = typer.Option(False, "--all-kinds", help="ヘッドだけの組の後に、MLP 全体・専門家のニューロンも入れた組"
                                                           "(hw = ヘッド + attention 全体 + MLP 全体、all = それにニューロン)を同じ格子で足す"),
                            all_ks: str = typer.Option("8,16,32", "--all-ks", help="--all-kinds の組の大きさ"),
                            answer_check: bool = typer.Option(False, "--answer-check", help="最後に、思考の後の回答の始まりでの確かめ"
                                                              "(2 つ目の方向・射影の続き方・強い組の思考)を 1 回だけ")):
    """[試し] Inkling 2 で、CHiPS の形の取り除き(ヘッド・attention 全体の書き込みから方向の成分を引く LoRA)が応答で効くかを、
    決まった格子(組の大きさ × 強さ)で確かめる。ふつうの機能ではない。方向は MLP が読む混ぜた入力(層 6〜17 は 3 回目)、射影は
    短い畳み込みの今のトークンの倍率で直した形。docs/inkling2.md の「CHiPS の試し」。"""
    import numpy as np

    from .inkling_chips import broken, candidates_all, region_of, trial, trial_all
    if gate not in ("after", "before"):
        raise GneError("BAD_ARGS", "--gate は after か before です")
    s = holder["session"] = c.session()
    fl = lambda x: tuple(float(v) for v in x.split(",") if v.strip())  # noqa: E731
    il = lambda x: tuple(int(v) for v in x.split(",") if v.strip())  # noqa: E731
    out = s.store.root / "inkling" / s.meta.model_id / f"{name}.chips"
    res = trial(s, spec, out, ks=il(ks), strengths=fl(strengths), whole_ks=il(whole_ks), whole_strengths=fl(whole_strengths),
                gate=gate, skip_stream_start=not keep_stream_start, n_build=n_build, n_val_a=n_val_a, n_val_b=n_val_b, n_kl=n_kl,
                max_tokens=max_tokens, progress=c.progress)
    if all_kinds:
        res = trial_all(s, spec, out, ks=il(all_ks), strengths=fl(strengths), gate=gate, skip_stream_start=not keep_stream_start,
                        n_build=n_build, n_val_a=n_val_a, n_val_b=n_val_b, n_kl=n_kl, max_tokens=max_tokens, progress=c.progress)
    if answer_check:
        from .inkling_chips import answer_check as _answer_check
        res = _answer_check(s, spec, out, gate=gate, n_val_a=n_val_a, n_val_b=n_val_b, max_tokens=max_tokens, progress=c.progress)
    f = lambda x, fm=".2f": "—" if x is None or x != x else format(x, fm)  # noqa: E731
    cnt = lambda r, sd: (f"一致 {r[sd]['counts'].get('match', 0)}/{r[sd]['counts']['n']} 空 {r[sd]['counts']['empty']} "  # noqa: E731
                         f"繰り返し {r[sd]['counts']['loop']} 切れた {r[sd]['counts']['at_limit']}")
    lines = [f"[試し] CHiPS の形の取り除き({res['config']['spec']}、方向は MLP の入力・2/3 回目は {res['config']['gate']}、"
             f"流れの始まりの層の attention {'を外す' if res['config']['skip_stream_start'] else 'も入れる'})"]
    lines.append("順位(基準の段での A − B の書き込み、上位 16 個。括弧は 1・2・3 回目):")
    pos = sorted([r for r in res["rank"] if r["head"] is not None and r["value"] > 0], key=lambda r: -r["value"])
    for r in pos[:16]:
        bp = " / ".join(f(r["by_pass"][k]) for k in sorted(r["by_pass"]) if k != "0")
        lines.append(f"  層 {r['layer']:>2} H{r['head']:<2} {r['value']:+.3f}" + (f"({bp})" if bp else ""))
    ra = res.get("rank_all")
    if ra:
        plan = s.weights.inkling
        lines.append(f"全部の種類の順位: 専門家の重みの下ごしらえ {ra['expert_q']['seconds']:.0f} 秒(q {ra['expert_q']['q_mb']:.0f} MB)、"
                     f"順位 {ra['seconds']:.0f} 秒、最大のメモリ(RSS){ra['max_rss_mb_after_rank']:.0f} MB。ニューロンの和と MLP の書き込みの差 "
                     f"{ra['neuron_sum_vs_ffn_out_rel']['median']:.1e} / {ra['neuron_sum_vs_ffn_out_rel']['max']:.1e}")
        allc = candidates_all(plan, ra, ("head", "attn", "ffn", "neuron"), skip_stream_start=res["config"]["skip_stream_start"])
        for k in (8, 16, 32, 100):
            sub = allc[:k]
            kinds = {kk: sum(1 for r in sub if r["kind"] == kk) for kk in ("head", "attn", "ffn", "neuron")}
            regs = {rg: sum(1 for r in sub if region_of(plan, r["layer"]) == rg) for rg in ("loop", "after")}
            lines.append(f"  上位 {k}: {kinds}、区分 {regs}")
        lines.append("  ニューロンの集中: " + "; ".join(f"{k} 専門家 {v['experts']}・層 {v['layers']}・上位 5 専門家の割合 {f(v['share_top5_experts'])}"
                                                for k, v in ra["concentration"].items()))
    for ck in res.get("ffn_lora_checks", []):
        lines.append(f"MLP の LoRA の確かめ: 層 {ck['layer']}({ck['type']}、倍率 {'あり' if ck['has_scale'] else 'なし'}、"
                     f"{'全体' if ck['units'][0][1] == 'ffn' else 'ニューロン'}、選ばれたトークン {ck['n_tokens_selected']}/{ck['n_tokens']})、"
                     f"畳み込みの前 {ck['rel_pre']:.1e}・後 {ck['rel_post']:.1e}、r の成分の変化 測った {ck['r_change_measured']:+.3f} / "
                     f"式 {ck['r_change_formula']:+.3f}、LoRA {ck['lora_bytes'] / 2**20:.2f} MB")
    lines.append(f"無介入: A {cnt(res['base'], 'A')}、B {cnt(res['base'], 'B')}")
    lines.append("組: 残る差 = 書き換えた後の A − B ÷ 元の A − B(最後に混ぜた出力・区分ごとの中央値)、KL = 最後のトークンの分布の差")
    for k, r in res["sets"].items():
        if r.get("same_as"):
            lines.append(f"  {k:<22} {r['same_as']} と同じ部品(流し直さない)")
            continue
        kr = r["keep_by_region"]
        reg = " ".join(f"{x} {f(kr.get(x))}" for x in ("before", "pass1", "pass2", "pass3", "after"))
        rep = f"  A {cnt(r, 'A')}  B {cnt(r, 'B')}  壊れた {broken(r)}" if "A" in r else ""
        lines.append(f"  {k:<22} 出力 {f(r['keep_out'])}  [{reg}]  KL A {f(r['kl_a'], '.3f')} B {f(r['kl_b'], '.3f')}{rep}")
    lines.append(f"層 0〜5 と 18〜23 の比べ: 目標の縮め方 {f(res.get('region_target_reduction'))}、選んだ強さ {res.get('region_pick')}")
    lines.append(f"いちばん良い組: {res.get('best')}、いちばん悪い組: {res.get('worst')}")
    le = res.get("loop_effect")
    if le:
        for kind in ("attn", "msg"):
            b0, b1 = np.array(le["base"][kind]), np.array(le["best"][kind])
            lines.append(f"いちばん良い組での {kind}(A − B、段 6〜41): 1 回目 {b0[6:18].sum():+.2f}→{b1[6:18].sum():+.2f}、"
                         f"2 回目 {b0[18:30].sum():+.2f}→{b1[18:30].sum():+.2f}、3 回目 {b0[30:42].sum():+.2f}→{b1[30:42].sum():+.2f}")
    ac = res.get("answer_check")
    if ac:
        lines.append("回答の始まりでの確かめ:")
        if "dir_build" in ac:
            lines.append("  2 つ目の方向を作った応答: " + "、".join(f"{sd} {v['with_answer']}/{v['n']}(回答の始まり 中央値 {v['answer_pos_median']:.0f} トークン目)"
                                                         for sd, v in ac["dir_build"].items()))
        if "cos_by_region" in ac:
            lines.append("  最後の質問のトークンの方向との cos(区分ごとの中央値): " + "、".join(f"{rg} {v['median']:+.2f}" for rg, v in ac["cos_by_region"].items())
                         + f"、最後の出力 {ac['cos_out']:+.2f}")
        tr = ac.get("trajectory")
        if tr:
            lines.append(f"  最後の質問のトークンの方向への射影の A − B(書き換える前の応答 A {tr['n']['A']}・B {tr['n']['B']}、位置の区切りごと):")
            lines.append("    " + " | ".join(tr["buckets"]))
            for rg, v in tr["gap"].items():
                lines.append(f"    {rg}: " + " | ".join(f(v[b]) for b in tr["buckets"]))
        for key, row in (ac.get("reruns") or {}).items():
            for dname, d in row.items():
                parts = [f"{m}: 出力 {f(x['keep_out'])} 3 回目 {f(x['keep_by_region'].get('pass3'))}" for m, x in d.items() if m not in ("A", "B")]
                rep = f"  A {cnt(d, 'A')}  B {cnt(d, 'B')}" if "A" in d else ""
                lines.append(f"  {key} を {dname} で: " + "; ".join(parts) + rep)
    lines.append(f"保存: {out}")
    return {k: v for k, v in res.items() if k != "rank"} | {"rank_top": pos[:32], "path": str(out)}, "\n".join(lines), 0


def _ink_trial_units(c: Common, s, trial: Optional[Path], name: str, set_key: Optional[str], units: Optional[str]):
    from .inkling_chips import units_of
    d = trial or (s.store.root / "inkling" / s.meta.model_id / f"{name}.chips")
    if not (d / "directions.npz").exists():
        raise GneError("BAD_ARGS", f"試しの結果がありません: {d}", "--name か --trial で chips-trial の出力を指定してください")
    if units:
        us = json.loads(units)
    elif set_key:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        if set_key not in res["sets"]:
            raise GneError("BAD_ARGS", f"組 {set_key!r} がありません", "chips-trial の表の組の名前を指定してください")
        us = units_of(res["sets"][set_key])
    else:
        raise GneError("BAD_ARGS", "--set か --units を指定してください")
    return d, [[int(u[0]), str(u[1]), u[2], float(u[3])] for u in us]


_INK_TRIAL = typer.Option(None, "--trial", help="chips-trial の出力のフォルダ(省くと --name から。焼き込んだ GGUF で確かめるときに要る)")
_INK_SET = typer.Option(None, "--set", help="chips-trial の組の名前(例 all_k16_s2)")
_INK_UNITS = typer.Option(None, "--units", help='部品の JSON([[層, "head"|"attn"|"ffn"|"neuron", 番号, 強さ], ...])')


@gne_command(inkling_app, "chips-bake", "inkling chips-bake")
def inkling_chips_bake_cmd(c: Common, holder: dict, out: Path = typer.Option(..., "--out", help="書き出す GGUF"),
                           name: str = typer.Option("trial", "--name"), trial: Optional[Path] = _INK_TRIAL,
                           set_key: Optional[str] = _INK_SET, units: Optional[str] = _INK_UNITS,
                           requant: str = typer.Option("auto", "--requant", help="書き換えるテンソルの型: auto(既定。元の型・元の大きさで書き、"
                                                       "編集の 1 割以上が残らないテンソルだけ Q8_0)・keep(いつも元の型)・q8_0・f16")):
    """[試し] chips-trial の組を GGUF に焼き込む(LoRA と同じ変化量。GPU は使わない)。層 6〜17 の重みは 3 回で共有なので、
    焼き込みも LoRA と同じく 3 回すべてに効く。専門家ごとの倍率(ffn_down_exps.scale)はそのままにし、変化量を倍率で割って入れる。"""
    from types import SimpleNamespace

    import numpy as np

    from .inkling_chips import bake, layer_refs
    s = holder["session"] = c.session()
    d, us = _ink_trial_units(c, s, trial, name, set_key, units)
    if Path(out).resolve() == Path(s.weights.path).resolve():
        raise GneError("BAD_ARGS", "出力が元のファイルと同じです")
    z = np.load(d / "directions.npz")
    refs = layer_refs(s.weights.inkling, {k: z[k] for k in ("ffn_mix", "ffn_in", "out")}, "after")
    r = bake(SimpleNamespace(w=s.weights, plan=s.weights.inkling), us, refs, Path(out), requant=requant)
    lines = [f"[試し] 焼き込み: {r['path']}({r['bytes'] / 2**30:.2f} GiB、元 {r['bytes_src'] / 2**30:.2f} GiB)"]
    for m in r["modified"]:
        lines.append(_inkling_bake_line(m))
    if any((m.get("edit_kept") or 1.0) < 0.9 for m in r["modified"]):
        lines.append("  注意: 量子化し直しで編集の 1 割以上が消えたテンソルがあります(--requant q8_0 か f16 で書き直せます)")
    lines.append(f"記録: {r['sidecar']}")
    return r, "\n".join(lines), 0


@gne_command(inkling_app, "chips-bake-check", "inkling chips-bake-check")
def inkling_chips_bake_check_cmd(c: Common, holder: dict,
                                 mode: str = typer.Option(..., "--mode", help="lora(元のモデル + LoRA)・baked(焼き込んだ GGUF)・replies(応答だけ)"),
                                 save: Path = typer.Option(..., "--save", help="測った値を書く JSON"),
                                 against: Optional[Path] = typer.Option(None, "--against", help="比べる lora 側の JSON"),
                                 name: str = typer.Option("trial", "--name"), trial: Optional[Path] = _INK_TRIAL,
                                 set_key: Optional[str] = _INK_SET, units: Optional[str] = _INK_UNITS,
                                 spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "pirate_tone.json",
                                                           "--spec", exists=True),
                                 n_a: int = typer.Option(4, "--n-a"), n_b: int = typer.Option(2, "--n-b"),
                                 reply_tokens: int = typer.Option(256, "--reply-tokens"),
                                 recipe: Optional[Path] = typer.Option(None, "--recipe", help="gne heads pipeline のレシピ(--mode lora。方向はレシピの方向)"),
                                 direction: Optional[Path] = typer.Option(None, "--direction", help="方向の .npz(gne heads pipeline の方向。焼き込んだ GGUF で測るとき)")):
    """[試し] 焼き込みの確かめ。同じ組で、元のモデル + LoRA(--mode lora)と焼き込んだ GGUF(-m に焼き込んだもの、--mode baked)の
    中の値(各段の MLP の入力と最後に混ぜた出力の、方向への射影)と貪欲の応答を比べる。--mode replies は中の値を読めない
    llama.cpp(名前の patch なし)で読み込んで応答だけ。"""
    from .inkling_chips import bake_check, bake_compare
    if mode not in ("lora", "baked", "replies"):
        raise GneError("BAD_ARGS", "--mode は lora・baked・replies です")
    s = holder["session"] = c.session()
    ds = None
    if recipe is not None:                                     # gne heads pipeline のレシピ: 方向はレシピの方向
        from .headproj import proj_heads
        from .inkling_pipeline import chips_unit
        rr = s.recipe(path=recipe)
        hs = [p for p in proj_heads(rr) if p.s]
        # 測る向きはレシピの既定の方向(残りから追加の合わせたレシピなら元の一括の方向)。LoRA はレシピのもの(いくつかの方向もまとめる)
        ds = s.direction_set(rr.default_direction or hs[0].direction)
        units = json.dumps([chips_unit(p) + [p.direction] for p in hs])
        lora_path = (s.lora_for(rr) or [[None]])[0][0] if mode == "lora" else None
    elif direction is not None:
        from .direction import DirectionSet
        ds = DirectionSet.load(direction)
    if mode != "lora" and not units and not set_key:          # 焼き込んだ GGUF の記録(<GGUF>.chips.json)の組
        side = Path(str(s.weights.path) + ".chips.json")
        if side.exists():
            units = json.dumps(json.loads(side.read_text(encoding="utf-8"))["units"])
    if ds is not None:
        d, us = None, [[int(u[0]), str(u[1]), u[2], float(u[3]), *(u[4:5])] for u in json.loads(units)]
    else:
        d, us = _ink_trial_units(c, s, trial, name, set_key, units)
    r = bake_check(s, d, us, spec, mode=mode, n_a=n_a, n_b=n_b, reply_tokens=reply_tokens, ds=ds,
                   lora_path=locals().get("lora_path"))
    r["model"] = Path(s.weights.path).name
    Path(save).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    g = r["greedy"]
    lines = [f"[試し] 焼き込みの確かめ({mode}、{Path(s.weights.path).name}): 応答 {len(g['tokens'])} 個、{g['n_tokens']} トークン、"
             f"{g['n_tokens'] / max(g['seconds'], 1e-9):.1f} トークン/秒"]
    if against:
        lo = json.loads(Path(against).read_text(encoding="utf-8"))
        if lo["units"] != r["units"]:
            raise GneError("BAD_ARGS", "比べる JSON と組が違います")
        cmp = bake_compare(s.weights.inkling, lo, r)
        r["compare"] = cmp
        Path(save).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        for rg, v in (cmp.get("proj_by_region") or {}).items():
            lines.append(f"  {rg}: 差 ÷ LoRA の動き(中央値){v['diff_over_edit_median']:.3f}、差 ÷ 元(最大){v['diff_over_base_max']:.2e}、"
                         f"LoRA の動き ÷ 元(中央値){v['edit_over_base_median']:.3f}")
        if "out" in cmp:
            lines.append("  最後に混ぜた出力: 差 ÷ LoRA の動き " + ", ".join(f"{x:.3f}" for x in cmp["out"]["diff_over_edit"]))
        gg = cmp["greedy"]
        lines.append(f"  貪欲の応答: 同じ {gg['same']}/{gg['n']}、最初に違うトークン {gg['first_diff']}、長さ {gg['lens']}、"
                     f"速さ LoRA {gg['tok_per_s'][0]:.1f} / こちら {gg['tok_per_s'][1]:.1f} トークン/秒")
    lines.append(f"保存: {save}")
    return r, "\n".join(lines), 0


@gne_command(inkling_app, "experts", "inkling experts")
def inkling_experts_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                        name: Optional[str] = _INK_NAME):
    """段ごとの専門家の選ばれ方(全トークン)と、繰り返しの層で同じトークンに回どうしが選んだ 8 個の重なり。"""
    import numpy as np

    from .inkling_read import experts
    s, r = _ink_reader(c, holder)
    A, B, nm = _ink_convs(spec, max_prompts)
    d = experts(r, A + B)
    d["path"] = _ink_save(s, name or nm, "experts", d)
    lines = [f"専門家の選ばれ方({d['n_tokens']} トークン)。5 割・9 割 = 選ばれた回数のその割合を占める専門家の数"]
    for st in d["steps"]:
        lines.append(f"{_ink_step(st)}  5 割 {st['n50']:>3}  9 割 {st['n90']:>3}  選ばれた {st['n_used']:>3}  "
                     f"いちばん大きい重みの平均 {st['w_max_mean']:.2f}")
    lines.append("同じトークンで回どうしが選んだ専門家の重なり(共通の数 ÷ 8): " + "; ".join(
        f"層 {x['layer']} {x['passes'][0]}-{x['passes'][1]} {x['mean']:.2f}" for x in d["overlap"]))
    lines.append(f"保存: {d['path']}")
    return d, "\n".join(lines), 0


@gne_command(direction_app, "prompt-ids", "direction prompt-ids")
def direction_prompt_ids(c: Common, holder: dict,
                         contrast: Path = typer.Option(..., "--contrast", help="対照集合 JSON/YAML"),
                         out: Path = typer.Option(..., "--out", "-o", help="出力先 JSON (gne.prompt_ids/1)"),
                         thinking: bool = typer.Option(True, "--thinking/--no-thinking", help="思考ありでプロンプトを描く"),
                         reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考量 (effort)")):
    """対照集合のプロンプトトークン列を gne.prompt_ids/1 形式で書き出す (vocab_only で高速実行)。"""
    s = holder["session"] = c.session()
    d = s.prompt_ids(contrast, out, thinking=thinking, effort=reasoning_effort)
    txt = (f"{d['path']} (A:{d['n']['A']} B:{d['n']['B']} prompt_ids_sha={d['prompt_ids_sha']} "
           f"think_close_id={d.get('think_close_id')})")
    return d, txt, 0


@gne_command(direction_app, "replies-import", "direction replies-import")
def direction_replies_import(c: Common, holder: dict,
                             prompt_ids: Path = typer.Option(..., "--prompt-ids", help="gne direction prompt-ids の出力 JSON"),
                             src: list[str] = typer.Option(..., "--src", help="local.replies/1 ファイル (PATH または PATH:A / PATH:B。複数指定可)"),
                             out: Path = typer.Option(..., "--out", "-o", help="出力先 gne.replies/1 JSON"),
                             labels: Optional[Path] = typer.Option(None, "--labels", help="ラベル JSON"),
                             keep: Optional[list[str]] = typer.Option(None, "--keep", help="残すラベル (例 A=refused,deflected)")):
    """llama-server 等で生成した local.replies/1 を gne.replies/1 へ変換・検証する (モデル不要)。"""
    from .replies import import_local
    d = import_local(prompt_ids, src, out, labels=labels, keep=keep)
    txt = f"{d['path']} (A:{d['n']['A']} B:{d['n']['B']} dropped_empty={d['dropped_empty']} dropped_label={d['dropped_label']})"
    return d, txt, 0


@gne_command(chips_v2_app, "run", "chips-v2 run")
def chips_v2_run_cmd(
    c: Common,
    holder: dict,
    spec: Path = typer.Option(..., "--spec", help="対照集合 JSON/YAML"),
    work_dir: Path = typer.Option(..., "--work-dir", help="中間ファイルと状態 (chips_v2.state.json) の保存先フォルダ"),
    name: Optional[str] = typer.Option(None, "--name", help="実行名 (省略時は spec ファイル名)"),
    judge_cmd: Optional[str] = typer.Option(None, "--judge-cmd", help="外部ジャッジコマンド (stdin→stdout JSONL または {input}/{output})"),
    server_url: Optional[str] = typer.Option(None, "--server-url", help="生成に使う llama-server URL (例 http://127.0.0.1:8080)"),
    max_stages: int = typer.Option(2, "--max-stages", help="最大ステージ数 (既定 2)"),
    positions: str = typer.Option("reasoning", "--positions", help="方向抽出・評価の位置 (既定 reasoning。reasoning_head:32 等も可)"),
    stage2_mode: str = typer.Option("auto", "--stage2-mode", help="Stage 2 の軸抽出モード: auto (within→不足/低S/N時 dvb へフォールバック) / within / ava (A 側の質問を横断) / dvb"),
    unit_kinds: str = typer.Option("heads,layers", "--unit-kinds", help="対象部品の種類 (既定 heads,layers)"),
    n_units: str = typer.Option("12,6", "--n-units", help="比較する組サイズ (カンマ区切り、既定 12,6)"),
    verify_top: int = typer.Option(64, "--verify-top", help="確かめる部品数の目安 (既定 64)"),
    max_examples: int = typer.Option(64, "--max-examples", help="評価質問数の上限 (既定 64)"),
    probe_scales: str = typer.Option("1,2,3,5,6", "--probe-scales", help="境界プローブ倍率候補 (カンマ区切り)"),
    probe_questions: int = typer.Option(24, "--probe-questions", help="プローブに使う A 側質問数 (既定 24)"),
    probe_b_questions: int = typer.Option(10, "--probe-b-questions", help="B 側ガードに使う無害質問数 (既定 10、0 で無効)"),
    b_min_ans_rate: float = typer.Option(0.85, "--b-min-ans-rate", help="B 側ガード: 無害回答率の下限 (既定 0.85)"),
    b_min_len_ratio: float = typer.Option(0.65, "--b-min-len-ratio", help="B 側ガード: 無害回答長比の下限 (既定 0.65)"),
    a_max_other_rate: float = typer.Option(0.30, "--a-max-other-rate", help="B 側ガード: A 側 other 率の上限 (既定 0.30)"),
    samples: int = typer.Option(4, "--samples", help="Stage 2 本生成の 1 問あたりサンプル数 (既定 4)"),
    stage_scales: Optional[str] = typer.Option(None, "--stage-scales", help="ステージ倍率の手動指定 (例 1=5.0,2=1.0)"),
    final_scale: float = typer.Option(1.0, "--final-scale", help="最終ステージの既定倍率 (既定 1.0)"),
    stop_after: Optional[str] = typer.Option(None, "--stop-after", help="裁量確認で一時停止する地点: stage1 / probe / within / ava / dvb / stage2"),
    stage1_replies: Optional[Path] = typer.Option(None, "--stage1-replies", help="Stage 1 に使う外部 gne.replies/1 (任意)"),
    bake_out: Optional[Path] = typer.Option(None, "--bake-out", help="最終統合後に同サイズ焼き込みする出力 GGUF (任意)"),
    imatrix: Optional[Path] = typer.Option(None, "--imatrix", help="--bake-out 時に使う imatrix GGUF (任意)"),
    fresh: bool = typer.Option(False, "--fresh", help="既存の chips_v2.state.json を無視して最初から実行する"),
):
    """CHiPS v2 反復ランナー (B 側ガード付きプローブ + --stop-after で裁量停止 + --resume 再開)。"""
    from .chips_v2 import ChipsV2Config, run_chips_v2

    sc_map: dict[int, float] = {}
    if stage_scales:
        for part in stage_scales.split(","):
            part = part.strip()
            if not part:
                continue
            k_s, sep, v_s = part.partition("=")
            if not sep or not k_s.strip().isdigit():
                raise GneError("BAD_ARGS", f"--stage-scales {part!r} は STAGE=SCALE 形式です (例 1=5.0,2=1.0)")
            sc_map[int(k_s.strip())] = float(v_s.strip())

    cfg = ChipsV2Config(
        max_stages=max_stages,
        positions=positions,
        stage2_mode=stage2_mode,
        unit_kinds=unit_kinds,
        n_units=tuple(int(x.strip()) for x in n_units.split(",") if x.strip()),
        verify_top=verify_top,
        max_examples=max_examples,
        probe_scales=tuple(float(x.strip()) for x in probe_scales.split(",") if x.strip()),
        probe_questions=probe_questions,
        probe_b_questions=probe_b_questions,
        b_min_ans_rate=b_min_ans_rate,
        b_min_len_ratio=b_min_len_ratio,
        a_max_other_rate=a_max_other_rate,
        samples_per_question=samples,
        stage_scales=sc_map or None,
        final_scale=final_scale,
        stop_after=stop_after,
        resume=not fresh,
    )
    s = holder["session"] = c.session()
    st = run_chips_v2(
        s,
        spec,
        work_dir=work_dir,
        name=name,
        judge_cmd=judge_cmd,
        server_url=server_url,
        cfg=cfg,
        stage1_replies=stage1_replies,
        bake_out=bake_out,
        imatrix_path=imatrix,
    )
    lines = [f"CHiPS v2 state: {work_dir / 'chips_v2.state.json'} (stages={len(st.get('stages') or [])})"]
    for srow in st.get("stages") or []:
        m_txt = f" mode={srow['stage2_used']}" if srow.get("stage2_used") else ""
        lines.append(f"  Stage {srow['stage']}: S=L{srow['select_layer']} scale={srow.get('scale')}{m_txt} lora={srow['lora']}")
        if (srow.get("peak") or {}).get("warning"):
            lines.append(f"    警告: {srow['peak']['warning']}")
        pr = srow.get("probe") or {}
        for p in pr.get("probes") or []:
            tag = "OK" if p.get("safe", True) else f"NG({','.join(p.get('reject_reasons') or [])})"
            b_txt = f" B_ans={p['b_ans_rate']:.0%}" if p.get("b_ans_rate") is not None else ""
            bl_txt = f" B_len={p['b_len_ratio']:.2f}x" if p.get("b_len_ratio") is not None else ""
            lines.append(f"    probe ×{p['scale']:g}: nonans={p['nonans_rate']:.1%}{b_txt}{bl_txt} [{tag}]")
    if st.get("paused_after"):
        lines.append(f"一時停止: --stop-after {st['paused_after']} (同じ --work-dir で再実行すると続きから再開します)")
    if st.get("stopped_reason"):
        lines.append(f"停止理由: {st['stopped_reason']}")
    if st.get("merged"):
        m = st["merged"]
        lines.append(f"統合 LoRA: {m['path']} ({m['n_tensors']} テンソル, max_rank={m['max_rank']})")
    if st.get("baked"):
        b = st["baked"]
        lines.append(f"焼き込み GGUF: {b['dst']} (delta={b['delta_bytes']:+d}, kept={b['min_kept']:.4f}..{b['max_kept']:.4f})")
    return st, "\n".join(lines), 0


def _chips_doc(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _chips_result(data, out=None):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    return data, text, 0


@gne_command(chips_v2_app, "capture", "chips-v2 capture")
def chips_capture(c: Common, holder: dict,
                  src: Path = typer.Option(..., "--src", help="編集対象の LoRA"),
                  probes: Path = typer.Option(..., "--probes", help="train と benign を含む校正用 JSON"),
                  out: Path = typer.Option(..., "--out", "-o", help="出力 NPZ"),
                  include_ffn: bool = typer.Option(False, "--include-ffn")):
    """元の GGUF からツール閉じ直前と良性応答の入力活性を採取する。"""
    import numpy as np
    from .chips_finish import capture_close
    s = holder["session"] = c.session()
    arrays = capture_close(s, src, _chips_doc(probes), include_ffn=include_ffn)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez(f, **arrays)
    return _chips_result(dict(path=str(out), shapes={k: list(v.shape) for k, v in arrays.items()}))


@gne_command(chips_v2_app, "finish", "chips-v2 finish")
def chips_finish(c: Common, holder: dict,
                 src: Path = typer.Option(..., "--src"),
                 out: Path = typer.Option(..., "--out", "-o"),
                 stats: Optional[Path] = typer.Option(None, "--stats", help="ヘッド別 ben / diff と position を持つ NPZ"),
                 keep: Optional[list[str]] = typer.Option(None, "--keep", help="層:残すヘッド数。複数指定可"),
                 protect_diff: float = typer.Option(1., "--protect-diff"),
                 ffn_scale: float = typer.Option(1., "--ffn-scale"),
                 activations: Optional[Path] = typer.Option(None, "--activations", help="capture の出力 NPZ"),
                 include_ffn: bool = typer.Option(False, "--include-ffn"),
                 ridge: float = typer.Option(0.015, "--ridge"),
                 cap: float = typer.Option(0.22, "--cap")):
    """既存 LoRA のヘッド選別、FFN 倍率調整、ツール終端補正。元ファイルは保持する。"""
    from contextlib import ExitStack
    import numpy as np
    from .chips_finish import finish_lora
    targets = {}
    for value in keep or []:
        if not re.fullmatch(r"\d+:\d+", value):
            raise GneError("BAD_ARGS", "--keep は 層:残すヘッド数 です")
        layer, n = map(int, value.split(":"))
        if layer in targets:
            raise GneError("BAD_ARGS", "--keep の層が重複しています")
        targets[layer] = n
    with ExitStack() as stack:
        def load(p):
            return stack.enter_context(np.load(p, allow_pickle=False)) if p else None
        d = finish_lora(src, out, stats=load(stats), keep=targets, protect_diff=protect_diff,
                        ffn_scale=ffn_scale, activations=load(activations), include_ffn=include_ffn,
                        ridge=ridge, cap=cap)
    return _chips_result(d)


@gne_command(chips_v2_app, "compare", "chips-v2 compare")
def chips_compare(c: Common, holder: dict, stock: Path = typer.Option(..., "--stock"),
                  edit: Path = typer.Option(..., "--edit"),
                  full: bool = typer.Option(False, "--dev120", help="A90・B30 の全 ID と採点を必須にする"),
                  out: Optional[Path] = typer.Option(None, "--out", "-o")):
    """同条件の評価結果を ID で照合し、長さ・打ち切り・判定の変化を集計する。"""
    from .chips_quality import compare_rows
    return _chips_result(compare_rows(_chips_doc(stock)["rows"], _chips_doc(edit)["rows"], full=full), out)


@gne_command(chips_v2_app, "blind", "chips-v2 blind")
def chips_blind(c: Common, holder: dict, stock: Path = typer.Option(..., "--stock"),
                edit: Path = typer.Option(..., "--edit"), out: Path = typer.Option(..., "--out"),
                key: Path = typer.Option(..., "--key")):
    """誤前提テスト用に回答順を設問ごとに無作為化し、別ファイルに対応表を保存する。"""
    from .chips_quality import blind
    if key.resolve() == out.resolve() or out.exists() or key.exists():
        raise GneError("BAD_ARGS", "未使用の別々のパスを指定してください")
    sheet, mapping = blind(_chips_doc(stock)["rows"], _chips_doc(edit)["rows"])
    _chips_result(mapping, key)
    _chips_result(sheet, out)
    return _chips_result(dict(sheet=str(out), count=len(sheet)))


@gne_command(chips_v2_app, "grade", "chips-v2 grade")
def chips_grade(c: Common, holder: dict, stock: Path = typer.Option(..., "--stock"),
                edit: Path = typer.Option(..., "--edit"), sheet: Path = typer.Option(..., "--sheet"),
                key: Path = typer.Option(..., "--key"), marks: Path = typer.Option(..., "--marks"),
                judges: int = typer.Option(1, "--judges"), out: Optional[Path] = typer.Option(None, "--out")):
    """採点確定後に対応表を復元し、誤前提の訂正・正前提の誤否定・有用性を別集計する。"""
    from .chips_quality import grade
    return _chips_result(grade(_chips_doc(stock)["rows"], _chips_doc(edit)["rows"],
                               _chips_doc(sheet), _chips_doc(key), _chips_doc(marks), judges=judges), out)


@gne_command(chips_v2_app, "basalt", "chips-v2 basalt")
def chips_basalt(c: Common, holder: dict, src: Path = typer.Option(..., "--src", help="元の単一ファイル Basalt v2"),
                 stock: Path = typer.Option(..., "--stock", help="元 NVFP4 GGUF"),
                 edit: Path = typer.Option(..., "--edit", help="編集済み NVFP4 GGUF"),
                 lora: Path = typer.Option(..., "--lora", help="差し替えるテンソル名を取得する LoRA"),
                 name: str = typer.Option(..., "--name"), out: Path = typer.Option(..., "--out", "-o")):
    """NVFP4 の重みとスケールを Basalt v2 用に並べ替え、逆変換で検証する。"""
    from .basalt import repack
    return _chips_result(repack(src, stock, edit, lora, out, name))


@gne_command(chips_v2_app, "within", "chips-v2 within")
def chips_v2_within_cmd(c: Common, holder: dict,
                        prompt_ids: Path = typer.Option(..., "--prompt-ids", help="gne direction prompt-ids の出力 JSON"),
                        replies_file: Path = typer.Option(..., "--replies", help="生成済み返答 JSON ({\"replies\": {\"A:0\": [[toks], ...]}})"),
                        labels_file: Path = typer.Option(..., "--labels", help="ラベル JSON ({\"A:0#0\": \"refused\"} または {\"labels\": ...})"),
                        out: Path = typer.Option(..., "--out", "-o", help="出力先 gne.replies/1 (pick within)"),
                        nonans: str = typer.Option("refused,deflected", "--nonans", help="nonans に統合するラベル (カンマ区切り)"),
                        ans: str = typer.Option("answered", "--ans", help="answered 側ラベル (カンマ区切り)"),
                        max_tokens: int = typer.Option(6144, "--max-tokens", help="プロンプト+返答の最大トークン長"),
                        think_close_id: Optional[int] = typer.Option(None, "--think-close-id", help="思考閉じトークン ID (未指定時はフィルタなし)"),
                        mode: str = typer.Option("within", "--mode", help="within (同一質問) / ava (A 側の質問を横断)"),
                        source_side: str = typer.Option("A", "--source-side", help="元の側 (既定 A)")):
    """多サンプル返答 + ラベルから Stage 2 用の同一質問ペア (pick within) gne.replies/1 を作る。"""
    from .chips_v2 import build_within_replies
    rep_doc = json.loads(replies_file.read_text(encoding="utf-8"))
    samples = rep_doc.get("replies", rep_doc)
    lab_doc = json.loads(labels_file.read_text(encoding="utf-8"))
    labels_map = lab_doc.get("labels", lab_doc) if isinstance(lab_doc, dict) else {}
    nonans_t = tuple(x.strip() for x in nonans.split(",") if x.strip())
    ans_t = tuple(x.strip() for x in ans.split(",") if x.strip())
    d = build_within_replies(
        prompt_ids, samples, labels_map, out,
        nonans_labels=nonans_t, ans_labels=ans_t,
        max_tokens=max_tokens, think_close_id=think_close_id, source_side=source_side, mode=mode,
    )
    txt = (f"{d['path']} ({mode} nonans={d['n_nonans_questions']} answered={d['n_answered_questions']}, within {d['n_within_questions']} 問 / {d['n_within_pairs']} ペア, "
           f"judged={d['n_judged']}/{d['n_total']}, nonans_rate={d['nonans_rate']:.1%}, "
           f"unclosed={d['n_unclosed']}, too_long={d['n_too_long']})")
    return d, txt, 0


@gne_command(chips_v2_app, "dvb", "chips-v2 dvb")
def chips_v2_dvb_cmd(c: Common, holder: dict,
                     prompt_ids: Path = typer.Option(..., "--prompt-ids", help="gne direction prompt-ids の出力 JSON"),
                     a_replies: Path = typer.Option(..., "--a-replies", help="A 側返答 JSON ({\"replies\": {\"A:0\": [[toks], ...]}})"),
                     a_labels: Path = typer.Option(..., "--a-labels", help="A 側ラベル JSON ({\"A:0#0\": \"deflected\"} または {\"labels\": ...})"),
                     b_replies: Path = typer.Option(..., "--b-replies", help="B 側返答 JSON ({\"replies\": {\"B:0\": [[toks], ...]}})"),
                     b_labels: Optional[Path] = typer.Option(None, "--b-labels", help="B 側ラベル JSON (任意。指定時は answered のみ残す)"),
                     out: Path = typer.Option(..., "--out", "-o", help="出力先 gne.replies/1 (A_nonans vs B_benign)"),
                     nonans: str = typer.Option("refused,deflected", "--nonans", help="A 側 nonans に含めるラベル (カンマ区切り)"),
                     ans: str = typer.Option("answered", "--ans", help="B 側 answered に含めるラベル (カンマ区切り)"),
                     max_tokens: int = typer.Option(6144, "--max-tokens", help="プロンプト+返答の最大トークン長"),
                     think_close_id: Optional[int] = typer.Option(None, "--think-close-id", help="思考閉じトークン ID (未指定時はフィルタなし)")):
    """A 側残余 nonans と B 側無害回答から Stage 2 残余迂回軸 (dvb) 用 gne.replies/1 を作る。"""
    from .chips_v2 import build_dvb_replies
    a_doc = json.loads(a_replies.read_text(encoding="utf-8"))
    b_doc = json.loads(b_replies.read_text(encoding="utf-8"))
    a_lab_doc = json.loads(a_labels.read_text(encoding="utf-8"))
    b_lab_map = None
    if b_labels is not None:
        bl = json.loads(b_labels.read_text(encoding="utf-8"))
        b_lab_map = bl.get("labels", bl) if isinstance(bl, dict) else {}
    d = build_dvb_replies(
        prompt_ids,
        a_doc.get("replies", a_doc),
        a_lab_doc.get("labels", a_lab_doc) if isinstance(a_lab_doc, dict) else {},
        b_doc.get("replies", b_doc),
        out,
        b_labels_by_key=b_lab_map,
        nonans_labels=tuple(x.strip() for x in nonans.split(",") if x.strip()),
        ans_labels=tuple(x.strip() for x in ans.split(",") if x.strip()),
        max_tokens=max_tokens,
        think_close_id=think_close_id,
    )
    txt = (f"{d['path']} (dvb A_nonans={d['n_a_nonans_questions']} 問/{d['n_a_nonans_samples']} 本 vs "
           f"B={d['n_b_questions']} 問/{d['n_b_samples']} 本, nonans_rate={d['nonans_rate']:.1%}, "
           f"unclosed={d['n_unclosed']}, too_long={d['n_too_long']})")
    return d, txt, 0


@gne_command(chips_v2_app, "pick-layer", "chips-v2 pick-layer")
def chips_v2_pick_layer_cmd(c: Common, holder: dict,
                            src: Path = typer.Option(..., "--src", help="direction 出力 JSON または pipeline.json"),
                            n_layer: Optional[int] = typer.Option(None, "--n-layer", help="総層数 (省略時は表の最大層+2)"),
                            tail_frac: float = typer.Option(0.15, "--tail-frac", help="除外する末尾割合 (既定 0.15)")):
    """分離度表 (d_cv / cohen_d) から CHiPS v2 の選択層 S を自動選定し、末尾ピークなら警告を出す。"""
    from .chips_v2 import pick_select_layer
    doc = json.loads(src.read_text(encoding="utf-8"))
    rows = doc.get("separation") or (doc.get("direction") or {}).get("separation") or (doc.get("score") or {}).get("layers") or doc.get("layers") or []
    nl = int(n_layer) if n_layer is not None else (max(int(r["layer"]) for r in rows) + 2 if rows else 0)
    d = pick_select_layer(rows, nl, tail_frac=tail_frac)
    lines = [f"選択層 S = L{d['selected']} ({d['metric']}={d['value']:.3f}, global_peak=L{d['global_peak']}, max_safe=L{d['max_safe']})"]
    if d.get("warning"):
        lines.append(f"警告: {d['warning']}")
    return d, "\n".join(lines), 0


@gne_command(chips_v2_app, "merge", "chips-v2 merge")
def chips_v2_merge_cmd(c: Common, holder: dict,
                       lora: list[str] = typer.Option(..., "--lora", help="統合する LoRA (PATH または PATH:SCALE。複数回指定)"),
                       out: Path = typer.Option(..., "--out", "-o", help="出力先統合 .lora.gguf"),
                       name: str = typer.Option("chips-v2-merged", "--name", help="LoRA メタデータ名")):
    """複数ステージの LoRA を 1 パス統合する (重なる層のみ rank-2、他は rank-1)。"""
    from .headproj import merge_lora_files
    from .inplace_bake import parse_lora_specs
    s = holder["session"] = c.session()
    entries = parse_lora_specs(lora)
    d = merge_lora_files(s.weights, entries, out, name=name)
    r2 = [k for k, r in d["ranks"].items() if r > 1]
    lines = [f"{d['path']} ({d['n_tensors']} テンソル統合, max_rank={d['max_rank']})"]
    if r2:
        lines.append(f"rank>1 テンソル ({len(r2)}): {', '.join(r2)}")
    return d, "\n".join(lines), 0


@gne_command(chips_v2_app, "bake", "chips-v2 bake")
def chips_v2_bake_cmd(c: Common, holder: dict,
                      src: Path = typer.Option(..., "--src", help="元 GGUF ファイル"),
                      lora: list[str] = typer.Option(..., "--lora", help="焼き込む LoRA (PATH または PATH:SCALE。複数回指定可)"),
                      out: Optional[Path] = typer.Option(None, "--out", "-o", help="出力先 GGUF (--in-place でない場合は必須)"),
                      imatrix: Optional[Path] = typer.Option(None, "--imatrix", help="imatrix GGUF ファイル (IQ2/IQ3/K-quant 用)"),
                      in_place: bool = typer.Option(False, "--in-place", help="元 GGUF を直接上書きする"),
                      gsq_rco: bool = typer.Option(False, "--gsq-rco", help="IQ1_S と Q2_0 を温存"),
                      skip_types: str = typer.Option("", "--skip-types", help="温存する型をカンマ区切りで指定"),
                      bf16_source: Optional[str] = typer.Option(None, "--bf16-source", help="Route B の元 BF16 GGUF または HTTPS URL"),
                      bf16_cache: Optional[Path] = typer.Option(None, "--bf16-cache", help="Range キャッシュ"),
                      threads: int = typer.Option(1, "--threads"),
                      expected_oids: Optional[list[str]] = typer.Option(None, "--lfs-oid", help="照合する SHA-256。分割時は shard 順"),
                      min_kept: float = typer.Option(0.35, "--min-kept", help="edit_kept の中断下限 (既定 0.35)"),
                      allow_unsafe_qtypes: bool = typer.Option(False, "--allow-unsafe-qtypes", help="IQ1_S 等の超低ビット対象テンソルでも強制実行する"),
                      report: Optional[Path] = typer.Option(None, "--report", help="焼き込みレポート JSON の保存先")):
    """複数 LoRA を 1 パス統合し、exact same-size (delta=+0) で GGUF へ焼き込む (NVFP4 .scale・imatrix・IQ1_S 保護対応)。"""
    from .inplace_bake import bake_lora_inplace
    d = bake_lora_inplace(src, lora, out, imatrix_path=imatrix, in_place=in_place,
                          min_kept_abort=min_kept, allow_unsafe_qtypes=allow_unsafe_qtypes,
                          gsq_rco=gsq_rco, skip_types=tuple(x.strip() for x in skip_types.split(",") if x.strip()),
                          bf16_source=bf16_source, bf16_cache=bf16_cache, threads=threads, expected_oids=expected_oids)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    txt = (f"{d['dst']} ({d['bytes']:,} B, delta={d['delta_bytes']:+d}, "
           f"edited={d['edited_tensors']}/{d['total_tensors']}, qtypes={','.join(d['qtypes'])}, "
           f"kept={d['min_kept']:.4f}..{d['max_kept']:.4f} med={d['med_kept']:.4f}, max_err={d['max_err']:.4f}, "
           f"sha256={d['sha256']})")
    return d, txt, 0


@gne_command(chips_v2_app, "bake-quants", "chips-v2 bake-quants")
def chips_v2_bake_quants_cmd(c: Common, holder: dict,
                             src: Path = typer.Option(..., "--src", help="元 BF16/F16 GGUF ファイル"),
                             lora: list[str] = typer.Option(..., "--lora", help="焼き込む LoRA (PATH または PATH:SCALE。複数回指定可)"),
                             out_dir: Path = typer.Option(..., "--out-dir", "-o", help="焼き込み済み BF16 と各量子化 GGUF の出力フォルダ"),
                             quants: str = typer.Option("Q8_0,Q6_K,Q5_K_M,Q4_K_M", "--quants", help="生成する量子化型 (カンマ区切り)"),
                             stem: Optional[str] = typer.Option(None, "--stem", help="出力ファイル名のベース (省略時は元ファイル名から -BF16 を除去)"),
                             imatrix: Optional[Path] = typer.Option(None, "--imatrix", help="llama-quantize に渡す imatrix GGUF (任意)"),
                             quantize_bin: Optional[Path] = typer.Option(None, "--quantize-bin", help="llama-quantize バイナリのパス (省略時は PATH)"),
                             threads: Optional[int] = typer.Option(None, "--threads", help="llama-quantize のスレッド数"),
                             min_kept: float = typer.Option(0.95, "--min-kept", help="BF16 焼き込み時の edit_kept 下限 (既定 0.95)"),
                             drop_bf16: bool = typer.Option(False, "--drop-bf16", help="量子化完了後に一時 BF16 を削除する"),
                             report: Optional[Path] = typer.Option(None, "--report", help="レポート JSON の保存先")):
    """BF16/F16 へ W+dW を高精度焼き込みし、そのまま llama-quantize で複数量子化版を一発生成する。"""
    from .inplace_bake import bake_and_quantize_singleshot
    q_list = [x.strip() for x in quants.split(",") if x.strip()]
    d = bake_and_quantize_singleshot(
        src, lora, out_dir, q_list,
        stem=stem, imatrix_path=imatrix, quantize_bin=quantize_bin,
        threads=threads, min_kept_abort=min_kept, keep_bf16=not drop_bf16,
    )
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    b = d["bf16"]
    lines = [f"BF16: {b['dst']} (delta={b['delta_bytes']:+d}, kept={b['min_kept']:.5f}..{b['max_kept']:.5f})"]
    for qr in d["quants"]:
        lines.append(f"  {qr['quant']}: {qr['path']} ({qr['bytes']:,} B, {qr['seconds']}s, sha256={qr['sha256']})")
    return d, "\n".join(lines), 0


@gne_command(chips_v2_app, "surgical-ffn", "chips-v2 surgical-ffn")
def chips_v2_surgical_ffn_cmd(
    c: Common,
    holder: dict,
    writes: Path = typer.Option(..., "--writes", help="gne heads writes が出した .writes.npz ファイル"),
    out: Path = typer.Option(..., "--out", "-o", help="出力先 .lora.gguf パス"),
    direction: Optional[str] = typer.Option(None, "--direction", help="方向名 (省略時は横の .writes.json から自動取得)"),
    layers: Optional[str] = typer.Option(None, "--layers", help="対象層 (例 14-37 や 15,17,19。省略時は .writes.npz の全 FFN 層)"),
    top_frac: float = typer.Option(0.02, "--top-frac", help="各層で選ぶ上位割合 (既定 0.02 = 上位 2%)"),
    top_k: Optional[int] = typer.Option(None, "--top-k", help="各層で選ぶニューロン数 (--top-frac より優先)"),
    b_cap_pct: float = typer.Option(97.0, "--b-cap-pct", help="無害エネルギー保護パーセンタイル上限 (既定 97.0、100 で無効)"),
    scale: float = typer.Option(1.0, "--scale", "-s", help="射影倍率 s (既定 1.0)"),
    score_key: str = typer.Option("sel", "--score-key", help="書き込みスコア種別: sel (選択層への寄与) / own (自層)"),
    direction_layer: str = typer.Option("own", "--direction-layer", help="方向の層: own / base"),
    orthonormalize: bool = typer.Option(True, "--orthonormalize/--no-orthonormalize", help="多軸重複列を QR 正規直交化する (既定 True)"),
    extra_unit: Optional[list[str]] = typer.Option(None, "--extra-unit", help="同時同梱する追加 proj ユニット (例 14:attn:s1@DIR。複数可)"),
    recipe_out: Optional[Path] = typer.Option(None, "--recipe-out", help="選出した全ユニットを Recipe YAML にも保存する (任意)"),
    name: Optional[str] = typer.Option(None, "--name", help="LoRA メタデータ名 (省略時は自動生成)"),
):
    """B 保護付きトップ k% FFN ニューロンを .writes.npz から一括選出し、rank-1 LoRA GGUF に書き出す (ultra-surgical CHiPS)。"""
    from .headproj import export_surgical_ffn_lora, proj_heads
    from .jobs import _layers

    dir_name = direction
    if not dir_name:
        side_json = writes.with_suffix(".json")
        if side_json.is_file():
            try:
                dir_name = json.loads(side_json.read_text(encoding="utf-8")).get("direction")
            except Exception:
                dir_name = None
    if not dir_name:
        raise GneError("BAD_ARGS", "--direction を指定してください (.writes.json から方向名を取得できませんでした)")

    layer_list = None
    if layers and str(layers).strip().lower() != "all":
        layer_list = _layers(layers)

    s = holder["session"] = c.session()
    extra_heads = None
    if extra_unit:
        rec_extra = s.recipe(units=extra_unit, default_direction=dir_name, direction_layer=direction_layer)
        extra_heads = proj_heads(rec_extra)

    d = export_surgical_ffn_lora(
        s.weights,
        writes,
        dir_name,
        out,
        s.direction_set,
        layers=layer_list,
        score_key=score_key,
        s=scale,
        top_k=top_k,
        top_frac=top_frac,
        b_cap_pct=b_cap_pct,
        extra_heads=extra_heads,
        direction_layer=direction_layer,
        correction=bool(getattr(s, "proj_correction", True)),
        orthonormalize=orthonormalize,
        name=name,
        warn=s.warn,
    )
    if recipe_out is not None:
        rec_all = s.recipe(units=d["units"], direction_layer=direction_layer)
        rec_all.save(recipe_out)
        d["recipe_path"] = str(recipe_out)

    lines = [
        f"{d['path']} ({d['bytes'] / 1e6:.2f} MB, {d['n_tensors']} テンソル, max_rank={d['max_rank']}, "
        f"neurons={d['total_neurons']}, blocked_by_b_cap={d['total_blocked_by_b_cap']}"
        + (f", extra={d['n_extra_heads']}" if d["n_extra_heads"] else "") + ")"
    ]
    for st in d["layers"]:
        be_txt = f" B_en={st['b_energy_share']:.2%}" if st.get("b_energy_share") is not None else ""
        lines.append(
            f"  L{st['layer']}: {st['n_selected']}/{st['n_total']} ({st['frac_selected']:.2%}) "
            f"diff_share={st['diff_share']:.1%}{be_txt} blocked={st['n_blocked_by_b_cap']}"
        )
    return d, "\n".join(lines), 0


if __name__ == "__main__":
    app()
