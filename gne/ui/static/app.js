// gne explorer: 画面全体の配線(別冊 §2)。
// U0: 構造の描画、層の選択、ジャンプ、hover の L N。
// U1: 色の重ね合わせ(overlay)、LIST の rank、NEURON(Examples / Details)、hover の語、検索、layers ビュー。
// U2: NEURON の Chat(3 列・reads you)、LIST の fires と recipe、地図のレシピの印、ジョブのバーと計算メニュー。
// CHANGE-04 G: 板の上辺の刻み = ヘッド(hover・クリックで HEAD パネル)、overlay heads:<name> と fires のヘッドの注目、レシピのヘッド。
// CHANGE-05 G: MoE の専門家(EXPERT パネル、jump の L12 E37)、overlay expert_usage・experts:<name>、fires で選ばれた専門家のタイルの枠、
// MoE のニューロン(通し番号 = 専門家 × 幅 + n)を NEURON パネルで開き、レシピに L:Ee:Nn で足す。
// CHANGE-06 G: overlay causal:<name>・eta:<name>(因果スクリーニング)、HEAD パネルの Causal、レシピのヘッドの射影(L:Hh:sS@NAME)、
// direction ビュー(方向の速い指標: 層ごとの cohen_d・基準層・A/B の射影の値の分布)。
import { LayerCache, getBin, getJSON, loadVocab } from "./api.js";
import { AgentLink } from "./agent.js";
import { LANG, setLang, t, translateDOM } from "./i18n.js";
import { ChatPanel } from "./chat.js";
import { EmbedView } from "./embed.js";
import { DirectionView } from "./direction.js";
import { EvalView } from "./eval.js";
import { WritersView } from "./writers.js";
import { GeometryView } from "./geometry.js";
import { FiresPanel } from "./fires.js";
import { JobsBar, KIND, computeMenu } from "./jobs.js";
import { LayersView } from "./layers.js";
import { syntheticArch } from "./layout.js";
import { LayerMap } from "./map.js";
import { FIELDS, colorize, colorizeHeads, colorizeHits, emphasisFactor, emphasize, fieldLabel, globalScale, headField, layersWith, legendHTML } from "./overlay.js";
import { HeadPanel } from "./heads.js";
import { ExpertPanel } from "./experts.js";
import { NeuronPanel, RankList, SearchList, esc, toksHTML } from "./panels.js";
import { plainEnter, plainEscape } from "./ui.js";
import { Recipe, RecipePanel, askReplace, parseProj } from "./recipe.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const params = new URLSearchParams(location.search);

const state = {
  model: null, arch: null, vocab: null, map: null, view: "map", layer: 0, focus: null, note: "",
  layout: "index", web: false, webHops: 2, links: null, linkMode: "direct",
  overlay: { field: "none", threshold: null, scale: null, values: new Map(), metas: new Map(), hits: null, prev: "none" },
  headFocus: null,                        // HEAD パネルで開いているヘッド { layer, head }
  expertFocus: null,                      // EXPERT パネルで開いている専門家 { layer, expert }
  firesRouted: null,                      // fires で選んだトークンで選ばれた専門家 Map(層 → [専門家])
  heads: null,                            // ヘッドの色 { field: "heads:<name>" | "fires_heads", values: Map(層 → Float32Array(n_head)), … }
};
window.gne = state;                       // 自動テスト(playwright)と開発用

const MIXER = { attention: "attention", linear_attention: t("線形注意"), recurrent: t("回帰"), conv: t("畳み込み"), none: t("mixer なし") };
const mixerLabel = (li) => MIXER[li.mixer];
// このモデルで書き込みの量での順位づけ(rank writes)を実行しない理由(実行できれば null)。サーバーの既定の切り替え(_rank_fallback)と同じ条件
function writesBlocked(arch) {
  if (!arch) return null;
  const pn = (arch.layers || []).filter((li) => li.mixer === "attention" && li.post_norm_mixer && li.post_norm_mixer !== "?").length;
  if (pn) return t("このモデルでは注意の層 {n} 個で出力のあとに正規化があるので、書き込みの量での順位づけは実行しません(点数が残差での寄与を表さないため)。止めて選ぶ流れで実行し、切り替えたことを結果に出します。正規化を補正した点数が次の版で入るまでの扱いです。", { n: pn });
  return null;
}
const isMoE = () => state.arch.layers.some((li) => li.ffn.startsWith("moe"));
const moeLayer = (L) => { const li = state.arch.layers[L]; return li && li.ffn.startsWith("moe") ? li : null; };
// MoE の層の通し番号 → { expert, neuron }(MoE でなければ null)
const moeAddr = (L, n) => { const li = moeLayer(L); return li ? { expert: Math.floor(n / li.n_ff), neuron: n % li.n_ff } : null; };
const pct = (x) => (Number.isFinite(+x) ? `${(x * 100).toFixed(1)}%` : "—");
const fmt = (x, d = 2) => (x === null || x === undefined || !Number.isFinite(+x) ? "—" : (+x).toFixed(d));

// --- 層ごとのデータ(層単位で一括ロードし、hover のたびには通信しない、§4.6) ----------------------------------
const fieldCache = new LayerCache(async (key) => {
  const [L, name] = key.split("|");
  const r = await getBin(`/api/layer/${L}/field`, { name });
  return { L: +L, v: new Float32Array(r.buf), meta: r.meta };
});
const hoverCache = new LayerCache(async (L) => {
  const r = await getBin(`/api/layer/${L}/hover`);
  const n = state.arch.layers[L].n_ff;
  return { ids: new Int32Array(r.buf, 0, n * 24), kl: new Float32Array(r.buf, n * 24 * 4, n * 2), meta: r.meta };
});
const unitsCache = new LayerCache(async (L) => {
  const d = await getJSON(`/api/layer/${L}/units`);
  const byN = new Map();
  const main = d.runs[0];
  if (main) for (const u of main.units) if (u.kind === "neuron") byN.set(u.neuron, { ...u, n_ranked: main.n_neurons });
  return { d, byN };
});
const cov = (L) => (state.model ? state.model.coverage[L] : null);

function describeLayer(L) {
  const li = state.arch.layers[L];
  const ffn = li.ffn === "dense" ? `MLP ${li.n_ff}` : li.ffn.startsWith("moe")
    ? `MoE ${li.n_expert}×${li.n_ff} (${t("使用 {n}", { n: li.n_expert_used })})${li.n_ff_shexp ? ` + shared ${li.n_ff_shexp}` : ""}` : t("FFN なし");
  const heads = li.n_head ? ` ${li.n_head}h${li.n_head_kv && li.n_head_kv !== li.n_head ? `/${li.n_head_kv}kv` : ""}` : "";
  const extra = (li.sparse_top_k ? ` · ${t("疎 top {k}", { k: li.sparse_top_k })}` : "") + (li.has_ple ? ` · ${t("n-gram 埋め込み")}` : "")
    + (li.visit ? ` · ${t("層 {s} の {v} 回目", { s: li.stored, v: li.visit })}` : "")      // 同じ層を 2 回実行するモデル
    + inklingLayer(L);                                                                       // Inkling 2
  return `L${L} ${mixerLabel(li)}${heads}${extra} · ${ffn}`;
}

// Inkling 2(docs/inkling2.md): 窓つきか全体を見る attention か、繰り返しの層なら何回・どの段で実行するか
function inklingLayer(L) {
  const ink = state.arch && state.arch.inkling;
  if (!ink) return "";
  const att = ink.swa[L] ? t("窓つき {w}", { w: ink.window }) : t("全体を見る attention");
  const steps = ink.steps.filter((s) => s.layer === L).map((s) => s.step);
  const loop = steps.length > 1 ? ` · ${t("{n} 回実行(段 {s})", { n: steps.length, s: steps.join("・") })}` : ` · ${t("段 {s}", { s: steps.join("・") })}`;
  return ` · ${att}${loop}`;
}

// --- hover の吹き出し(§4.6): L N、名前、sweep の上位語、steer ±、logit ±、今の overlay の値 ---------------------
// ヘッド(CHANGE-04 G): L H、種類、名前、今のヘッドの色の値(対照分析の z と順位、または fires の注目)、レシピの倍率
function headTooltipHTML(h) {
  const L = h.layer, li = state.arch.layers[L], lines = [];
  const name = state.model ? (state.model.names || {})[`${L}:H${h.head}`] : null;
  const kv = li.mixer === "attention" && li.n_head_kv && li.n_head_kv !== li.n_head ? ` · kv ${Math.floor(h.head / (li.n_head / li.n_head_kv))}` : "";
  lines.push(`<span class="t-id">L${L} H${h.head}</span><span class="t-v">${h.kind === "attn" ? "attention" : t("線形注意")}${kv}</span>${name ? `<span class="t-name">${esc(name)}</span>` : ""}`);
  const ho = state.heads, v = ho && ho.values.get(L);
  if (ho && ho.field.startsWith("heads:")) {
    const r = ho.info.get(`${L}:${h.head}`);
    if (r) lines.push(`<span class="t-k">color</span><span class="t-v t-c">z ${fmt(r.z, 2)} · #${r.rank}/${ho.n} · null ${fmt(r.null_pct, 2)}${
      r.trigger_mass !== null && r.trigger_mass !== undefined ? ` · trigger ${fmt(r.trigger_mass, 3)}` : ""}${r.dir_cos !== null && r.dir_cos !== undefined ? ` · dir_cos ${fmt(r.dir_cos, 3)}` : ""}</span>`);
  } else if (ho && (ho.field.startsWith("causal:") || ho.field.startsWith("eta:"))) {               // 因果スクリーニング(CHANGE-06 G)
    const r = ho.info.get(`${L}:${h.head}`), P = ho.scale.primary;
    if (r && ho.field.startsWith("causal:")) {
      lines.push(`<span class="t-k">color</span><span class="t-v t-c">causal_max ${fmt(r.causal_max, 2)} · #${r.rank}/${ho.n} · L${P} ${fmt(r.causal, 2)} · contrib ${fmt(r.contrib, 2)} · ratio ${fmt(r.ratio, 2)}${
        r.b_side_delta !== null && r.b_side_delta !== undefined ? ` · B ${fmt(r.b_side_delta, 2)}` : ""}</span>`);
    } else if (r) {
      lines.push(`<span class="t-k">color</span><span class="t-v t-c">η ${fmt(r.eta, 3)} · #${r.rank}/${ho.n}${r.in_base ? ` · ${t("いまの組")}` : ""}${
        r.excluded ? ` · ${t("除外")}` : ""}${r.b_side_delta !== null && r.b_side_delta !== undefined ? ` · B ${fmt(r.b_side_delta, 2)}` : ""}</span>`);
    }
  } else if (ho && v && Number.isFinite(v[h.head])) {
    lines.push(`<span class="t-k">color</span><span class="t-v t-c">${t("注目 {v}({tok} へ)", { v: fmt(v[h.head], 3), tok: esc(ho.label || "") })}</span>`);
  }
  const r = state.recipe && state.recipe.hasHead(L, h.head);
  if (r) lines.push(`<span class="t-k">recipe</span><span class="t-v t-c">×${fmt(r.k, 2)}</span>`);
  for (const u of state.recipe ? state.recipe.projHeads().filter((x) => x.layer === L && x.head === h.head) : []) {
    lines.push(`<span class="t-k">recipe</span><span class="t-v t-c">s${fmt(u.s, 2)} @${esc(u.direction || "")}</span>`);
  }
  if (state.model) lines.push(`<span class="t-wait">${t("クリックでくわしく見る")}</span>`);
  return lines.join("<br>");
}

// MoE の専門家のニューロン(CHANGE-05 G): L E N、名前、今の overlay の値(選択率・専門家の z・ほかは値)、fires で選ばれたか、レシピ
function expertTooltipHTML(h) {
  const L = h.layer, li = state.arch.layers[L], flat = h.expert * li.n_ff + h.neuron, lines = [];
  if (h.coarse) {                                    // 点は専門家。ニューロンは EXPERT パネルで見る
    lines.push(`<span class="t-id">L${L} E${h.expert}</span><span class="t-name">${t("{n} ニューロン。クリックでくわしく見る", { n: li.n_ff })}</span>`);
    return lines.join("<br>");
  }
  const name = state.model ? (state.model.names || {})[`${L}:${flat}`] : null;
  lines.push(`<span class="t-id">L${L} E${h.expert} N${h.neuron}</span>${name ? `<span class="t-name">${esc(name)}</span>` : ""}`);
  if (!state.model) return lines.join("<br>");
  const f = state.overlay.field, v = state.overlay.values.get(L), meta = state.overlay.metas.get(L);
  const kv = (k, x) => lines.push(`<span class="t-k">${k}</span><span class="t-v t-c">${x}</span>`);
  if (f === "expert_usage" && meta && meta.rate) {
    kv("color", t("E{e} の選択率 {p}(一様 {u})", { e: h.expert, p: pct(meta.rate[h.expert]), u: pct(li.n_expert_used / li.n_expert) }));
  } else if (f.startsWith("experts:") && meta && meta.experts) {
    const r = meta.experts[h.expert];
    if (r) kv("color", `E${h.expert} · z ${fmt(r.z, 2)} · null ${fmt(r.null_pct, 2)} · usage ${fmt(r.usage_shift, 3)} · cos ${fmt(r.contrib_cos, 3)}`);
  } else if (v && f !== "none" && !f.startsWith("search:") && Number.isFinite(v[flat])) {
    kv("color", `${esc(fieldLabel(f))} = ${fmt(v[flat], 3)}`);
  }
  const ro = state.firesRouted && state.firesRouted.get(L);
  if (ro && ro.includes(h.expert)) kv("fires", t("このトークンで選ばれた専門家({i} 番目)", { i: ro.indexOf(h.expert) + 1 }));
  const r = state.recipe;
  if (r) {
    const xs = [r.findMoe({ layer: L, kind: "expert_neuron", expert: h.expert, neuron: h.neuron, mode: "add" }),
                r.findMoe({ layer: L, kind: "expert_neuron", expert: h.expert, neuron: h.neuron, mode: "gain" }),
                r.findMoe({ layer: L, kind: "expert", expert: h.expert, mode: "gain" }), r.findMoe({ layer: L, kind: "expert", expert: h.expert, mode: "route" })]
      .filter(Boolean).map((u) => `${u.kind === "expert" ? `E${h.expert} ` : ""}${u.mode === "gain" ? `×${fmt(u.k, 2)}` : `${u.mode === "route" ? "route " : ""}${u.dose >= 0 ? "+" : "−"}${fmt(Math.abs(u.dose), 2)}`}`);
    if (xs.length) kv("recipe", xs.join(" · "));
  }
  lines.push(`<span class="t-wait">${t("クリックでくわしく見る(専門家は「移動」の欄に L{L} E{e})", { L, e: h.expert })}</span>`);
  return lines.join("<br>");
}

function tooltipHTML(h) {
  if (h.head !== undefined) return headTooltipHTML(h);
  if (h.expert !== undefined) return expertTooltipHTML(h);
  const who = h.shared ? `shared N${h.neuron}` : h.expert !== undefined ? `E${h.expert} N${h.neuron}` : `N${h.neuron}`;
  const L = h.layer, n = h.neuron, lines = [];
  const name = state.model && !h.shared && h.expert === undefined ? (state.model.names || {})[`${L}:${n}`] : null;
  lines.push(`<span class="t-id">L${L} ${who}</span>${name ? `<span class="t-name">${esc(name)}</span>` : ""}`);
  if (!state.model || h.shared || h.expert !== undefined) return lines.join("<br>");
  const c = cov(L);
  let waiting = false;
  if (c.sweep_runs.length) {
    const us = unitsCache.peek(L);
    if (!us) { waiting = true; unitsCache.get(L).then(rehover); }
    else {
      const u = us.byN.get(n);
      if (u) lines.push(`<span class="t-k">sweep</span>${u.words.map(esc).join(" · ")}<span class="t-v">mass ${fmt(u.mass, 1)} · #${u.rank}/${u.n_ranked}</span>`);
    }
  }
  if (c.steer_lens || c.logit_lens) {
    const hv = hoverCache.peek(L);
    if (!hv) { waiting = true; hoverCache.get(L).then(rehover); }
    else if (state.vocab) {
      const ids = (a, b) => Array.from(hv.ids.subarray(n * 24 + a, n * 24 + b)).filter((i) => i >= 0).map((i) => state.vocab[i]);
      if (hv.meta.steer && Number.isFinite(hv.kl[2 * n])) {
        lines.push(`<span class="t-k plus">steer+</span>${toksHTML(ids(0, 6))}<span class="t-v">KL ${fmt(hv.kl[2 * n], 3)}</span>`);
        lines.push(`<span class="t-k minus">steer−</span>${toksHTML(ids(6, 12))}<span class="t-v">KL ${fmt(hv.kl[2 * n + 1], 3)}</span>`);
      }
      const lp = ids(12, 18);
      if (hv.meta.logit && lp.length) {
        lines.push(`<span class="t-k plus">logit+</span>${toksHTML(lp)}`);
        lines.push(`<span class="t-k minus">logit−</span>${toksHTML(ids(18, 24))}`);
      }
    } else waiting = true;
  }
  const f = state.overlay.field, v = state.overlay.values.get(L);
  if (v && f !== "none" && !f.startsWith("search:") && Number.isFinite(v[n])) {
    lines.push(`<span class="t-k">color</span><span class="t-v t-c">${esc(fieldLabel(f))} = ${fmt(v[n], f.startsWith("cos:") || f.startsWith("writers:") ? 4 : 3)}</span>`);
  }
  if (waiting) lines.push(`<span class="t-wait">${t("読み込み中…")}</span>`);
  return lines.join("<br>");
}

function rehover() { if (state.map && state.map.hover) showTooltip(state.map.hover); }

function showTooltip(h) {
  const tip = $("#tooltip");
  if (!h) { tip.classList.add("hidden"); return; }
  tip.innerHTML = tooltipHTML(h);
  tip.classList.remove("hidden");
  const wrap = $("#map-stage").getBoundingClientRect();
  let x = h.px + 16, y = h.py + 16;
  if (x + tip.offsetWidth > wrap.width - 6) x = Math.max(6, h.px - tip.offsetWidth - 12);
  if (y + tip.offsetHeight > wrap.height - 6) y = Math.max(6, h.py - tip.offsetHeight - 12);
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}

// --- 状態表示・凡例 -----------------------------------------------------------------------------------------
function updateStatus() {
  const m = state.model ? state.model.meta : { name: state.arch.arch };
  const map = state.map;
  const where = map && map.front !== null ? `L${map.front}` : t("{n} 層", { n: state.arch.n_layer });   // 層の説明は選択欄にある
  const flash = state.flash && state.flash.until > Date.now() ? state.flash.text : "";        // ジョブの結果などの一時的な知らせ
  const sp = state.model && state.model.speed;                  // GPU / CPU の層と推定の速さ(CHANGE-03 C)。CPU の層があるときだけ出す
  const off = sp && sp.cpu_layers > 0 ? ` · ${t("GPU {g} 層 / CPU {c} 層、約 {v} tok/s", { g: sp.gpu_layers, c: sp.cpu_layers, v: Math.round(sp.decode_tok_s) })}` : "";
  $("#status-main").textContent = `${m.name} · ${where}${off}${flash ? ` · ${flash}` : ""}${state.note ? ` · ${state.note}` : ""}`;
  $("#status-main").title = $("#status-main").textContent + (sp ? ` · ${t("GPU {g} 層 / CPU {c} 層、約 {v} tok/s", { g: sp.gpu_layers, c: sp.cpu_layers, v: Math.round(sp.decode_tok_s) })}` : "");
  $("#perf").textContent = state.view === "embed"
    ? (embedView && embedView.data ? t("rollout {n} 本", { n: embedView.data.points.length.toLocaleString() }) : "—")
    : state.view !== "map" ? ""                                           // 地図でない画面は、上の帯で分かる
    : `${t("{n} 点", { n: (map?.nPoints ?? 0).toLocaleString() })} · ${map && map.fps !== null ? map.fps.toFixed(0) : "—"} fps`;
}

// 地図の上の「線: 直接」。「線: 」を span に分け、地図が狭いときは CSS で省く(文字列としては今までどおり「線: 直接」)
function linkLabel() {
  const full = t({ direct: "線: 直接", web: "線: 多段", off: "線: なし" }[state.linkMode]), i = full.indexOf(": ");
  $("#web-toggle").innerHTML = i < 0 ? esc(full) : `<span class="mb-long">${esc(full.slice(0, i + 2))}</span>${esc(full.slice(i + 2))}`;
}

function legend() {
  const kinds = new Set(state.arch.layers.map((li) => li.mixer));
  const o = state.overlay;
  const it = (...xs) => `<span class="it">${xs.join("")}</span>`, sw = (c) => `<span class="sw" style="background:${c}"></span>`;
  const itl = (x, cls = "") => `<span class="it long ${cls}">${x}</span>`;    // 長い説明は折り返してよい(地図の幅を越えない)
  const parts = [];
  if (kinds.has("attention")) parts.push(it(sw("#9fb3cf"), t("attention(太い縁)")));
  if (kinds.has("linear_attention")) parts.push(it(sw("#3a4656"), t("線形注意(細い縁)")));
  if (kinds.has("recurrent")) parts.push(it(sw("#3a4656"), t("回帰(細い縁)")));
  if (kinds.has("conv")) parts.push(it(sw("#3a4656"), t("畳み込み(細い縁)")));
  const floors = [...o.metas.values()].map((m) => m.floor);
  const color = o.field === "none" ? it(sw("#10141b"), t("データ無し"))
    : `<b>${esc(fieldLabel(o.field))}</b> ${legendHTML(o.field, o.scale || {}, { threshold: o.threshold, nHits: o.hits ? o.hits.length : 0, floors })}`;
  const fh = state.heads && state.heads.field === "fires_heads"                                  // fires のヘッドの注目(点の色と一緒に出す)
    ? `<div><b>${esc(fieldLabel("fires_heads"))}</b> ${legendHTML("fires_heads", state.heads.scale)}</div>` : "";
  const litWhat = headField(o.field) ? t("光るヘッドの数(最多の層で最も明るい)") : t("光る点の数(最多の層で最も明るい)");
  const frame = o.field === "none" ? "" : `<div>${it(`${t("シートの枠")}: `, sw("#252b33"), t("データ無し"))}${it(sw("#5e4a26"), "→", sw("#f0b850"), litWhat)}` +
    (o.factor < 1 ? itl(t("(光る点が全体の {p}% あるので、点は一律に暗くし、数は枠で示す)", { p: Math.round(0.02 / o.factor * 100) })) : "") +
    (o.weak && o.weak.size ? itl(t("({layers} は活性統計が無く文章内 p99 で割ったので、枠の比較から外した)", { layers: [...o.weak].map((L) => `L${L}`).join(", ") })) : "") + "</div>";
  const ring = (c) => `<span class="sw ring" style="border-color:${c}"></span>`;
  const ag = agent ? agent.state : null;
  const hbox = (c) => `<span class="sw hbox" style="border-color:${c}"></span>`;
  const tile = (c) => `<span class="sw tile" style="border-color:${c}"></span>`;
  const rx = state.recipe ? state.recipe.moe() : [];
  const marks = (state.recipe && (state.recipe.neurons().length || rx.some((u) => u.kind === "expert_neuron"))
    ? [it(ring("#f2d24b"), t("レシピ +")), it(ring("#c94fa7"), t("レシピ −(大きさ = |dose|)"))] : [])
    .concat(state.focus ? [it(ring("#ffffff"), t("開いているニューロン"))] : [])
    .concat(state.recipe && state.recipe.heads().length ? [it(hbox("#f2d24b"), hbox("#c94fa7"), t("レシピのヘッド(黄 = 強める ×k > 1、赤紫 = 弱める・消す ×k < 1)"))] : [])
    .concat(state.recipe && state.recipe.projHeads().length ? [it(hbox("#c94fa7"), t("レシピのヘッドの射影(s > 0 = 方向成分を引く、黄 = s < 0 で強める)"))] : [])
    .concat(state.headFocus ? [it(hbox("#ffffff"), t("開いているヘッド"))] : [])
    .concat(rx.some((u) => u.kind === "expert") ? [it(tile("#f2d24b"), tile("#c94fa7"), t("レシピの専門家(黄 = 強める・選ばれやすく、赤紫 = 弱める・消す・選ばれにくく)"))] : [])
    .concat(state.expertFocus ? [it(tile("#ffffff"), t("開いている専門家"))] : [])
    .concat(state.firesRouted ? [it(tile("#6fe3ff"), t("fires のトークンで選ばれた専門家"))] : [])
    .concat(ag && ag.highlights.length ? [it(`<span class="sw ring dash agent"></span>`, `${t("エージェントの強調")}${ag.label ? ` (${esc(ag.label)})` : ""}`)] : [])
    .concat(ag && ag.notes.length ? [itl(`<span class="sw ring agent small"></span><span class="ag-note-sw">${t("エージェント")} ✎</span>` +
      t("エージェントの注釈(小さな輪。札は 28 字まで、マウスを当てると全文、クリックで開く)"))] : [])
    .concat(ag && ag.highlights.length + ag.notes.length > 30 ? [itl(t("(札は 30 枚まで。残りは輪だけで、全部は上の帯の「エージェント」の一覧)"))] : []);
  const line = (c) => `<span class="sw line" style="background:${c}"></span>`;
  const links = state.links ? `<div>${it(state.links.web ? t("多段の配線({h} 段、{n} 本): ", { h: state.webHops, n: state.links.n }) : t("配線(上流・下流 {n} 本): ", { n: state.links.n }))}${
    it(line("#f2d24b"), t("黄 = 読み手(線の先)を + に押す"))}${it(line("#ff70d0"), t("赤紫 = 読み手を − に押す"))}${
    itl(state.links.web ? t("色 = 各辺の符号(経路の積ではない)、明るさ = z(表示中の最大に対する相対)、暗い線 = web の端(この先はたどっていない)") +
      (state.map && state.map.front !== null ? t("。正面ビューの札は 1 段目だけ(全体ビューで全体を見る)") : "")
      : t("明るさ = z(表示中の最大に対する相対)。正面ビューでは右 = 下流、左(破線)= 上流"), "lk")}</div>` : "";
  const moe = isMoE() ? t("、MoE は専門家ごとの小さな正方形") : "";
  const lay = state.layout && state.layout !== "index"
    ? t("シート内の並び = {k} 配置(UMAP)。近くにあっても似ているのは弱い傾向だけ", { k: state.layout }) +
      (state.layoutMissing && state.layoutMissing.length ? t("(未計算の {n} 層は番号順)", { n: state.layoutMissing.length }) : "")
    : t("シート内の並びはニューロン番号順(近くにあっても似ているとは限らない)");
  const st = state.model && state.arch.layers.some((li) => li.head_dim)
    ? t("各層 = 手前の板(mixer、上辺の刻み = ヘッド。マウスを当てると番号、クリックでくわしく見る)+ 奥のシート(MLP の全ニューロン{moe})、下の線 = 残差", { moe })
    : t("各層 = 手前の板(mixer、上辺の刻みが head の数)+ 奥のシート(MLP の全ニューロン{moe})、下の線 = 残差", { moe });
  const big = state.map && state.map.coarse ? `<div class="note st">${t("MoE は 1 トークンで一部の専門家だけが動くので、1 点 = 1 専門家で描いています。点をクリックすると中のニューロンが広がります。右の小さい四角は毎トークン動く共有の専門家です")}</div>` : "";
  const dt = state.map && state.map._detail;
  const back = dt ? `<div class="detail-row">${t("L{L} E{e} のニューロンを表示中", { L: dt.layer, e: dt.expert })} <button class="small" id="detail-back">${t("専門家の格子に戻す")}</button></div>` : "";
  const streams = state.arch.hc_streams ? `<div class="note st">${t("残差は {n} 本の流れで、読むときはその平均を使います", { n: state.arch.hc_streams })}</div>` : "";
  const ink = state.arch.inkling;                   // Inkling 2(docs/inkling2.md)
  const inkNote = ink ? `<div class="note st">${(ink.n_passes > 1 ? t("層 {a}〜{b} を {n} 回続けて実行します(実行順の段 {s})。", { a: ink.core_start, b: ink.core_end - 1, n: ink.n_passes, s: ink.n_steps }) : "")
    + t("残差は 1 本ではなく、層 {starts} で新しい流れが始まり、各副層はそれまでの流れを学習された重みで混ぜて読みます。attention は窓つき({w} トークン)で、層 {full} だけ全体を見ます。",
        { starts: Array.from({ length: Math.ceil(ink.n_stored / ink.block) }, (_, i) => i * ink.block).join(", "), w: ink.window, full: ink.full_layers.join(", ") })
    + t("このモデルで gne が扱うのは、読み込み・情報・マップ・会話と、CHiPS の流れ(方向とヘッドを作る → レシピで会話・書き出し)です。ほかの中を測る・書き換える機能は、理由を出して止まります")}</div>`
    + (state.model ? `<div class="detail-row"><button class="small" id="inkling-chat">${t("会話する")}</button></div>` : "") : "";   // 狭い地図でも隠さない
  const lp = state.arch.loop;                       // 同じ層を 2 回実行するモデル(sensenova_loop)
  const loop = lp ? `<div class="note st">${t("層 {a}〜{b} を 2 回続けて実行します。層 {c}〜{d} はその 2 回目で、重みは同じです(書き換えは両方の回に効きます)。各回の中の残差は 2 本の流れで、読むときはその平均を使います",
    { a: lp.lo1, b: lp.lo2 - 1, c: lp.lo2, d: lp.hi2 - 1 })}</div>` : "";
  $("#legend").innerHTML = `<div>${color}</div>${fh}${frame}<div>${parts.join("")}</div>${marks.length ? `<div>${marks.join("")}</div>` : ""}${links}` +
    back + big + streams + loop + inkNote + `<div class="note st">${st}</div>` +
    `<div class="note">${lay}</div>`;
}

// --- overlay(§4.3) --------------------------------------------------------------------------------------
let overlayToken = 0;

function fillColorSelect() {
  const sel = $("#color-select");
  const names = ["none", ...Object.keys(FIELDS).filter((k) => k !== "none" && (k !== "expert_usage" || isMoE())),
                 ...(state.model ? state.model.directions.map((d) => `cos:${d}`) : []),
                 ...(state.model ? (state.model.writers || []).map((w) => `writers:${w.name}`) : []),
                 ...(state.model ? (state.model.experts || []).map((x) => `experts:${x.name}`) : [])];   // 専門家の対照分析(CHANGE-05 G)
  const heads = state.model ? state.model.heads || [] : [];                // 保存済みのヘッドの対照分析(CHANGE-04 G)
  sel.innerHTML = names.map((k) => {
    const n = state.model && k !== "none" ? layersWith(k, state.model).length : 0;
    const dis = k !== "none" && !n;
    return `<option value="${esc(k)}"${dis ? " disabled" : ""}>${esc(fieldLabel(k))}${k === "none" ? "" : dis ? ` (${t("データ無し")})` : ` (${t("{n} 層", { n })})`}</option>`;
  }).join("") + heads.map((h) => `<option value="${esc(`heads:${h.name}`)}">${esc(fieldLabel(`heads:${h.name}`))} (${t("{n} ヘッド", { n: h.n_heads })})</option>`).join("")
    + (state.model ? state.model.causal || [] : []).flatMap((c) => [["causal", "ablate"], ["eta", "marginal"]]   // 因果スクリーニング(CHANGE-06 G)
      .filter(([, m]) => (c.n_rows || {})[m]).map(([k, m]) => `<option value="${esc(`${k}:${c.name}`)}">${esc(fieldLabel(`${k}:${c.name}`))} (${t("{n} ヘッド", { n: c.n_rows[m] })})</option>`)).join("");
  const f = state.overlay.field;
  if (f.startsWith("search:") || f.startsWith("fires:")) sel.insertAdjacentHTML("beforeend", `<option value="${esc(f)}">${esc(fieldLabel(f))}</option>`);
  sel.value = state.overlay.field;
}

async function refreshModel() {
  const m = await getJSON("/api/model");
  state.model.coverage = m.coverage;
  state.model.names = m.names;
  state.model.directions = m.directions;
  state.model.layouts = m.layouts;
  state.model.connections = m.connections;
  state.model.runs = m.runs;
  state.model.heads = m.heads;
  state.model.writers = m.writers;
  state.model.causal = m.causal;
  state.model.direction_sets = m.direction_sets;
  state.model.keys = m.keys;                                             // CHANGE-07: 鍵つきの書き込みの鍵
  await refreshExperts();
}

// 保存済みの専門家の対照分析(gne experts contrast、CHANGE-05 G)。MoE のモデルだけ
async function refreshExperts() {
  if (!state.model || !isMoE()) return;
  try { state.model.experts = (await getJSON("/api/experts")).contrasts; } catch { state.model.experts = state.model.experts || []; }
}

// --- ヘッドの色(CHANGE-04 G): 板の上辺の帯。heads:<name> は対照分析の z、fires_heads は fires で選んだトークンへの注目 ----------
const headsCache = new LayerCache((name) => getJSON(`/api/heads/${encodeURIComponent(name)}`));
const causalCache = new LayerCache((name) => getJSON(`/api/causal/${encodeURIComponent(name)}`));   // CHANGE-06 G
const firesHeadsCache = new LayerCache(async (fid) => {
  const r = await getBin(`/api/fires/${fid}/heads`);
  const [n, T] = r.shape.split(",").map(Number);
  return { v: new Float32Array(r.buf), n, T, meta: r.meta };
});

// 今の state.heads で帯を塗る。層ごとの光るヘッドの数を返す
function colorHeads() {
  const ho = state.heads, cols = new Map(), lit = new Map();
  if (!ho) { state.map.setHeadColors(null); return lit; }
  for (const [L, v] of ho.values) {
    const c = colorizeHeads(ho.field === "fires_heads" ? "fires_heads" : headField(ho.field), v,
                            { ...ho.scale, nullPct: ho.nulls ? ho.nulls.get(L) : null, excluded: ho.excluded ? ho.excluded.get(L) : null });
    cols.set(L, c);
    lit.set(L, c.lit);
  }
  state.map.setHeadColors(cols);
  return lit;
}

function clearHeads() {
  if (!state.heads) return;
  state.heads = null;
  state.map.setHeadColors(null);
}

// --- 専門家のタイルの枠(CHANGE-05 G): 開いている専門家(白、いちばん外)、レシピの専門家全体の gain・route
// (黄 = 強める・選ばれやすく、赤紫 = 弱める・消す・選ばれにくく)、fires で選んだトークンで選ばれた専門家(水色、内側) ----------
function updateTileFrames() {
  if (!state.map) return;
  const items = [];
  if (state.expertFocus) items.push({ ...state.expertFocus, color: 0xffffff, ring: 0 });
  for (const u of state.recipe ? state.recipe.moe() : []) {
    if (u.kind === "expert") items.push({ layer: u.layer, expert: u.expert, color: (u.mode === "gain" ? u.k > 1 : u.dose > 0) ? 0xf2d24b : 0xc94fa7, ring: 1 });
  }
  if (state.firesRouted) for (const [L, es] of state.firesRouted) for (const e of es) items.push({ layer: L, expert: e, color: 0x6fe3ff, ring: 2 });
  state.map.setTileFrames(items);
}

function clearRouted() {
  if (!state.firesRouted) return;
  state.firesRouted = null;
  updateTileFrames();
}

// overlay causal:<name>(ablate の causal_max)・eta:<name>(marginal の η)。因果スクリーニングの行(CHANGE-06 G)
async function applyCausalOverlay(field, tok) {
  const kind = headField(field), name = field.slice(kind.length + 1);
  causalCache.done.delete(name);                                  // 作り直したかもしれないので取り直す
  const d = await causalCache.get(name);
  if (tok !== overlayToken) return null;
  const mode = kind === "eta" ? "marginal" : "ablate", key = kind === "eta" ? "eta" : "causal_max";
  const rows = d.rows.filter((r) => (r.mode || "ablate") === mode).sort((a, b) => (b[key] ?? -Infinity) - (a[key] ?? -Infinity));
  const values = new Map(), excluded = new Map(), info = new Map();
  let mx = 0;
  rows.forEach((r, i) => {
    const li = state.arch.layers[r.layer];
    if (!li || !(r.head < li.n_head)) return;
    if (!values.has(r.layer)) { values.set(r.layer, new Float32Array(li.n_head).fill(NaN)); excluded.set(r.layer, new Uint8Array(li.n_head)); }
    const x = r[key];
    values.get(r.layer)[r.head] = x ?? NaN;
    if (r.excluded) excluded.get(r.layer)[r.head] = 1;
    else if (Number.isFinite(x)) mx = Math.max(mx, Math.abs(x));
    info.set(`${r.layer}:${r.head}`, { ...r, rank: i + 1 });
  });
  state.heads = { field, values, excluded, info, n: rows.length, scale: { max: mx, primary: d.primary } };
  return colorHeads();
}

// overlay heads:<name>: 対照分析の全ヘッドの z。点(ニューロン)は塗らない
async function applyHeadsOverlay(field, tok) {
  if (headField(field) !== "heads") return applyCausalOverlay(field, tok);
  const name = field.slice(6);
  headsCache.done.delete(name);                                   // 作り直したかもしれないので取り直す
  const d = await headsCache.get(name);
  if (tok !== overlayToken) return null;
  const values = new Map(), nulls = new Map(), info = new Map(), lit = [];
  d.rows.forEach((r, i) => {
    const li = state.arch.layers[r.layer];
    if (!li || !(r.head < li.n_head)) return;
    if (!values.has(r.layer)) { values.set(r.layer, new Float32Array(li.n_head).fill(NaN)); nulls.set(r.layer, new Float32Array(li.n_head).fill(NaN)); }
    values.get(r.layer)[r.head] = r.z ?? NaN;
    nulls.get(r.layer)[r.head] = r.null_pct ?? NaN;
    info.set(`${r.layer}:${r.head}`, { ...r, rank: i + 1 });
    if ((r.null_pct ?? 0) >= 0.95 && Number.isFinite(r.z)) lit.push(r.z);
  });
  state.heads = { field, values, nulls, info, n: d.rows.length,
                  scale: { lo: lit.length ? Math.min(...lit) : 0, hi: lit.length ? Math.max(...lit) : 1 } };
  return colorHeads();
}

// fires のヘッドの注目(fires_heads): 選んだトークンへの、後ろの位置からの注目の平均。全トークン(-1)は各ヘッドの最大
async function applyFiresHeads(fid, tok, label) {
  const tokn = overlayToken;
  let x;
  try { x = await firesHeadsCache.get(fid); }
  catch (e) { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); clearHeads(); legend(); return; }
  if (tokn !== overlayToken) return;
  const values = new Map();
  let mx = 0;
  x.meta.heads.forEach(([L, h], i) => {
    if (!values.has(L)) values.set(L, new Float32Array(state.arch.layers[L].n_head).fill(NaN));
    const row = x.v.subarray(i * x.T, (i + 1) * x.T);
    let v = NaN;
    if (tok === -1) { for (let p = 1; p < x.T; p++) if (Number.isFinite(row[p]) && !(row[p] <= v)) v = row[p]; }
    else if (tok < x.T) v = row[tok];
    values.get(L)[h] = v;
    if (Number.isFinite(v)) mx = Math.max(mx, v);
  });
  state.heads = { field: "fires_heads", values, scale: { max: mx }, label };
  colorHeads();
  legend();
  rehover();
}

// 枠の明るさ = その層で光っている点の数(いちばん多い層を 1 とする、比例)。全体ビューでは上位 3 層に札も出す。
// 方向が強い層などが、点の大きさに頼らず一目で分かるように(F40)
// weak: 比べにくい層(fires で活性統計が無く文章内 p99 で割った層など)。最大と札からは外し、枠は最も暗くする
function showLayerCounts(lit, unit = "点", weak = new Set()) {           // unit: 点 / 件
  const mx = Math.max(1, ...[...lit].filter(([L]) => !weak.has(L)).map(([, c]) => c));
  state.map.setFrameColors(new Map([...lit].map(([L, c]) => [L, weak.has(L) ? 0 : c / mx])));
  const top = [...lit].filter(([L, c]) => c > 0 && !weak.has(L)).sort((a, b) => b[1] - a[1]).slice(0, 3);
  state.map.setBadges(top.map(([L, c]) => ({ layer: L, text: `L${L} · ${t(`{c} ${unit}`, { c })}` })));
}

function recolor() {
  const o = state.overlay, map = state.map;
  map.resetColors();
  const lit = new Map(), rgbas = new Map();
  let total = 0;
  for (const [L, v] of o.values) {
    const named = new Set(Object.keys(state.model.names || {}).filter((k) => +k.split(":")[0] === L).map((k) => +k.split(":")[1]));
    const li = moeLayer(L);
    const rgba = colorize(o.field, v, o.metas.get(L), o.scale, { threshold: o.threshold, named, nPer: li ? li.n_ff : 0 });
    rgbas.set(L, rgba);
    lit.set(L, rgba.lit);
    total += v.length;
  }
  o.factor = emphasisFactor([...lit.values()].reduce((a, b) => a + b, 0), total);   // 全層で同じ係数(F39)
  for (const [L, rgba] of rgbas) map.setLayerColors(L, emphasize(rgba, o.factor));
  o.lit = lit;
  map.setStructureDim(0.35);
  showLayerCounts(lit, "点", o.weak || new Set());
  legend();
}

async function applyOverlay(field) {
  const tok = ++overlayToken, t0 = performance.now();
  const o = state.overlay;
  if (!field.startsWith("search:")) { o.hits = null; o.factor = 1; }
  o.weak = new Set();
  if (o.field !== field && !field.startsWith("search:")) o.threshold = null;
  o.field = field;
  o.scale = null;                                  // 読み込みが終わるまで前の overlay の尺度を使わない
  $("#cos-thr-wrap").classList.toggle("hidden", !field.startsWith("cos:") && !field.startsWith("writers:"));
  clearHeads();
  clearRouted();
  if (headField(field) && state.model) {                                 // ヘッドの対照分析・因果スクリーニング: 板の上辺の帯だけを塗る
    o.values = new Map(); o.metas = new Map(); o.factor = 1;
    state.map.resetColors(); state.map.setStructureDim(0.35);
    state.note = t("{f} を読み込み中 {a}/{b}", { f: fieldLabel(field), a: 0, b: 1 });
    updateStatus();
    await refreshModel();
    if (tok !== overlayToken) return;
    fillColorSelect();
    let lit;
    try { lit = await applyHeadsOverlay(field, tok); }
    catch (e) { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return; }
    if (!lit) return;
    o.scale = state.heads.scale;
    state.note = "";
    showLayerCounts(lit, "ヘッド");
    legend();
    o.ms = performance.now() - t0;
    updateStatus();
    rehover();
    return;
  }
  if (field === "none" || !state.model) {
    o.values = new Map(); o.metas = new Map(); o.scale = null;
    state.map.resetColors(); state.map.setStructureDim(1); state.map.setFrameColors(new Map()); state.map.setBadges([]);
    fillColorSelect(); legend(); rehover();
    return;
  }
  await refreshModel();
  if (tok !== overlayToken) return;
  fillColorSelect();
  const Ls = layersWith(field, state.model);
  let done = 0;
  state.note = t("{f} を読み込み中 {a}/{b}", { f: fieldLabel(field), a: 0, b: Ls.length });
  updateStatus();
  for (const L of Ls) fieldCache.done.delete(`${L}|${field}`);   // 計算が進んでいるかもしれないので取り直す
  const res = await Promise.all(Ls.map((L) => fieldCache.get(`${L}|${field}`).then((r) => {
    done++;
    if (tok === overlayToken) { state.note = t("{f} を読み込み中 {a}/{b}", { f: fieldLabel(field), a: done, b: Ls.length }); updateStatus(); }
    return r;
  }))).catch((e) => { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return null; });
  if (!res || tok !== overlayToken) return;
  const loaded = res.filter((r) => r.meta.has);
  o.values = new Map(loaded.map((r) => [r.L, r.v]));
  o.metas = new Map(loaded.map((r) => [r.L, r.meta]));
  o.scale = globalScale(field, loaded);
  if (field.startsWith("cos:") || field.startsWith("writers:")) {
    const thr = $("#cos-thr");
    if (o.threshold === null) o.threshold = o.scale.p999;           // 全層の上位 0.1%: 方向に強く沿うニューロンだけが光る
    thr.max = String(o.scale.max); thr.step = String(o.scale.max / 400); thr.value = String(o.threshold);
    $("#cos-thr-val").textContent = `${field.startsWith("cos:") ? "|cos|" : t("|寄与|")} ≥ ${o.threshold.toFixed(field.startsWith("cos:") ? 3 : 4)}`;
  }
  state.note = "";
  recolor();
  o.ms = performance.now() - t0;           // 切り替えにかかった時間(計測用)
  updateStatus();
  rehover();
}

function applyHits(q, mode, hits) {
  const o = state.overlay, map = state.map;
  ++overlayToken;
  if (!o.field.startsWith("search:")) o.prev = o.field;
  o.field = `search:${q}`;
  o.hits = hits;
  o.factor = 1;
  o.values = new Map(); o.metas = new Map(); o.scale = null;
  $("#cos-thr-wrap").classList.add("hidden");
  clearHeads();
  clearRouted();
  map.resetColors();
  const byL = new Map();
  for (const h of hits) { if (!byL.has(h.layer)) byL.set(h.layer, []); byL.get(h.layer).push(h.neuron); }
  for (const [L, ns] of byL) map.setLayerColors(L, colorizeHits(state.arch.layers[L].n_ff, ns));
  map.setStructureDim(0.35);
  showLayerCounts(new Map([...byL].map(([L, ns]) => [L, ns.length])), "件");
  fillColorSelect();
  legend();
}

// fires の値で色を付ける(全層の値を 1 回で取る)。tok = -1 は全トークンでの |最大|。
// heads なら板の上辺のヘッドも、選んだトークンへの注目で塗る(fires_heads)
async function applyFiresOverlay(fid, tok, label, thr, heads = false) {
  const tokn = ++overlayToken, o = state.overlay;
  if (!o.field.startsWith("fires:") && !o.field.startsWith("search:")) o.prev = o.field;
  state.note = t("fires の値を読み込み中");
  updateStatus();
  let r;
  try { r = await getBin(`/api/fires/${fid}/field`, { tok }); }
  catch (e) { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return; }
  if (tokn !== overlayToken) return;
  const sizes = r.shape.split(",").map(Number), all = new Float32Array(r.buf), has = new Set(r.meta.layers);
  o.field = `fires:${fid}:${label}`;
  o.hits = null;
  o.weak = new Set(r.meta.text_p99 || []);
  o.threshold = thr;
  o.values = new Map(); o.metas = new Map();
  let off = 0;
  sizes.forEach((n, L) => { if (has.has(L)) { o.values.set(L, all.subarray(off, off + n)); o.metas.set(L, {}); } off += n; });
  o.scale = { max: r.meta.max };
  $("#cos-thr-wrap").classList.add("hidden");
  state.note = "";
  recolor();
  fillColorSelect();
  updateStatus();
  rehover();
  if (heads) applyFiresHeads(fid, tok, label); else { clearHeads(); legend(); }
}

// --- 配置(§4.4)と配線(§4.7) ------------------------------------------------------------------------------
const layoutCache = new LayerCache(async (key) => {
  const [L, kind] = key.split("|");
  return new Int32Array((await getBin(`/api/layer/${L}/layout`, { kind })).buf);
});

async function applyLayout(kind) {
  state.layout = kind;
  const Ls = state.arch.layers.filter((li) => li.ffn === "dense").map((li) => li.index);
  const have = new Set(kind === "index" || !state.model ? [] : (state.model.layouts || {})[kind] || []);
  if (kind !== "index") { state.note = t("配置 {k} を読み込み中", { k: kind }); updateStatus(); }
  const cells = await Promise.all(Ls.map((L) => (have.has(L) ? layoutCache.get(`${L}|${kind}`).catch(() => null) : null)));
  if (state.layout !== kind) return;
  state.layoutMissing = [];
  Ls.forEach((L, i) => { state.map.setLayout(L, cells[i]); if (kind !== "index" && !cells[i]) state.layoutMissing.push(L); });
  state.note = "";
  updateStatus();
  legend();
}

// 開いたニューロンの配線。web が off なら直接の上流・下流(各 14)、on なら多段の web
async function showLinks() {
  const f = state.focus, c = state.model && state.model.connections;
  if (!f || f.kind !== "neuron" || !c || state.linkMode === "off" || moeLayer(f.layer)) {   // MoE の層は connections の対象外
    state.map.setLinks(null); state.links = null; legend(); return;
  }
  const key = `${f.layer}:${f.n}:${state.web}`;
  state.linksKey = key;
  let edges;
  try {
    if (state.web) {
      const r = await getBin("/api/web", { layer: f.layer, n: f.n, hops: state.webHops, first: 8, k: 4, zmin: 2 });
      const a = new Int32Array(r.buf), rows = [];
      for (let i = 0; i < a.length; i += 7) rows.push(a.subarray(i, i + 7));
      const outD = new Set(), inU = new Set();                       // 続きのある辺(下流は先から、上流は元へさらに辺がある)
      for (const x of rows) { if (x[5] > 0) outD.add(`${x[0]}:${x[1]}`); else inU.add(`${x[2]}:${x[3]}`); }
      edges = rows.map((x) => ({ sl: x[0], sn: x[1], dl: x[2], dn: x[3], z: Math.abs(x[4]) / 10, sign: Math.sign(x[4]),
                                 dim: x[5] > 0 ? !outD.has(`${x[2]}:${x[3]}`) : !inU.has(`${x[0]}:${x[1]}`) }));
    } else {
      const d = await getJSON("/api/connections", { layer: f.layer, n: f.n, k: 14 });
      edges = [...d.down.map((e) => ({ sl: f.layer, sn: f.n, dl: e.layer, dn: e.neuron, z: e.z, sign: e.sign })),
               ...d.up.map((e) => ({ sl: e.layer, sn: e.neuron, dl: f.layer, dn: f.n, z: e.z, sign: e.sign }))];
    }
  } catch (e) { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return; }
  if (state.linksKey !== key) return;
  state.links = { web: state.web, n: edges.length };
  state.map.setLinks(edges, { focus: { layer: f.layer, n: f.n } });
  legend();
}

// --- 検索(header、lens / words / name)。結果は LIST の「検索」タブに強い順で出し、当たりをマップで光らせる ---------------
function listTab(tab) {
  for (const b of document.querySelectorAll("#list-tabs button[data-tab]")) b.classList.toggle("on", b.dataset.tab === tab);
  for (const [name, id] of [["rank", "#rank"], ["search", "#search-list"], ["fires", "#fires-list"]]) {
    $(id).classList.toggle("hidden", tab !== name);
  }
}

async function runSearch() {
  const q = $("#search-q").value.trim(), mode = $("#search-mode").value;
  if (!q) { closeSearch(); return; }
  expand("list");
  $("#list-tabs button[data-tab=search]").classList.remove("hidden");
  listTab("search");
  searchList.loading(q);
  let r;
  try { r = await getJSON("/api/search", { q, mode, limit: 2000 }); }
  catch (e) { searchList.error(e.message); return; }
  searchList.show(r, state.model.names || {});
  applyHits(q, mode, r.hits);
}

function closeSearch() {
  $("#list-tabs button[data-tab=search]").classList.add("hidden");
  $("#search-list").innerHTML = "";
  listTab("rank");
  if (state.overlay.field.startsWith("search:")) applyOverlay(state.overlay.prev || "none");
}

// --- LIST・NEURON ----------------------------------------------------------------------------------------
let rank, neuron, layersView, searchList, chat, firesPanel, recipePanel, jobsBar, embedView, evalView, agent, headPanel, writersView, expertPanel, directionView, geometryView;

// パネル(左の LIST、右の「くわしく見る」と「レシピ」)を開く。真ん中の画面が狭くなりすぎたときだけ、ほかのパネルを細くたたむ:
// くわしく見るを開くときはレシピ → LIST の順(レシピは足せば開き直す)、LIST を開くときはレシピを、レシピを開くときは LIST を。見ている「くわしく見る」はたたまない
const MIN_VIEW = 560;                                                    // これより狭いと地図の上の帯が折り返す
function expand(id) {
  const p = $(`#${id}`);
  if (p.classList.contains("collapsed")) p.classList.remove("collapsed");
  makeRoom({ list: ["recipe"], detail: ["recipe", "list"], recipe: ["list"] }[id] || []);
  if (state.map) state.map.resize();
}

function makeRoom(order) {
  for (const x of order) {
    if ($("#map-wrap").clientWidth >= MIN_VIEW) break;
    $(`#${x}`).classList.add("collapsed");
  }
}

// 「くわしく見る」の中身の種類(ニューロン・ヘッド・専門家)を替えて開く。中身はそれぞれ残すので、上の切り替えで行き来できる
function expandRight(kind) {
  state.detailKind = kind;
  for (const k of ["neuron", "head", "expert"]) $(`#${k}-body`).classList.toggle("hidden", k !== kind);
  syncDetailKinds();
  expand("detail");
  if (kind === "head" && headPanel && headPanel.res && headPanel.tab === "pattern") headPanel.drawOut();   // ヒートマップを今の幅で描き直す
}

function syncDetailKinds() {
  const has = { neuron: !!state.focus, head: !!state.headFocus, expert: !!state.expertFocus };
  for (const b of $$("#detail-kinds button")) {
    b.disabled = !has[b.dataset.kind];
    b.classList.toggle("on", b.dataset.kind === state.detailKind);
    b.setAttribute("aria-pressed", String(b.dataset.kind === state.detailKind));
  }
}

// レシピのパネルを開く(tab: units 中身 / try 試す / out 書き出す)。どの入口から足したときも、置き換えたときも、これで開く
function showRecipe(tab = "units") {
  expand("recipe");
  recipePanel.tab = tab;
  recipePanel.render();
}

// レシピに足した・外したあと。足したときはパネルを開いて中身を見せる(どの入口でも同じ)。外しただけなら描き直すだけ
function recipeTouched(added) {
  if (added) showRecipe("units");
  else recipePanel.render();
}

// レシピを置き換える(どの入口でも同じ): いまのレシピが空でなければ確かめ、置き換えたらパネルを開く。やめたら false
async function replaceRecipe(name, apply) {
  if (!(await askReplace(state.recipe, name))) return false;
  apply();
  showRecipe("units");
  return true;
}

function openNeuron({ layer, n, kind = "neuron", run = null, tab = null }, { focus = true } = {}) {
  const first = !state.focus;
  state.shownNote = agent ? agent.noteOf(layer, n) : null;
  state.focus = { layer, n, kind };
  if (first) legend();
  expandRight("neuron");
  neuron.open({ layer, n, kind, run, tab });
  showLinks();
  if (kind === "neuron") {
    if (focus) state.map.focusNeuron(layer, n); else state.map.markNeuron(layer, n);
    const x = moeAddr(layer, n);                                         // MoE の層は L12 E37 N511(n は通し番号)
    history.replaceState(null, "", x ? `#L${layer}/E${x.expert}/N${x.neuron}` : `#L${layer}/N${n}`);
    $("#jump").value = x ? `L${layer} E${x.expert} N${x.neuron}` : `L${layer} N${n}`;
  }
  if (rank.layer !== layer) showLayerInList(layer).then(() => rank.select(layer, n, kind));
  else rank.select(layer, n, kind);
}

// HEAD パネルでヘッドを開く(CHANGE-04 G)。視点は動かさず、板の上辺の刻みに白い印
function openHead({ layer, head, tab = null }) {
  const li = state.arch.layers[layer];
  if (!li || !li.head_dim || !(head >= 0 && head < li.n_head)) return false;
  state.headFocus = { layer, head };
  expandRight("head");
  headPanel.open({ layer, head, tab });
  state.map.markHead(layer, head);
  history.replaceState(null, "", `#L${layer}/H${head}`);
  $("#jump").value = `L${layer} H${head}`;
  legend();
  return true;
}

// EXPERT パネルで専門家を開く(CHANGE-05 G)。視点は動かさず、地図のタイルに白い枠
function openExpert({ layer, expert }) {
  const li = moeLayer(layer);
  if (!li || !expertPanel || !(expert >= 0 && expert < li.n_expert)) return false;
  state.expertFocus = { layer, expert };
  expandRight("expert");
  expertPanel.open({ layer, expert });
  if (state.map.coarse) {                                                // 1 点 = 1 専門家の地図では、開いた専門家の中を広げる
    state.map.frontView(layer);
    state.map.setExpertDetail(layer, expert);
    if (state.overlay.values.has(layer)) recolor();
  }
  updateTileFrames();
  history.replaceState(null, "", `#L${layer}/E${expert}`);
  $("#jump").value = `L${layer} E${expert}`;
  legend();
  return true;
}

// 強さの候補(CHANGE-06)のその倍率のヘッドの射影をレシピに読み込む。候補に重ねたレシピ(with_recipe)が保存したレシピに
// あれば、そのユニットも一緒に入れる(無ければ入れずに、そう返す)
async function loadCandidate({ name, specs, direction, withRecipe }) {   // やめたら false
  let units = specs.map((x) => parseProj(x, direction)).filter(Boolean), note = null;
  if (withRecipe) {
    const stem = String(withRecipe).split("/").pop().replace(/\.ya?ml$/, "");
    let saved = [];
    try { saved = await getJSON("/api/recipes"); } catch { saved = []; }
    const x = saved.find((r) => r.name === stem && r.this_model);
    if (x) units = [...x.units, ...units];
    else note = t("重ねたレシピ {r} は保存したレシピに無いので、ヘッドの射影だけを読み込みました", { r: stem });
  }
  if (!(await replaceRecipe(name, () => state.recipe.load(name, units, null, null)))) return false;
  return note;
}

// Inkling 2(docs/inkling2.md): レシピを当てられないので、無介入の 1 列のチャットを、いまの層のニューロン 0 の欄に開く
function startPlainChat() {
  if (!$("#detail").classList.contains("wide")) $("#detail-wide").click();
  openNeuron({ layer: state.layer, n: 0, tab: "chat" }, { focus: false });
}

// レシピ全体を 3 列チャットで(recipe タブ・EXPERT パネル)。where = チャットを置くニューロン(無ければ開いているもの、レシピの最初)
function startRecipeChat(where = null) {
  const u = state.recipe.neurons()[0], m = state.recipe.moe().find((x) => x.kind === "expert_neuron");
  chat.useRecipe();
  if (!$("#detail").classList.contains("wide")) $("#detail-wide").click();        // 3 列は広い方が読みやすい
  const f = state.focus;
  if (where) openNeuron({ ...where, tab: "chat" }, { focus: false });
  else if (f && f.kind === "neuron") openNeuron({ layer: f.layer, n: f.n, tab: "chat" }, { focus: false });
  else if (u) openNeuron({ layer: u.layer, n: u.neuron, tab: "chat" });
  else if (m) openNeuron({ layer: m.layer, n: m.expert * state.arch.layers[m.layer].n_ff + m.neuron, tab: "chat" });
  else openNeuron({ layer: state.layer, n: 0, tab: "chat" });                  // ablate・専門家だけのレシピ: チャットの置き場所に
}

async function showLayerInList(L) {
  state.layer = L;
  $("#layer-select").value = String(L);              // header の層の選択欄も LIST の層にそろえる(視点は動かさない)
  if (!state.model) return;
  const us = await unitsCache.get(L).catch(() => ({ d: { layer: L, runs: [] } }));
  if (state.layer !== L) return;
  await rank.show(L, us.d, state.model.coverage);
  for (const a of document.querySelectorAll("#rank-empty a[data-l]")) {
    a.addEventListener("click", (ev) => { ev.preventDefault(); state.map.frontView(+a.dataset.l); });
  }
}

// ジョブが終わったら、そのデータを使うものを取り直す(coverage・overlay・LIST・hover)
async function onJobFinished(j) {
  const L = j.params && j.params.layer;
  const what = `${KIND[j.kind] || j.kind}${L !== undefined ? ` L${L}` : ""}`;
  state.flash = { text: `${t({ done: "完了", error: "失敗", cancelled: "中止" }[j.status])}: ${what}`, until: Date.now() + 10000 };   // 結果を先に(状態表示は狭いので)
  updateStatus();
  if (j.kind === "fieldtest" && evalView) evalView.ft.jobEnded(j);        // 実地テスト: eval ビューに結果を出す
  if (j.kind === "headproj_export" && recipePanel) recipePanel.lxDone(j);   // レシピのタブの LoRA・焼き込み
  if ((String(j.kind).startsWith("fish_") || j.kind === "nw_neurons" || j.kind === "direction_token_scan") && directionView) directionView.jobEnded(j);   // FiSH のタブ(層の走査も)
  if (String(j.kind).startsWith("direction_key") && directionView) directionView.jobEnded(j);   // CHANGE-07: 鍵の作成・確認・専門家・key-verify・一括
  if (j.kind === "head_pipeline" || j.kind === "heads_candidates" || j.kind === "heads_refine") {    // 一括・強さの候補・残りから追加: direction ビューに結果を出す
    if (j.status === "done") {
      if (j.kind !== "heads_candidates") causalCache.clear();
      state.lastResult = j.result && j.result.name ? { kind: j.kind, name: j.result.name } : state.lastResult;
    }
    if (directionView) directionView.jobEnded(j);
  }
  if (j.status !== "done" || !state.model) return;
  if (L !== undefined) { unitsCache.done.delete(L); hoverCache.done.delete(L); }
  await refreshModel();
  fillColorSelect();
  if (j.kind === "layout") { layoutCache.clear(); if (state.layout === j.params.kind) applyLayout(state.layout); }
  if (j.kind === "connections" && state.focus) { showLinks(); neuron.render(); }
  if (j.kind === "eval" && evalView) evalView.refresh(j.result && j.result.name);
  if (j.kind === "heads_writes" && j.status === "done" && geometryView) geometryView.refresh(j.result && j.result.name);   // 層の幾何の材料
  if (j.kind === "writers" && j.status === "done") {                      // 書き手の分析: overlay の選択肢と writers ビュー
    await refreshModel();
    fillColorSelect();
    if (writersView) writersView.refresh(j.result && j.result.name);
  }
  if (j.kind === "heads_contrast") {                                     // ヘッドの対照分析: overlay の選択肢と、開いているヘッドの Contrast
    headsCache.clear();
    if (headPanel && state.headFocus) { headPanel.sums.clear(); headPanel.open(state.headFocus); }
  }
  if (j.kind === "heads_causal" || j.kind === "heads_allocate") {        // 因果スクリーニング・強さの配分(CHANGE-06 G)
    causalCache.clear();
    if (headPanel && state.headFocus) { headPanel.causalSums.clear(); headPanel.open(state.headFocus); }
  }
  if ((j.kind === "direction" || j.kind === "direction_key_pipeline" || j.kind === "fish_direction" || j.kind === "fish_pipeline" || j.kind === "fish_heads") && directionView) directionView.refresh();   // 一括も方向を作る(nw heads も方向 <名前>_dir を書く)
  if ((j.kind === "direction_key" || j.kind === "direction_key_pipeline" || j.kind === "fish_keys" || j.kind === "fish_pipeline" || j.kind === "fish_heads") && recipePanel) recipePanel.render();   // 鍵・方向の選択肢
  if ((j.kind === "experts_contrast" || j.kind === "experts_sweep" || j.kind === "stats_act") && expertPanel && state.expertFocus) {
    expertPanel.open(state.expertFocus);                                 // 専門家の対照分析・使用統計(CHANGE-05 G): 開いている専門家を取り直す
  }
  if (j.kind === "embed" && embedView) { embedView.setRuns(state.model.runs); if (embedView.run === j.params.run) embedView.load(j.params.run); }
  const f = state.overlay.field;
  if (f !== "none" && !f.startsWith("search:") && !f.startsWith("fires:")) applyOverlay(f);
  if (L !== undefined && rank.layer === L) showLayerInList(L);
}

function startJob(kind, params) {
  jobsBar.start(kind, params).catch((e) => { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); });
}

let recipeRedraw = false;
function recipeChanged(r) {
  const moeN = r.moe().filter((u) => u.kind === "expert_neuron").map((u) => ({      // MoE のニューロンは通し番号の位置に(gain は k − 1 を dose に)
    layer: u.layer, neuron: u.expert * state.arch.layers[u.layer].n_ff + u.neuron, dose: u.mode === "gain" ? u.k - 1 : u.dose,
    label: `L${u.layer} E${u.expert} N${u.neuron} ${u.mode === "gain" ? `×${+(+u.k).toFixed(2)}` : `${u.dose >= 0 ? "+" : "−"}${+Math.abs(u.dose).toFixed(2)}`}` }));
  state.map.setMarks([...r.neurons().map((u) => ({ layer: u.layer, neuron: u.neuron, dose: u.dose })), ...moeN]);   // 方向のユニットは印なし
  state.map.setHeadMarks([...r.heads().map((u) => ({ layer: u.layer, head: u.head, k: u.k })),          // ヘッドは板の上辺の刻みに
    ...r.projHeads().map((u) => ({ layer: u.layer, head: u.head, k: 1, cls: u.s > 0 ? "minus" : u.s < 0 ? "plus" : "zero",   // 射影(CHANGE-06)
                               label: `L${u.layer} H${u.head} s${+(+u.s).toFixed(2)}${u.direction ? ` @${u.direction}` : ""}` }))]);
  updateTileFrames();                                                                                 // 専門家全体はタイルの枠に
  if (directionView && directionView.pipe) directionView.pipe.refreshMarks();                         // CHiPS の候補の「レシピにある」の印(v0.10.1)
  const n = r.units.length + (r.ablate ? 1 : 0);
  $("#recipe-count").textContent = n ? String(n) : "";
  $("#recipe-count").title = t("{n} ユニット", { n });
  // レシピのパネルは常に見えているので、ほかの所(エージェント・別の画面)から変わったときも描き直す。
  // パネルの中で入力中(スライダー・数の欄など)のときは、その部品が自分で描き直すので触らない
  if (recipePanel && !recipeRedraw) {
    const seen = recipePanel.renders;
    recipeRedraw = true;
    queueMicrotask(() => {
      recipeRedraw = false;
      if (recipePanel.renders === seen && !$("#recipe-list").contains(document.activeElement)) recipePanel.render();
    });
  }
  legend();
}

// マップの層正面ビューが変わったとき(ラベルのクリック・選択欄・ジャンプのどれから来ても)に呼ばれる
function onLayerChanged(L) {
  if (L !== null) {
    $("#layer-select").value = String(L);
    if (L !== state.layer || rank.layer !== L) showLayerInList(L);
  }
  $("#legend").classList.toggle("compact", L !== null);     // 正面ビューでは凡例を色の見本だけに(シートを隠さないように)
  updateStatus();
}

// --- views -----------------------------------------------------------------------------------------------
// 上の帯の画面 → direction ビューの中の画面(方向・CHiPS・鍵・FiSH・強さの候補は、同じ direction ビューの中身を入れ替えて出す)
const DV_MODE = { direction: "dir", chips: "pipe", keys: "key", fish: "fish", cand: "cand" };
const DV_VIEW = Object.fromEntries(Object.entries(DV_MODE).map(([v, m]) => [m, v]));

function markView(v) {
  state.view = v;
  for (const x of $$("#views button[data-view]")) {
    const on = x.dataset.view === v;
    x.classList.toggle("on", on);
    if (on) x.setAttribute("aria-current", "true"); else x.removeAttribute("aria-current");
  }
}

async function setView(v) {
  markView(v);
  const ph = $("#view-placeholder"), lv = $("#layers-view"), ev = $("#embed-view"), xv = $("#eval-view"), wv = $("#writers-view"), dv = $("#direction-view");
  const dm = DV_MODE[v];
  $("#map-wrap").classList.toggle("not-map", v !== "map");
  if (state.map) state.map.setActive(v === "map");
  ph.classList.add("hidden");
  lv.classList.toggle("hidden", v !== "layers");
  ev.classList.toggle("hidden", v !== "embed");
  xv.classList.toggle("hidden", v !== "eval");
  wv.classList.toggle("hidden", v !== "writers");
  $("#geometry-view").classList.toggle("hidden", v !== "geometry");
  dv.classList.toggle("hidden", !dm);
  if (dm) {                                                                // 方向・CHiPS・鍵・FiSH・強さの候補
    if (!state.model) { dv.innerHTML = `<p class="muted view-empty">${t("合成の構造には direction ビューのデータがありません")}</p>`; return; }
    if (!directionView) {
      directionView = new DirectionView(dv, {
        onChanged: async () => { await refreshModel(); fillColorSelect(); },   // 基準層を記録・上書きした
        onModeChanged: (m) => { if (DV_MODE[state.view] && DV_VIEW[m] && state.view !== DV_VIEW[m]) markView(DV_VIEW[m]); },   // 中から画面が替わった(結果の「方向を見る」など)
        pipeline: {                                                       // CHiPS: JSON から方向とヘッドを作る(head_pipeline のジョブ)
          onRun: (kind, params) => jobsBar.start(kind, params),
          onOpenHead: (u) => openHead(u),
          onOpenNeuron: ({ layer, n }) => openNeuron({ layer, n }),       // 部品の表のニューロン → NEURON パネル
          onLoadProj: (name, specs, dir, lora) => replaceRecipe(name, () => state.recipe.loadProj(name, specs, dir, lora)),
          onChatProj: async (name, specs, dir, lora) => {                       // レシピを置き換えて 3 列チャット(Inkling 2 は応答を読んで決める)
            const ok = await replaceRecipe(name, () => state.recipe.loadProj(name, specs, dir, lora));
            if (ok !== false) { await chat.setSingle(false); startRecipeChat(); }
          },
          onEval: (params, label) => sendToEval(params, label),           // 評価へ送る(評価の画面で確かめてから始める)
          onOverlay: (field) => { setView("map"); applyOverlay(field); },
          isLoop: () => !!(state.arch && state.arch.loop),               // 同じ層を 2 回実行するモデル(ループの中の部品の方向の欄)
          inkling: () => (state.arch && state.arch.inkling) || null,     // Inkling 2(答えの前に思考を書く。位置の選択・部品の名前)
          thinkInfo: () => (state.model && state.model.meta.thinking) || null,   // <think> の形のモデル: 「思考あり」の欄
          effortChoices: () => (state.model && state.model.meta.reasoning_effort_choices) || null,
          writesBlocked: () => writesBlocked(state.arch),               // 書き込みの量での順位づけを実行しないモデル(既定は止めて選ぶ流れ)
          // 候補を 1 個ずつレシピに足す(v0.10.1): 同じ部品・同じ方向の行があるか、別の方向で入っているか
          recipeHas: (q) => {
            const u = state.recipe.findUnit(q);
            return { in: u || null, other: state.recipe.partRows(q).filter((x) => x !== u).map((x) => x.direction || state.recipe.defaultDirection || "—") };
          },
          onAddUnit: (q) => { const r = state.recipe.addUnit(q); if (r !== "exists") recipeTouched(true); return r; },
          onRemoveUnit: (q) => { if (state.recipe.removeUnit(q)) recipeTouched(false); },
          onAddUnits: (qs) => { const x = state.recipe.addUnits(qs); if (x.added) recipeTouched(true); return x; },
        },
        candidates: {                                                     // 強さの候補(heads_candidates)の候補を使う
          onLoadCandidate: (c) => loadCandidate(c),
          onChatCandidate: async (c) => { const note = await loadCandidate(c); if (note === false) return false; await chat.setSingle(true); startRecipeChat(); return note; },
        },
        keyed: {                                                          // 鍵つきの書き込みの鍵: 作成と key-check のジョブ
          onRun: (kind, params) => jobsBar.start(kind, params),
          onAddKeyed: (u) => { state.recipe.addKeyed(u); recipeTouched(true); },
          directions: () => (state.model ? (state.model.direction_sets || []).map((x) => x.name) : []),
          nLayer: state.arch.n_layer,
          moeLayers: state.arch.layers.map((li, L) => (String(li.ffn || "").startsWith("moe") ? L : null)).filter((L) => L !== null),   // 専門家を選ぶ材料
        },
        fish: {                                                           // FiSH(計算で作るニューロン)を最初から最後まで
          onRun: (kind, params) => jobsBar.start(kind, params),
          onAddNw: (rows) => { state.recipe.addNw(rows); recipeTouched(true); },
          nLayer: state.arch.n_layer,
        },
      });
      state.directionView = directionView;                               // 自動テスト用
      directionView.setMode(dm);
      await directionView.refresh();
      const lr = state.lastResult;                                       // 画面を開く前に終わった一括・候補は、その画面で開く
      if (lr && (lr.kind === "head_pipeline" || lr.kind === "heads_refine") && dm === "pipe") directionView.pipe.open(lr.name);
      else if (lr && lr.kind === "heads_candidates" && dm === "cand") directionView.openCandidates(lr.name);
      return;
    }
    directionView.setMode(dm);
    await directionView.refresh();
    return;
  }
  if (v === "geometry") {                                                  // 層の幾何(gne heads geometry)
    const gv = $("#geometry-view");
    if (!state.model) { gv.innerHTML = `<p class="muted view-empty">${t("合成の構造には層の幾何の材料がありません")}</p>`; return; }
    if (!geometryView) {
      geometryView = new GeometryView(gv, { onRun: (kind, p) => jobsBar.start(kind, p) });   // 質問ごとの更新を作る(heads_writes)
      state.geometryView = geometryView;                                 // 自動テスト用
    }
    await geometryView.refresh();
    return;
  }
  if (v === "writers") {                                                   // 書き手の強さ(gne writers)
    if (!state.model) { wv.innerHTML = `<p class="muted view-empty">${t("合成の構造には writers がありません")}</p>`; return; }
    if (!writersView) {
      writersView = new WritersView(wv, {
        onRun: (p) => startJob("writers", p),
        onOpen: (u) => { setView("map"); openNeuron(u); },
        onOverlay: async (name) => { await refreshModel(); fillColorSelect(); setView("map"); $("#color-select").value = `writers:${name}`; applyOverlay(`writers:${name}`); },
      });
      state.writersView = writersView;                                   // 自動テスト用
    }
    await writersView.refresh();
    return;
  }
  if (v === "eval") {
    if (!state.model) { xv.innerHTML = `<p class="muted view-empty">${t("合成の構造には eval がありません")}</p>`; return; }
    if (!evalView) {
      evalView = new EvalView(xv, { recipe: state.recipe, inkling: () => !!(state.arch && state.arch.inkling),   // Inkling 2: 思考の後の回答で測る
                                    thinkInfo: () => (state.model && state.model.meta.thinking) || null,           // <think> の形: 「思考あり」の欄
                                    onRun: (p) => jobsBar.start("eval", p).catch((e) => { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return null; }), onRunJob: (kind, params) => jobsBar.start(kind, params),          // 組・方式のレシピを読み込む
                                    onLoadProj: (name, specs, dir, lora) => replaceRecipe(name, () => state.recipe.loadProj(name, specs, dir, lora)),
                                    onLoadRecipe: async (rd, { scale = 1 } = {}) => {
                                      const us = (rd.units || []).map((u) => (u.mode === "proj" && !u.direction ? { ...u, direction: rd.default_direction } : u));
                                      // scale: 評価の倍率をユニットの強さに掛け込んで読み込む(チャットの「この強さをレシピに反映」と同じ式)
                                      return replaceRecipe(rd.name || "", () => {
                                        state.recipe.load(rd.name || "", us, rd.ablate, rd.sampling, rd.direction_layer,
                                                          { default_direction: rd.default_direction, default_key: rd.default_key,
                                                            loop_edits: rd.loop_edits,       // keyed の既定・2 回実行するモデルの当て方
                                                            proj_correction: rd.proj_correction || "unrecorded",   // 射影の補正の記録(v0.9.0)
                                                            proj_lora: rd.proj_lora, proj_lora_scale: rd.proj_lora_scale });
                                        if (scale !== 1) state.recipe.applyScale(scale);
                                      });
                                    } });
      state.evalView = evalView;                                         // 自動テスト用
    }
    await evalView.refresh();
    return;
  }
  if (v === "embed") {
    if (!state.model) { ev.innerHTML = `<p class="muted view-empty">${t("合成の構造には rollout がありません")}</p>`; return; }
    if (!embedView) {
      embedView = new EmbedView(ev, {
        onOpen: (u) => { openNeuron(u, { focus: false }); embedView.draw(); },
        onCompute: (run) => startJob("embed", { run }),
        getFocus: () => state.focus,
        onChange: () => updateStatus(),
      });
      state.embedView = embedView;                                       // 自動テスト用
    }
    await refreshModel();
    embedView.setRuns(state.model.runs);
    embedView.load(embedView.run);
    return;
  }
  if (v === "layers") {
    if (!state.model) { lv.innerHTML = `<p class="muted view-empty">${t("合成の構造には layers ビューのデータがありません")}</p>`; return; }
    if (state.arch && state.arch.inkling) {             // Inkling 2: 残差が 1 本でないので層ごとの逆引きはない(サーバーも断る)
      lv.innerHTML = `<p class="muted view-empty">${t("Inkling 2 では layers ビュー(層ごとの逆引きの cos)はありません。残差が 1 本の流れではないためです(docs/inkling2.md)")}</p>`;
      return;
    }
    if (!layersView) layersView = new LayersView(lv, { onPick: (L) => { setView("map"); state.map.frontView(L); } });
    state.note = t("layers ビューを読み込み中(初回は逆引きの cos を全層で計算)");
    updateStatus();
    try { layersView.set(await getJSON("/api/profile"), state.arch); }
    catch (e) { state.note = `${t("エラー")}: ${e.message}`; updateStatus(); return; }
    state.note = "";
    updateStatus();
  }
}

// ほかの画面の「評価へ送る」: 評価の画面に移り、送られたレシピと設定を欄に入れる(始めるのは評価の画面で)
async function sendToEval(params, label) {
  await setView("eval");
  if (evalView) evalView.send({ ...params, label });
}

// "L14 N8949" / "14:8949" / MoE は "L10 E93 N252"、専門家は "L10 E93"(くわしく見る) / ヘッドは "L21 H7"・"21:H7"
function parseJump(text) {
  const h = text.trim().match(/^L?(\d+)\s*[\s:/,]\s*H(\d+)$/i);
  if (h) return { layer: +h[1], head: +h[2] };
  const x = text.trim().match(/^L?(\d+)\s*[\s:/,]\s*E(\d+)$/i);
  if (x) return { layer: +x[1], expert: +x[2], neuron: null };
  const m = text.trim().match(/^L?(\d+)\s*[\s:/,]\s*(?:E(\d+)\s*[\s:/,]\s*)?N?(\d+)$/i);
  if (!m) return null;
  return { layer: +m[1], expert: m[2] !== undefined ? +m[2] : null, neuron: +m[3] };
}

function wireHeader() {
  const sel = $("#layer-select");
  sel.innerHTML = state.arch.layers.map((li) => `<option value="${li.index}">${describeLayer(li.index)}</option>`).join("");
  sel.addEventListener("change", () => state.map.frontView(+sel.value));
  const jump = $("#jump");
  jump.placeholder = isMoE() ? "L10 E0 N0" : "L14 N8949";
  jump.addEventListener("keydown", (ev) => {
    if (!plainEnter(ev)) return;                                         // 変換を確定する Enter では飛ばない
    const j = parseJump(ev.target.value);
    if (j && j.head !== undefined) {                                     // ヘッドは HEAD パネルで(視点は動かさない)
      const ok = !!state.model && openHead({ layer: j.layer, head: j.head });
      ev.target.classList.toggle("bad", !ok);
      return;
    }
    if (j && j.neuron === null) {                                        // 専門家は EXPERT パネルで(視点は動かさない)
      const ok = !!state.model && openExpert({ layer: j.layer, expert: j.expert });
      ev.target.classList.toggle("bad", !ok);
      return;
    }
    const li = j && state.arch.layers[j.layer];
    const moe = li && li.ffn.startsWith("moe");
    const ok = li && (moe ? j.expert !== null && j.expert < li.n_expert && j.neuron < li.n_ff : j.expert === null && j.neuron < li.n_ff);
    ev.target.classList.toggle("bad", !ok);
    if (!ok) return;
    if (moe && state.model) openNeuron({ layer: j.layer, n: j.expert * li.n_ff + j.neuron });   // 通し番号で NEURON パネル
    else if (moe) {
      state.map.focusNeuron(j.layer, j.expert * li.n_ff + j.neuron);
      history.replaceState(null, "", `#L${j.layer}/E${j.expert}/N${j.neuron}`);
    } else if (state.model) openNeuron({ layer: j.layer, n: j.neuron });
    else state.map.focusNeuron(j.layer, j.neuron);
  });
  $("#reset-view").addEventListener("click", () => { if (state.view !== "map") setView("map"); state.map.resetView(); });
  for (const b of $$("#views button[data-view]")) b.addEventListener("click", () => setView(b.dataset.view));
  // 地図の上の「この層で計算」: 層の番号の右クリックと同じメニューを、いまの層(正面の層、無ければ層の選択欄)で出す
  $("#map-compute").addEventListener("click", (ev) => {
    if (!state.model) return;
    const L = state.map.front !== null ? state.map.front : +$("#layer-select").value || 0;
    const r = ev.currentTarget.getBoundingClientRect();
    computeMenu({ clientX: r.left - 14, clientY: r.bottom - 6 }, L, state.arch.layers[L], state.model.coverage[L], { onStart: startJob, arch: state.arch, model: state.model });
  });
  for (const b of $$("#detail-kinds button")) b.addEventListener("click", () => expandRight(b.dataset.kind));
  for (const tg of $$(".panel .toggle[data-target]")) {
    tg.addEventListener("click", () => {
      const id = tg.dataset.target;
      if ($(`#${id}`).classList.contains("collapsed")) expand(id);
      else { $(`#${id}`).classList.add("collapsed"); state.map.resize(); }
    });
  }
  $("#detail-wide").addEventListener("click", () => {
    const w = $("#detail").classList.toggle("wide");
    $("#detail-wide").textContent = t(w ? "⇔ 戻す" : "⇔ 広げる");
    if (w) makeRoom(["list", "recipe"]);                                  // 3 列チャットなど。レシピのスライダーは残したいので LIST から
    state.map.resize();
    if (state.detailKind === "head" && headPanel && headPanel.res && headPanel.tab === "pattern") headPanel.drawOut();   // ヒートマップを新しい幅で描き直す
  });
  $("#recipe-wide").addEventListener("click", () => {
    const w = $("#recipe").classList.toggle("wide");
    $("#recipe-wide").textContent = t(w ? "⇔ 戻す" : "⇔ 広げる");
    if (w) makeRoom(["list", "detail"]);                                  // 広げたレシピを読めるように、狭ければほかをたたむ
    state.map.resize();
  });
  for (const b of document.querySelectorAll("#list-tabs button[data-tab]")) b.addEventListener("click", () => listTab(b.dataset.tab));
  $("#color-select").addEventListener("change", (ev) => { if (ev.target.value !== state.overlay.field) applyOverlay(ev.target.value); });
  $("#layout-select").addEventListener("change", (ev) => applyLayout(ev.target.value));
  $("#web-toggle").addEventListener("click", () => {                  // 線: 直接 → web → なし → 直接
    state.linkMode = { direct: "web", web: "off", off: "direct" }[state.linkMode];
    state.web = state.linkMode === "web";
    const b = $("#web-toggle");
    linkLabel();
    b.classList.toggle("on", state.linkMode === "web");
    showLinks();
  });
  $("#cos-thr").addEventListener("input", (ev) => {
    state.overlay.threshold = +ev.target.value;
    const wr = state.overlay.field.startsWith("writers:");
    $("#cos-thr-val").textContent = `${wr ? t("|寄与|") : "|cos|"} ≥ ${state.overlay.threshold.toFixed(wr ? 4 : 3)}`;
    recolor();
  });
  $("#search-q").addEventListener("keydown", (ev) => { if (plainEnter(ev)) runSearch(); if (plainEscape(ev)) { ev.target.value = ""; closeSearch(); } });
  if (!state.model) { $("#search").classList.add("hidden"); $("#color-select").disabled = true; $("#recipe").classList.add("hidden"); }
  else $("#map-compute").classList.remove("hidden");
}

// サーバを立ち上げた後で gne のコードが更新されていれば、画面の上に立ち上げ直しを勧める帯を出す(画面のファイルは新しく、
// サーバの Python は古いので、新しいボタンが動かないことがある)
async function checkStale() {
  let s;
  try { s = await getJSON("/api/stale"); } catch { return; }      // 古いサーバにはこの API が無い(404)
  if (!s || !s.stale || document.querySelector("#stale-banner")) return;
  const el = document.createElement("div");
  el.id = "stale-banner";
  el.innerHTML = `<span>${t("サーバを立ち上げた後で gne のコードが更新されています。新しい機能(ボタン)を使うには、サーバを立ち上げ直してください(ターミナルで Ctrl+C → gne serve …)。")}</span>
    <button class="small quiet" title="${t("この帯を閉じる")}">×</button>`;
  el.querySelector("button").addEventListener("click", () => el.remove());
  document.body.prepend(el);
}

async function main() {
  translateDOM();                                                        // index.html の文言を今の言語に
  linkLabel();
  for (const b of document.querySelectorAll("#lang button")) {         // 右上の JP / EN
    b.classList.toggle("on", b.dataset.lang === LANG);
    b.addEventListener("click", () => { if (b.dataset.lang !== LANG) setLang(b.dataset.lang); });
  }
  const synthetic = params.get("synthetic");
  if (synthetic) {
    state.arch = syntheticArch(synthetic);
  } else {
    state.model = await getJSON("/api/model");
    state.arch = state.model.arch;
    document.body.dataset.cvec = state.model.meta.cvec_supported === false ? "off" : "on";
    document.body.dataset.split = state.model.meta.is_split ? "1" : "0";
    await refreshExperts();
    checkStale();
  }
  document.title = `gne · ${state.model ? state.model.meta.name : state.arch.arch}`;
  const t0 = performance.now();
  state.map = new LayerMap($("#map"), state.arch, {
    onHover: showTooltip,
    onClick: (h) => {
      if (h.head !== undefined) {                                        // 板の上辺の刻み = ヘッド
        if (state.model) openHead({ layer: h.layer, head: h.head }); else $("#jump").value = `L${h.layer} H${h.head}`;
        return;
      }
      if (h.shared || !state.model) {                                     // shared expert のニューロン(と合成の構造)は jump の欄に住所だけ
        $("#jump").value = h.expert !== undefined ? `L${h.layer} E${h.expert} N${h.neuron}` : h.shared ? `L${h.layer} S N${h.neuron}` : `L${h.layer} N${h.neuron}`;
        return;
      }
      if (h.coarse) { openExpert({ layer: h.layer, expert: h.expert }); return; }   // 点が専門家のとき
      if (h.expert !== undefined) { openNeuron({ layer: h.layer, n: h.cell }, { focus: false }); return; }   // MoE は通し番号で
      openNeuron({ layer: h.layer, n: h.neuron }, { focus: false });
    },
    onLayer: onLayerChanged,
    onOpen: (u) => openNeuron(u),
    onContext: (L, ev) => {
      if (state.model) computeMenu(ev, L, state.arch.layers[L], state.model.coverage[L], { onStart: startJob, arch: state.arch, model: state.model });
    },
    overlay: $("#overlay"),
    forceCoarse: params.get("coarse") === "1",
  });
  state.initMs = performance.now() - t0;
  $("#legend").addEventListener("click", (ev) => {                       // 広げた専門家を閉じて、専門家の格子に戻す
    if (ev.target.id === "inkling-chat") { startPlainChat(); return; }   // Inkling 2: 会話を開く
    if (ev.target.id !== "detail-back") return;
    state.map.setExpertDetail(null);
    if (state.overlay.values.has(state.map.front)) recolor();
    legend();
  });
  rank = new RankList($("#rank"), { onOpen: (u) => openNeuron(u) });
  searchList = new SearchList($("#search-list"), { onOpen: (u) => openNeuron(u), onClose: () => { $("#search-q").value = ""; closeSearch(); } });
  if (state.model) {
    state.recipe = new Recipe(state.model.meta.model_id, recipeChanged);
    chat = new ChatPanel({ recipe: state.recipe, onAdded: () => recipeTouched(true),
                           // Inkling 2: レシピのチャット(レシピのタブの「会話する」)のときだけレシピを当て、ほかは無介入の 1 列で話す
                           plain: () => !!(state.arch && state.arch.inkling) && !(chat && chat.target === "recipe"),
                           reasoningFirst: () => !!(state.arch && state.arch.inkling),  // 答えの前に思考を書く(応答の長さの既定を長く)
                           effortChoices: () => (state.model && state.model.meta.reasoning_effort_choices !== undefined
                             ? state.model.meta.reasoning_effort_choices : null),            // 思考の量(テンプレートが使うときだけ)
                           thinkInfo: () => (state.model && state.model.meta.thinking) || null });   // <think> の形のモデルの思考の切り替え
    state.chat = chat;                                                   // 自動テスト用
    recipePanel = new RecipePanel($("#recipe-list"), state.recipe, {
      onOpen: (u) => openNeuron(u),
      onChat: () => startRecipeChat(),
      onOpenExpert: (u) => openExpert(u),
      nFF: (L) => state.arch.layers[L].n_ff,
      unitWords: (L, n) => { const us = unitsCache.peek(L); const u = us && us.byN.get(n); return u ? u.words.slice(0, 3).join(" · ") : ""; },
      directions: () => (state.model ? state.model.directions : []),
      projDirections: () => (state.model ? (state.model.direction_sets || []).map((x) => x.name) : []),
      onOpenHead: (u) => openHead(u),
      headKind: (L) => mixerLabel(state.arch.layers[L]),
      onRunJob: (kind, params) => jobsBar.start(kind, params),          // LoRA・焼き込み(headproj_export)
      keys: () => (state.model ? state.model.keys || [] : []),           // 鍵つきの書き込みの鍵
      nLayer: state.arch.n_layer,
      onAdded: () => recipeTouched(true),
      onReplaced: () => showRecipe("units"),
      doseSpread: () => (state.model ? state.model.dose_spread : null),
      postNorm: () => !!(state.arch && (state.arch.layers || []).some((li) => (li.post_norm_mixer && li.post_norm_mixer !== "?")
                                                                         || (li.post_norm_ffn && li.post_norm_ffn !== "?"))),
      inkling: () => (state.arch && state.arch.inkling) || null,         // Inkling 2: 部品の名前に回(×3)を出す
      hadamard: () => !!(state.model && state.model.hadamard),          // prism.hadamard(Ternary-Bonsai 2.5): 元の大きさのままの焼き込み
    });
    headPanel = new HeadPanel($("#head-body"), {
      onRecipe: (L, h, k) => {
        const cur = state.recipe.hasHead(L, h), off = !!(cur && cur.k === k);
        if (off) state.recipe.removeHead(L, h); else state.recipe.addHead(L, h, k);   // 同じ倍率でもう一度押すと外す
        recipeTouched(!off);
      },
      inRecipe: (L, h) => { const u = state.recipe.hasHead(L, h); return u ? u.k : null; },
      onProj: (L, h, dir) => {                                           // 射影 s1。もう一度押すと外す
        const off = !!state.recipe.hasProj(L, h);
        if (off) state.recipe.removeProj(L, h); else state.recipe.addProj(L, h, 1, dir);
        recipeTouched(!off);
      },
      inProj: (L, h) => state.recipe.hasProj(L, h) || null,
      onLoadProj: (name, specs, dir, lora) => replaceRecipe(name, () => state.recipe.loadProj(name, specs, dir, lora)),   // 強さの配分の組でレシピを置き換える
      projDirections: () => (state.model ? (state.model.direction_sets || []).map((x) => x.name) : []),
      causalList: () => (state.model ? state.model.causal || [] : []),
      onNamed: (names) => { state.model.names = names; },
      onOverlay: (field) => { if (state.view !== "map") setView("map"); applyOverlay(field); },
      directions: () => (state.model ? state.model.directions : []),
      onGoto: (u) => openHead(u),
    });
    state.headPanel = headPanel;                                         // 自動テスト用
    firesPanel = new FiresPanel($("#fires-list"), {
      nLayer: state.arch.n_layer, onOpen: (u) => openNeuron(u), onField: applyFiresOverlay,
      onRouted: (m) => { state.firesRouted = m && m.size ? m : null; updateTileFrames(); legend(); rehover(); },
    });
    if (isMoE()) {                                                       // EXPERT パネル(CHANGE-05 G)は MoE のモデルだけ
      expertPanel = new ExpertPanel($("#expert-body"), {
        onRecipe: (q, v) => { state.recipe.setMoe(q, v); recipeTouched(v !== null); },
        inRecipe: (q) => { const u = state.recipe.findMoe(q); return u ? (q.mode === "gain" ? u.k : u.dose) : null; },
        recipeSize: () => state.recipe.units.length + (state.recipe.ablate ? 1 : 0),
        hasBias: (L) => !!(moeLayer(L) && moeLayer(L).has_router_bias),
        onNeuron: (u) => openNeuron(u),
        onOverlay: (field) => { if (state.view !== "map") setView("map"); applyOverlay(field); },
        onChat: (where) => startRecipeChat(where),
      });
      state.expertPanel = expertPanel;                                   // 自動テスト用
      $("#detail-kinds button[data-kind=expert]").classList.remove("hidden");
    }
    jobsBar = new JobsBar($("#jobs-bar"), { onFinished: onJobFinished });
    $("#agent-btn").classList.remove("hidden");
    agent = new AgentLink({
      button: $("#agent-btn"), pop: $("#agent-pop"),
      onState: (s, ev) => {
        state.map.setAgent(s);
        legend();
        // 知らせはエージェントの新しい操作で必ず上書きする。開いたときに届く「今の状態」は知らせにしない
        if (ev) state.flash = { text: agent.lastText(), until: Date.now() + 10000 };
        updateStatus();
        const f = state.focus, nt = f ? agent.noteOf(f.layer, f.n) : null;   // 開いているニューロンの注釈が変わったら描き直す
        if (f && nt !== state.shownNote) { state.shownNote = nt; neuron.render(); }
      },
      onOpen: (u) => { if (state.view !== "map") setView("map"); openNeuron(u); },
    });
    state.agent = agent;
    jobsBar.load();
    recipeChanged(state.recipe);
    recipePanel.refreshSaved();
  }
  // MoE の層のニューロン(通し番号 n)のレシピの単位: L:Ee:Nn の add(方向押し)か gain
  const moeQ = (L, n, mode) => { const x = moeAddr(L, n); return x ? { layer: L, kind: "expert_neuron", expert: x.expert, neuron: x.neuron, mode } : null; };
  neuron = new NeuronPanel($("#neuron-body"), {
    onRecipe: (L, n, sign) => {
      const q = moeQ(L, n, "add");
      const cur = q ? state.recipe.findMoe(q) : state.recipe.has(L, n);
      const off = !!(cur && Math.sign(cur.dose) === sign);
      if (q) state.recipe.setMoe(q, off ? null : sign * (cur ? Math.abs(cur.dose) : 1));
      else if (off) state.recipe.remove(state.recipe.units.indexOf(cur));   // もう一度押すと外す
      else state.recipe.add(L, n, sign * (cur ? Math.abs(cur.dose) : 1));
      recipeTouched(!off);
    },
    inRecipe: (L, n) => { const q = moeQ(L, n, "add"), u = state.recipe && (q ? state.recipe.findMoe(q) : state.recipe.has(L, n)); return u ? u.dose : null; },
    onGain: (L, n, k) => {                                               // MoE のニューロンの ×0 / ×2(同じ倍率でもう一度押すと外す)
      const q = moeQ(L, n, "gain");
      if (!q) return;
      const cur = state.recipe.findMoe(q), off = !!(cur && cur.k === k);
      state.recipe.setMoe(q, off ? null : k);
      recipeTouched(!off);
    },
    inGain: (L, n) => { const q = moeQ(L, n, "gain"), u = q && state.recipe && state.recipe.findMoe(q); return u ? u.k : null; },
    onOpenExpert: (u) => openExpert(u),
    isMoe: (L) => !!moeLayer(L),
    onChat: (el, d) => { chat.setNeuron(d.layer, d.neuron, d); chat.mount(el); },
    hasConnections: () => !!(state.model && state.model.connections),
    onGoto: (u) => openNeuron(u),
    agentNote: (L, n) => (agent ? agent.noteOf(L, n) : null),
    onEval: async (name) => { await setView("eval"); if (evalView) await evalView.refresh(name); },
    onNamed: (names) => {
      state.model.names = names;
      const f = state.overlay.field;
      if (f === "named") applyOverlay("named"); else if (state.overlay.values.size) recolor();
    },
  });
  wireHeader();
  fillColorSelect();
  legend();
  updateStatus();
  setInterval(updateStatus, 1000);
  state.ready = true;                     // 構造は描けた(ここまでが U0 の初期表示)

  if (!state.model) return;
  loadVocab(`${state.model.meta.model_id}:2`).then((v) => { state.vocab = v; rehover(); });   // hover の語(IndexedDB に置く)
  const first = state.model.coverage.find((c) => c.sweep_runs.length);
  const m = location.hash.match(/^#L(\d+)(?:\/E(\d+))?\/N(\d+)/), mh = location.hash.match(/^#L(\d+)\/H(\d+)/);
  const mx = location.hash.match(/^#L(\d+)\/E(\d+)$/);
  if (mh) {
    if (first) expand("list");
    showLayerInList(+mh[1]);
    openHead({ layer: +mh[1], head: +mh[2] });
  } else if (mx) {
    if (first) expand("list");
    showLayerInList(+mx[1]);
    openExpert({ layer: +mx[1], expert: +mx[2] });
  } else if (m) {
    const li = state.arch.layers[+m[1]];
    if (li && li.ffn.startsWith("moe")) openNeuron({ layer: +m[1], n: +(m[2] || 0) * li.n_ff + +m[3] });
    else if (li) openNeuron({ layer: +m[1], n: +m[3] });
  } else {
    if (first) expand("list");
    showLayerInList(first ? first.layer : 0);
  }
  await applyOverlay(params.get("color") || (first ? "sweep" : "none"));
  state.overlayReady = true;
}

main().catch((e) => { $("#status").textContent = `${t("エラー")}: ${e.message}`; console.error(e); state.error = String(e); });
