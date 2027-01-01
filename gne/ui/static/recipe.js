// レシピ(右のパネル。タブは 中身・試す・書き出す)。ユニットの追加・強さのスライダー・保存と読み込み・cvec の書き出し。
// どの画面からも「レシピに足す」(1 つ足す)か「レシピを置き換える」(いまのレシピを入れ替える。空でなければ確かめる)のどちらか。
// ablate(方向の射影消去、本体設計 §6.17)の行: 方向・層の範囲・倍率。3 列チャットでは − の列で倍率を反転する。
// ヘッドの gain(CHANGE-04 D・G、L:Hh:xk): 行の倍率 k は 1 が無介入。全体に掛ける倍率 s では 1 + (k − 1)·s(eval の倍率列と同じ)。
// MoE(CHANGE-05 G): 専門家のニューロン L:Ee:Nn(add = 書き込み方向の押し、gain = 選ばれたときだけ効く)、専門家全体の gain L:Ee:xk、
// ルーターのバイアス L:Ee:route:delta(s 倍)、shared expert のニューロン L:S:Nn。
// ヘッドの方向成分の射影(CHANGE-06 G、L:Hh:sS@NAME): 行の強さ s(1 で方向成分を消す、2 で反転、0 で無介入)と方向。
// 全体に掛ける倍率でも s をそのまま倍にする(− の列は s が負 = その方向へ強める)。層ごとに、同じ方向なら LoRA は階数 1。
// 鍵つきの書き込み(CHANGE-07 G、L:ffn:keyed:aα@方向#鍵): 書き込み先(ffn・attn・S・Ee)・α(全体の倍率でそのまま倍)・方向・鍵。
// 方向・鍵を省いた行はレシピの既定(default_direction・default_key)。3 列チャット・eval には既定を埋めた形で送り、保存では
// 省いたまま既定を添える。cvec には入らない(LoRA・焼き込みは headproj_export のジョブ、焼き込みの既定は F16)。
// 編集中のレシピはこのブラウザの localStorage に下書きとして置く(使えなければ置かない)。
import { getJSON, postJSON } from "./api.js";
import { LANG, t } from "./i18n.js";
import { targetKind } from "./keys.js";
import { esc } from "./panels.js";
import { wireTabs, noteHTML, askConfirm, layersInput, useContrastList } from "./ui.js";

const fmt = (x, d = 2) => (x === null || x === undefined || !Number.isFinite(+x) ? "—" : (+x).toFixed(d));
const signed = (x, d = 2) => `${x >= 0 ? "+" : "−"}${fmt(Math.abs(x), d)}`;
const isDir = (u) => u.kind === "direction";
// 方向成分の射影(ヘッド CHANGE-06、ニューロン v0.8.0、層の書き込み全体 attn・ffn v0.8.1)
const isProj = (u) => (u.kind === "head" || (u.kind || "neuron") === "neuron" || u.kind === "attn" || u.kind === "ffn"
  || u.kind === "expert_neuron") && u.mode === "proj";
const isProjE = (u) => isProj(u) && u.kind === "expert_neuron";   // 専門家のニューロンの射影(Inkling 2 だけ、L:Ee:Nn:sS@NAME)
const isProjN = (u) => isProj(u) && ((u.kind || "neuron") === "neuron" || u.kind === "expert_neuron");   // ニューロンの方向成分の射影(ffn_down の列)
const isProjW = (u) => isProj(u) && (u.kind === "attn" || u.kind === "ffn");   // 層の書き込み全体の射影(attn_output・ssm_out / ffn_down の全体)
const isHead = (u) => u.kind === "head" && !isProj(u);          // ヘッドの gain
const isNeuron = (u) => (u.kind || "neuron") === "neuron" && u.mode !== "nw" && u.mode !== "proj";
export const isKeyed = (u) => u.mode === "keyed";                // 鍵つきの書き込み(CHANGE-07)。kind は書き込み先(ffn・attn・shared・expert)
// 計算で作るニューロン(mode: nw、docs/fish.md)。ニューロンを計算した重みで上書きする。レシピの欄では表示・強さの変更・保存・
// LoRA の書き出しだけ(作るのは direction ビューの FiSH の画面か、CLI・MCP の gne nw …)。
// 後ろに付ける項目(この順。gne/steer.py の _NW_RE と同じ): !s(ゲートの倍率)・!cap(上限のしきい値)・!k4 / !kauto(量子化の
// 丸めへの倍率 kscale)・!rm / !rmbase(成分を取り除く形 remove = part / excess)・!take<鍵>(取り除く量を当てる鍵 take)。
// 強さを変えても保存しても、これらはそのまま残す(読み込み → 書き方で同じ文字に戻る)
export const isNw = (u) => u.mode === "nw";
const REMOVE_TAG = { part: "!rm", excess: "!rmbase" };
export const isNwMap = (u) => u.mode === "nw" && u.kind === "map";      // FiSH+: 写像のユニット(L:map:nw:aα@名前)
export function nwSpec(u, s = 1) {
  if (isNwMap(u)) {
    return `${u.layer}:map:nw:a${+scaleUnit(u, s).alpha.toFixed(4)}@${u.direction}${u.rank ? `!r${+u.rank}` : ""}${u.kscale ? `!k${u.kscale}` : ""}`;
  }
  return `${u.layer}:N${u.neuron}${u.pair !== null && u.pair !== undefined ? `+N${u.pair}` : ""}:nw:a${+scaleUnit(u, s).alpha.toFixed(4)}`
    + `${u.direction ? `@${u.direction}` : ""}${u.key ? `#${u.key}${u.key2 ? `&${u.key2}` : ""}` : ""}`
    + `${u.s !== null && u.s !== undefined ? `!s${+u.s}` : ""}${u.cap ? `!cap${u.cap}` : ""}`
    + `${u.kscale ? `!k${u.kscale}` : ""}${REMOVE_TAG[u.remove] || ""}${u.take ? `!take${u.take}` : ""}`;
}
// nw のユニットの書き方 → レシピの行(読めなければ null)。@-方向 は強さの符号に畳む(gne/steer.py の parse_unit と同じ)
const NW_RE = new RegExp("^(\\d+):N(\\d+)(?:\\+N(\\d+))?:nw:a([+-]?[\\d.]+(?:e[+-]?\\d+)?)(?:@(-?[\\w.][\\w.\\-]*))?"
  + "(?:#([\\w.][\\w.\\-]*(?:~\\d+)?)(?:&([\\w.][\\w.\\-]*(?:~\\d+)?))?)?"
  + "(?:!s([\\d.]+))?(?:!cap([\\d.]+-[\\d.]+))?(?:!k(auto|[\\d.]+))?(?:!(rmbase|rm))?(?:!take([\\w.][\\w.\\-]*))?$", "i");
const NW_MAP_RE = /^(\d+):map:nw:a([+-]?[\d.]+(?:e[+-]?\d+)?)@(-?[\w.][\w.\-]*)(?:!r(\d+))?(?:!k(auto|[\d.]+))?$/i;
export function parseNw(spec) {
  const mm = String(spec).trim().match(NW_MAP_RE);
  if (mm) {
    let dir = mm[3], alpha = +mm[2];
    while (dir.startsWith("-")) { dir = dir.slice(1); alpha = -alpha; }
    return nwRowOf({ layer: +mm[1], kind: "map", alpha, direction: dir, rank: mm[4] === undefined ? null : +mm[4],
                     kscale: mm[5] ? mm[5].toLowerCase() : null });
  }
  const m = String(spec).trim().match(NW_RE);
  if (!m) return null;
  let dir = m[5] || null, alpha = +m[4];
  while (dir && dir.startsWith("-")) { dir = dir.slice(1); alpha = -alpha; }
  return { layer: +m[1], neuron: +m[2], mode: "nw", alpha, direction: dir, key: m[6] || null, key2: m[7] || null,
           pair: m[3] === undefined ? null : +m[3], s: m[8] === undefined ? null : +m[8], cap: m[9] || null,
           kscale: m[10] ? m[10].toLowerCase() : null, remove: m[11] ? (m[11].toLowerCase() === "rm" ? "part" : "excess") : null,
           take: m[12] || null };
}
// レシピの行の形にそろえる(サーバの一覧・FiSH の行・書き方を読んだ行のどれからでも。無い項目は null)
const nwRowOf = (u) => (u.kind === "map"
  ? { layer: +u.layer, kind: "map", neuron: null, mode: "nw", alpha: +(u.alpha ?? u.k), direction: u.direction || null, key: null, key2: null,
      pair: null, s: null, cap: null, kscale: u.kscale ? String(u.kscale).toLowerCase() : null, remove: null, take: null, rank: u.rank ?? null }
  : nwNeuronRowOf(u));
const nwNeuronRowOf = (u) => ({ layer: +u.layer, neuron: +u.neuron, mode: "nw", alpha: +(u.alpha ?? u.k), direction: u.direction || null,
                          key: u.key || null, key2: u.key2 || null, pair: u.pair ?? null, s: u.s ?? null, cap: u.cap || null,
                          kscale: u.kscale ? String(u.kscale).toLowerCase() : null, remove: u.remove || null, take: u.take || null });
export const isMoe = (u) => !isKeyed(u) && u.mode !== "proj" && (u.kind === "expert_neuron" || u.kind === "expert" || u.kind === "shared");
const isGain = (u) => isHead(u) || u.mode === "gain";             // 倍率 k(1 が無介入)の行
const isRoute = (u) => u.mode === "route";
const isPush = (u) => isMoe(u) && (u.kind === "expert_neuron" || u.kind === "shared") && !isGain(u);   // MoE の add = 書き込み方向の押し
const moeKey = (u) => `${u.layer}:${u.kind}:${u.expert ?? ""}:${u.neuron ?? ""}:${u.mode || "add"}`;
// 方向のユニット(gne direction の方向、L:dir:NAME:dose)は dose が小さいので、スライダーを ±1・刻み 0.005 にする
// ルーターのバイアスに足す値(route)は ±4・刻み 0.1
const range = (u) => (isDir(u) ? { max: 1, step: 0.005, d: 3 } : isRoute(u) ? { max: 4, step: 0.1, d: 1 } : { max: 3, step: 0.05, d: 2 });
const GAIN = { min: -1, max: 3, step: 0.05 };          // ヘッドの倍率 k のスライダー(0 で消す、負で反転、1 で無介入)
const PROJ = { min: 0, max: 30, step: 0.1 };           // 射影の強さ s のスライダー(0 で無介入、1 で方向成分を消す)
const KEYED = { max: 3, step: 0.05 };                  // 鍵つきの書き込みの α のスライダー(±3。1 で観測した平均差をそのまま書く)
export const KEYED_KINDS = ["ffn", "attn", "shared", "expert"];
// 書き込み先の短い書き方(ユニットの文字列と同じ: ffn・attn・S・Ee)
const keyedWho = (u) => (u.kind === "shared" ? "S" : u.kind === "expert" ? `E${u.expert}` : u.kind);
const keyedTarget = (u) => (u.kind === "expert" ? `expert:${u.expert}` : u.kind);
// 並び: 層 → ニューロン・方向・専門家のニューロン → ヘッド → 専門家全体 → keyed、同じものは add → gain → route
const unitOrder = (u) => (isNw(u) ? [u.layer, 4, u.neuron ?? 0, 0]
  : isKeyed(u) ? [u.layer, 3, KEYED_KINDS.indexOf(u.kind) * 1e5 + (u.expert ?? 0), 0]
  : [u.layer, u.kind === "head" ? 1 : u.kind === "expert" ? 2 : 0,
     u.kind === "head" ? u.head : u.kind === "expert" ? u.expert : u.kind === "expert_neuron" ? 1e7 + u.expert * 1e5 + u.neuron
       : u.kind === "shared" ? 2e7 + u.neuron : u.neuron ?? -1, isProj(u) ? 3 : isRoute(u) ? 2 : isGain(u) ? 1 : 0]);

// スライダーは 0(中央)から値まで塗る。+ は黄、− は赤紫。中央に 0 の目盛り
function trackBG(v, max = 3) {
  const p = ((Math.max(-max, Math.min(max, v)) + max) / (2 * max)) * 100, c = v >= 0 ? "var(--plus)" : "var(--minus)", bg = "var(--line)";
  const [a, b] = v >= 0 ? [50, p] : [p, 50];
  return `linear-gradient(to right, transparent calc(50% - 1px), var(--text-4) calc(50% - 1px), var(--text-4) calc(50% + 1px), transparent calc(50% + 1px)),` +
         `linear-gradient(to right, ${bg} ${a}%, ${c} ${a}%, ${c} ${b}%, ${bg} ${b}%)`;
}

// ヘッドの倍率のスライダー: 無介入の 1 から値まで塗る。強める(k > 1)は黄、弱める・消す(k < 1)は赤紫。1 に目盛り
function gainBG(k) {
  const at = (x) => ((Math.max(GAIN.min, Math.min(GAIN.max, x)) - GAIN.min) / (GAIN.max - GAIN.min)) * 100;
  const one = at(1), p = at(k), c = k >= 1 ? "var(--plus)" : "var(--minus)", bg = "var(--line)";
  const [a, b] = k >= 1 ? [one, p] : [p, one];
  return `linear-gradient(to right, transparent calc(${one}% - 1px), var(--text-4) calc(${one}% - 1px), var(--text-4) calc(${one}% + 1px), transparent calc(${one}% + 1px)),` +
         `linear-gradient(to right, ${bg} ${a}%, ${c} ${a}%, ${c} ${b}%, ${bg} ${b}%)`;
}
const kLabel = (k) => `×${fmt(k, 2)}`;
// 射影の強さのスライダー: 0(無介入)から値まで赤紫(方向成分を引く)。1(消す)と 2(反転)に目盛り
function projBG(v) {
  const at = (x) => ((Math.max(PROJ.min, Math.min(PROJ.max, x)) - PROJ.min) / (PROJ.max - PROJ.min)) * 100;
  const p = at(v), tick = (x) => `transparent calc(${at(x)}% - 1px), var(--text-4) calc(${at(x)}% - 1px), var(--text-4) calc(${at(x)}% + 1px), transparent calc(${at(x)}% + 1px)`;
  return `linear-gradient(to right, ${tick(1)}), linear-gradient(to right, ${tick(2)}),` +
         `linear-gradient(to right, var(--minus) 0%, var(--minus) ${p}%, var(--line) ${p}%, var(--line) 100%)`;
}
const sLabel = (s) => `s${+(+s).toFixed(2)}`;
const aLabel = (a) => `a${a >= 0 ? "+" : "−"}${fmt(Math.abs(a), 2)}`;
// 射影のユニットの文字列(ヘッド L:Hh:sS@NAME、ニューロン L:Nn:sS@NAME、層全体 L:attn:sS@NAME・L:ffn:sS@NAME)→ ユニット。読めなければ null
const PROJ_RE = /^(\d+):([HhNn])(\d+):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$/i;
const PROJW_RE = /^(\d+):(attn|ffn):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$/i;
const PROJE_RE = /^(\d+):E(\d+):N(\d+):s([+-]?[\d.]+(?:e[+-]?\d+)?)(?:@([\w.\-]+))?$/i;   // 専門家のニューロン(Inkling 2)
// 射影のユニット → 文字列(s に倍率 scale を掛ける)
const projWho = (u) => (isProjW(u) ? u.kind : isProjE(u) ? `E${u.expert}:N${u.neuron}` : isProjN(u) ? `N${u.neuron}` : `H${u.head}`);
export const projSpec = (u, scale = 1) => `${u.layer}:${projWho(u)}:s${+scaleUnit(u, scale).s.toFixed(4)}${u.direction ? `@${u.direction}` : ""}`;
export function parseProj(spec, defaultDirection = null) {
  const e = String(spec).trim().match(PROJE_RE);
  if (e) return { layer: +e[1], kind: "expert_neuron", mode: "proj", expert: +e[2], neuron: +e[3], s: +e[4], direction: e[5] || defaultDirection };
  const w = String(spec).trim().match(PROJW_RE);
  if (w) return { layer: +w[1], kind: w[2].toLowerCase(), mode: "proj", s: +w[3], direction: w[4] || defaultDirection };
  const m = String(spec).trim().match(PROJ_RE);
  if (!m) return null;
  return m[2].toUpperCase() === "N"
    ? { layer: +m[1], kind: "neuron", mode: "proj", neuron: +m[3], s: +m[4], direction: m[5] || defaultDirection }
    : { layer: +m[1], kind: "head", mode: "proj", head: +m[3], s: +m[4], direction: m[5] || defaultDirection };
}
// 全体に掛ける倍率 s でのヘッドの倍率(1 が無介入。s = −1 なら 1 の反対側: ×0 → ×2)
const gainAt = (k, s) => +(1 + (k - 1) * s).toFixed(4);

// レシピ全体の倍率 s を、ユニット 1 つの強さに掛けた形(元のユニットは変えない)。送るとき(specs(s))と、倍率をレシピに
// 反映するとき(Recipe.applyScale(s))の両方がこれを通すので、反映の後の specs(1) は反映の前の specs(s) と同じ文字列になる。
// 射影(ヘッド・ニューロン・層全体)は s を、keyed と計算で作るニューロン(nw)は α を s 倍、gain(ヘッド・MoE)は 1 + (k − 1)·s、
// add・route・方向の押しは dose を s 倍(サーバの Recipe.scaled と同じ式)
export function scaleUnit(u, s = 1) {
  if (s === 1) return u;
  if (isNw(u) || isKeyed(u)) return { ...u, alpha: u.alpha * s };
  if (isProj(u)) return { ...u, s: u.s * s };
  if (isGain(u)) return { ...u, k: gainAt(u.k, s) };
  return { ...u, dose: u.dose * s };
}
// 倍率を反映したレシピの名前の案(元の名前を上書きしないよう、倍率が分かる語尾を付ける。名前に使える文字だけ)
export const scaledName = (name, s) => `${(name || "recipe").replace(/-x-?[\d.]+$/, "")}-x${+(+s).toFixed(3)}`;

// 鍵つきの書き込みの指定(L:ffn:keyed:aα@方向#鍵)。方向・鍵が無ければ defaults({ direction, key })、それも無ければ省く
// (サーバでレシピの default_direction・default_key を使う)
export function keyedSpec(u, s = 1, defaults = {}) {
  const dir = u.direction || defaults.direction || "", key = u.key || defaults.key || "";
  return `${u.layer}:${keyedWho(u)}:keyed:a${+scaleUnit(u, s).alpha.toFixed(4)}${dir ? `@${dir}` : ""}${key ? `#${key}` : ""}`;
}

// ユニット 1 つのサーバ向けの指定(gne/steer.py の parse_unit の形)。s はレシピ全体に掛ける倍率
export function unitSpec(u, s = 1) {
  if (isNw(u)) return nwSpec(u, s);
  if (isKeyed(u)) return keyedSpec(u, s);
  if (isProj(u)) return projSpec(u, s);
  const who = isHead(u) ? `H${u.head}` : isDir(u) ? `dir:${u.direction}` : u.kind === "expert_neuron" ? `E${u.expert}:N${u.neuron}`
    : u.kind === "shared" ? `S:N${u.neuron}` : u.kind === "expert" ? `E${u.expert}${isRoute(u) ? ":route" : ""}` : `${u.neuron}`;
  if (isGain(u)) return `${u.layer}:${who}:x${+(+scaleUnit(u, s).k).toFixed(4)}`;
  const d = scaleUnit(u, s).dose;
  return `${u.layer}:${who}:${d >= 0 ? "+" : ""}${+d.toFixed(4)}`;
}

// /api/recipes・/api/recipe-unit の行(Recipe.to_dict の形)を、この欄で扱えるか(扱えない種類は外して数える)
function rowOk(u) {
  const nwOk = (x) => isNw(x) && (isNwMap(x) ? !!x.direction : (x.neuron !== null && x.neuron !== undefined))
    && Number.isFinite(+(x.alpha ?? x.k)) && (x.alpha ?? x.k) !== null;
  const keyedOk = (x) => isKeyed(x) && KEYED_KINDS.includes(x.kind) && Number.isFinite(+(x.alpha ?? x.k)) && (x.alpha ?? x.k) !== null
    && (x.kind !== "expert" || (x.expert !== null && x.expert !== undefined));
  const moeOk = (x) => isMoe(x) && (x.kind === "shared" || (x.expert !== null && x.expert !== undefined))
    && ({ expert_neuron: ["add", "gain"], shared: ["add", "gain"], expert: ["gain", "route"] }[x.kind].includes(x.mode || "add"))
    && (x.mode === "gain" ? Number.isFinite(+x.k) && x.k !== null : true);
  return (((u.kind || "neuron") === "neuron" || u.kind === "direction") && (u.mode || "add") === "add")
    || (u.kind === "head" && u.mode === "gain" && u.head !== null && u.head !== undefined && Number.isFinite(+u.k))
    || (u.kind === "head" && u.mode === "proj" && u.head !== null && u.head !== undefined && Number.isFinite(+(u.s ?? u.k)) && !!u.direction)
    || (isProjN(u) && u.neuron !== null && u.neuron !== undefined && Number.isFinite(+(u.s ?? u.k)) && !!u.direction
        && (!isProjE(u) || (u.expert !== null && u.expert !== undefined)))
    || (isProjW(u) && Number.isFinite(+(u.s ?? u.k)) && !!u.direction)
    || moeOk(u) || keyedOk(u) || nwOk(u);
}
// その行 → この欄の行。dd・dk はレシピの既定の方向・鍵(既定で埋めた keyed の行は省いた形に戻す)
function rowOf(u, dd = null, dk = null) {
  return isNw(u) ? nwRowOf(u)
    : isKeyed(u) ? { layer: u.layer, kind: u.kind, ...(u.kind === "expert" ? { expert: +u.expert } : {}), mode: "keyed",
                     alpha: +(u.alpha ?? u.k), direction: (u.direction_default && dd) ? null : u.direction || null,
                     key: (u.key_default && dk) ? null : u.key || null }
    : isDir(u) ? { layer: u.layer, kind: "direction", direction: u.direction, dose: u.dose }
    : isProjE(u) ? { layer: u.layer, kind: "expert_neuron", mode: "proj", expert: +u.expert, neuron: u.neuron, s: +(u.s ?? u.k), direction: u.direction }
    : isProjN(u) ? { layer: u.layer, kind: "neuron", mode: "proj", neuron: u.neuron, s: +(u.s ?? u.k), direction: u.direction }
    : isProjW(u) ? { layer: u.layer, kind: u.kind, mode: "proj", s: +(u.s ?? u.k), direction: u.direction }
    : isProj(u) ? { layer: u.layer, kind: "head", mode: "proj", head: u.head, s: +(u.s ?? u.k), direction: u.direction }
    : isHead(u) ? { layer: u.layer, kind: "head", head: u.head, k: +u.k }
    : isMoe(u) ? { layer: u.layer, kind: u.kind, ...(u.kind !== "shared" ? { expert: +u.expert } : {}), ...(u.kind !== "expert" ? { neuron: u.neuron } : {}),
                   mode: u.mode || "add", ...(u.mode === "gain" ? { k: +u.k } : { dose: +(u.dose ?? u.delta) }) }
    : { layer: u.layer, neuron: u.neuron, dose: u.dose };
}
// 同じユニットかを決める鍵(gne/steer.py の unit_identity と同じ考え、v0.10.1): 層・種類・mode・番号と、方向・鍵(省いたものは
// レシピの既定)。強さは含めない。同じ部品でも方向が違えば別のユニット
export function unitId(u, dd = null, dk = null) {
  const kind = isDir(u) ? "direction" : (u.kind || "neuron"), mode = isProj(u) ? "proj" : isKeyed(u) ? "keyed" : isNw(u) ? "nw" : (u.mode || (isHead(u) ? "gain" : "add"));
  const dir = isDir(u) ? u.direction : (mode === "proj" || mode === "keyed" || mode === "nw") ? (u.direction || dd || "") : "";
  const key = (mode === "keyed" || (mode === "nw" && !isNwMap(u))) ? (u.key || dk || "") : "";      // FiSH+ の写像はキーを写像が持つ
  return [u.layer, kind, mode, u.head ?? "", u.neuron ?? "", u.expert ?? "", u.pair ?? "", dir, key, u.key2 ?? ""].join("|");
}
// 強さ 1 で足したユニットの知らせ(v0.10.1): why = noset(どの組にも入っていない)/ omitted(書き方で強さを省いた)
export const weakNote = (why) => (why === "omitted"
  ? t("強さを省いたので、強さ 1 で足しました。1 は始めの値で、返事に出ないことが多い弱さです。レシピの欄で強さを上げて、3 列チャットで確かめてください")
  : t("この部品はどの組にも入っていないので、強さ 1 で足しました。1 は始めの値で、返事に出ないことが多い弱さです。レシピの欄で強さを上げて、3 列チャットで確かめてください"));
// 方向を除いた部品の鍵(同じ部品が別の方向で入っているかを見る)
export const partId = (u) => unitId({ ...u, direction: "", key: null }, "", "");

export class Recipe {
  constructor(modelId, onChange) {
    this.key = `gne.recipe.${modelId}`;
    this.onChange = onChange;
    this.name = "";
    this.units = [];                   // [{ layer, neuron, dose }]、方向 { layer, kind: "direction", direction, dose }、ヘッド { layer, kind: "head", head, k }、
                                       // MoE { layer, kind: "expert_neuron" | "shared" | "expert", expert, neuron, mode: "add" | "gain" | "route", dose | k }
    this.ablate = null;                // { direction, scale, layers, from_layer } か null
    this.directionLayer = "own";       // proj・keyed のユニットに当てる方向の層(CHANGE-06): own = その層の r_L、base = 基準層の r
    this.defaultDirection = null;      // 方向を省いた keyed のユニットの方向(レシピの default_direction、CHANGE-07)
    this.defaultKey = null;            // 鍵を省いた keyed のユニットの鍵(レシピの default_key)
    this.loopEdits = null;             // 同じ層を 2 回実行するモデルで、1 回目と 2 回目に別々に当てるレシピ(loop_edits: per_visit)なら "per_visit"
    // 射影(proj)と ablate の補正(v0.9.0): "postnorm"(補正つき、既定)/ "none"(補正なし = v0.8.x と同じ計算)/
    // "unrecorded"(記録の無い古いレシピを読み込んだ。補正つきで当て、そのことを知らせ続ける)
    this.projCorrection = "postnorm";
    this.projLora = null;              // CHiPS v2 の b_orth / 多階数 .lora.gguf のパス(あれば LoRA を組み直さずそのまま使う)
    this.projLoraScale = 1;            // projLora に掛ける全体の倍率(applyScale に追従)
    this.sampling = null;              // このレシピを試すときのサンプリング { temperature, top_k, top_p, min_p, presence_penalty } か null
    this.skipped = 0;                  // 読み込んだレシピのうち UI では扱えないユニット(ニューロンの gain、ヘッドの query など)の数。
                                       // ヘッドの query(CHANGE-04 E)は L:Hh の文字列の形が無く、送り返せないので外す
    try {
      const d = JSON.parse(localStorage.getItem(this.key) || "null");
      if (d && Array.isArray(d.units)) {
        this.name = d.name || ""; this.units = d.units; this.ablate = d.ablate || null; this.sampling = d.sampling || null;
        this.directionLayer = d.direction_layer === "base" ? "base" : "own";
        this.defaultDirection = d.default_direction || null; this.defaultKey = d.default_key || null;
        this.loopEdits = d.loop_edits === "per_visit" ? "per_visit" : null;
        this.projCorrection = ["postnorm", "none", "unrecorded"].includes(d.proj_correction) ? d.proj_correction : "postnorm";
        this.projLora = d.proj_lora || null;
        this.projLoraScale = (this.projLora && Number.isFinite(+d.proj_lora_scale) && +d.proj_lora_scale !== 0) ? +d.proj_lora_scale : 1;
      }
    } catch { /* 下書きが読めなくても空から始める */ }
  }

  // notify = false なら下書きに置くだけで知らせない(名前のように地図の印などに関わらない値)
  _save(notify = true) {
    try {
      localStorage.setItem(this.key, JSON.stringify({ name: this.name, units: this.units, ablate: this.ablate, sampling: this.sampling,
                                                      direction_layer: this.directionLayer, default_direction: this.defaultDirection,
                                                      default_key: this.defaultKey, loop_edits: this.loopEdits,
                                                      proj_correction: this.projCorrection,
                                                      proj_lora: this.projLora, proj_lora_scale: this.projLoraScale }));
    } catch { /* 置けなくても使える */ }
    if (notify) this.onChange(this);
  }
  _detachProjLora() { this.projLora = null; this.projLoraScale = 1; }
  clearProjLora() { if (!this.projLora) return; this._detachProjLora(); this._save(); }
  // 名前の欄は打つたびに入れる(欄から出る前に描き直しても、入れかけの名前が消えないように)
  setName(name) { this.name = name; this._save(false); }

  empty() { return !this.units.length && !this.ablate; }
  // ablate を倍率 s で(− の列は s < 0 = その方向を強める)。無ければ undefined
  ablateAt(s = 1) { return this.ablate ? { ...this.ablate, scale: +(this.ablate.scale * s).toFixed(4) } : undefined; }
  setAblate(a) { this.ablate = a && a.direction ? a : null; this._save(); }
  setProjCorrection(v) { this.projCorrection = ["postnorm", "none"].includes(v) ? v : "postnorm"; this._detachProjLora(); this._save(); }
  // 倍率 s をユニットの強さに掛け込み、全体の倍率を 1 に戻せるようにする(scaleUnit・ablateAt と同じ式なので、反映の後の specs(1)・
  // ablateAt(1) は反映の前の specs(s)・ablateAt(s) と同じ)。名前は倍率が分かる語尾の案にする(保存はしない)。
  // 戻り値は取り消し用の元の状態(undoScale に渡す)。s が 0 か数でなければ何もしない(全部のユニットが無介入になるので)
  applyScale(s) {
    s = +s;
    if (!Number.isFinite(s) || s === 0 || !this.units.length && !this.ablate) return null;
    const prev = { units: this.units.map((u) => ({ ...u })), ablate: this.ablate ? { ...this.ablate } : null, name: this.name, scale: s,
                   proj_lora: this.projLora, proj_lora_scale: this.projLoraScale };
    this.units = this.units.map((u) => { const x = scaleUnit(u, s); if (x === u) return u; const y = { ...x }; delete y.sDefault; return y; });
    if (this.ablate) this.ablate = this.ablateAt(s);
    if (this.projLora) this.projLoraScale = +(this.projLoraScale * s).toFixed(4);
    this.name = scaledName(this.name, s);
    this._save();
    return prev;
  }
  undoScale(prev) {
    if (!prev) return;
    this.units = prev.units.map((u) => ({ ...u }));
    this.ablate = prev.ablate ? { ...prev.ablate } : null;
    this.name = prev.name;
    this.projLora = prev.proj_lora || null;
    this.projLoraScale = (this.projLora && Number.isFinite(+prev.proj_lora_scale) && +prev.proj_lora_scale !== 0) ? +prev.proj_lora_scale : 1;
    this._save();
  }
  setSampling(sp) { this.sampling = sp ? { ...sp } : null; this._save(); }

  // サーバに送るユニット指定。scale はレシピ全体に掛ける倍率(3 列チャットの ± 列、eval の倍率と同じ意味)。
  // fill なら keyed の省いた方向・鍵をレシピの既定で埋める(3 列チャット・eval はユニットの文字列だけを送るので)。保存は fill なし
  specs(scale = 1, fill = true) {
    const d = fill ? { direction: this.defaultDirection, key: this.defaultKey } : {};
    return this.units.map((u) => (isKeyed(u) ? keyedSpec(u, scale, d) : unitSpec(u, scale)));
  }
  // control vector に入るもの(add)だけ。gain は LoRA、専門家全体の gain と route はスケールパッチ、keyed は入力で効き分ける
  // LoRA なので cvec には入らない(MoE の add は書き込み方向の押しとして入る)
  addSpecs() { return this.units.filter((u) => !isGain(u) && !isRoute(u) && !isProj(u) && !isKeyed(u) && !isNw(u)).map((u) => unitSpec(u)); }
  // 計算で作るニューロン(mode: nw)。LoRA だけで、cvec にも「LoRA・焼き込み」にも入らない(専用の書き出し)
  nws() { return this.units.filter(isNw); }
  // FiSH のタブから: nw の行を足す。同じ層の同じニューロン(組の相手も)を使う行は置き換える(1 個のニューロンに書けるのは 1 つ)
  addNw(rows) {
    const used = (u) => [u.neuron, u.pair].filter((x) => x !== null && x !== undefined).map(Number);
    for (const q of rows) {
      const mine = new Set(used(q));
      this.units = this.units.filter((u) => !(isNw(u) && u.layer === +q.layer
        && (isNwMap(q) ? isNwMap(u) && u.direction === q.direction : used(u).some((j) => mine.has(j)))));
      this.units.push(nwRowOf(q));
    }
    this._detachProjLora();
    this._sort();
    this._save();
  }
  // 鍵つきの書き込み(CHANGE-07)。同じ層・書き込み先・方向・鍵なら 1 行(α を置き換える)
  keyed() { return this.units.filter(isKeyed); }
  findKeyed(q) {
    return this.units.find((u) => isKeyed(u) && u.layer === +q.layer && u.kind === q.kind && (u.expert ?? null) === (q.expert ?? null)
      && (u.direction || null) === (q.direction || null) && (u.key || null) === (q.key || null));
  }
  addKeyed(q) {
    const u = this.findKeyed(q);
    if (u) u.alpha = +q.alpha;
    else this.units.push({ layer: +q.layer, kind: q.kind, ...(q.kind === "expert" ? { expert: +q.expert } : {}), mode: "keyed",
                           alpha: +q.alpha, direction: q.direction || null, key: q.key || null });
    this._detachProjLora();
    this._sort();
    this._save();
  }
  // 行 i の書き込み先・方向・鍵を変える(patch: { kind, expert, direction, key } の一部)
  setKeyed(i, patch) {
    const u = this.units[i];
    if (!isKeyed(u)) return;
    Object.assign(u, patch);
    if (u.kind !== "expert") delete u.expert;
    else if (!Number.isInteger(u.expert)) u.expert = 0;
    this._detachProjLora();
    this._sort();
    this._save();
  }
  setDefaults({ direction, key } = {}) {
    if (direction !== undefined) this.defaultDirection = direction || null;
    if (key !== undefined) this.defaultKey = key || null;
    this._save();
  }
  has(L, n) { return this.units.find((u) => isNeuron(u) && u.layer === L && u.neuron === n); }
  neurons() { return this.units.filter(isNeuron); }
  hasHead(L, h) { return this.units.find((u) => isHead(u) && u.layer === L && u.head === h); }
  heads() { return this.units.filter(isHead); }
  // ヘッドの方向成分の射影(CHANGE-06)。同じヘッドでも方向が違えば別の行
  projs() { return this.units.filter(isProj); }
  projHeads() { return this.units.filter((u) => isProj(u) && u.kind === "head"); }     // ヘッドの射影だけ(マップのヘッドの印)
  hasProj(L, h, dir = undefined) { return this.units.find((u) => isProj(u) && u.kind === "head" && u.layer === L && u.head === h && (dir === undefined || u.direction === dir)); }
  addProj(L, h, s, direction) {
    const u = this.hasProj(L, h, direction);
    if (u) u.s = s; else this.units.push({ layer: L, kind: "head", mode: "proj", head: h, s, direction });
    this._detachProjLora();
    this._sort();
    this._save();
  }
  removeProj(L, h, dir = undefined) { const u = this.hasProj(L, h, dir); if (u) this.remove(this.units.indexOf(u)); }
  setProjDir(i, dir) { if (isProj(this.units[i])) { this.units[i].direction = dir; this._detachProjLora(); this._save(); } }
  setDirectionLayer(v) { this.directionLayer = v === "base" ? "base" : "own"; this._detachProjLora(); this._save(); }
  // 同じユニット(unitId)の行(v0.10.1)。無ければ undefined
  findUnit(q) { const k = unitId(q, this.defaultDirection, this.defaultKey); return this.units.find((u) => unitId(u, this.defaultDirection, this.defaultKey) === k); }
  // 同じ部品(方向を問わない)の行
  partRows(q) { const k = partId(q); return this.units.filter((u) => partId(u) === k); }
  // 行を足す(v0.10.1。CHiPS の候補・組・レシピの欄の「ユニットを足す」)。同じユニットがあれば replace なら強さを置き換え、
  // そうでなければ足さない。戻り値 "added" / "replaced" / "exists"
  addUnit(q, { replace = false } = {}) {
    const row = rowOf(q, this.defaultDirection, this.defaultKey), u = this.findUnit(row);
    if (q.sDefault) row.sDefault = q.sDefault;      // 強さ 1 で足した印(どの組にも無い noset / 強さを省いた omitted)。強さを変えると消える
    if (u && !replace) return "exists";
    if (u) this.units[this.units.indexOf(u)] = row; else this.units.push(row);
    this._detachProjLora();
    this._sort();
    this._save();
    return u ? "replaced" : "added";
  }
  // 行をまとめて足す(組の「足りない部品を足す」)。すでにある行(同じユニット)は強さを変えない。足した数とあった数
  addUnits(qs) {
    let added = 0, had = 0;
    for (const q of qs) {
      const row = rowOf(q, this.defaultDirection, this.defaultKey);
      if (this.findUnit(row)) { had += 1; continue; }
      this.units.push(row);
      added += 1;
    }
    if (added) { this._detachProjLora(); this._sort(); this._save(); }
    return { added, had };
  }
  removeUnit(q) { const u = this.findUnit(rowOf(q, this.defaultDirection, this.defaultKey)); if (u) this.remove(this.units.indexOf(u)); return !!u; }

  // 層ごとの射影の方向の数(1 なら LoRA は階数 1 に畳める)
  // 同じ層・同じ行列(ヘッドと層の注意全体 / ニューロンと層の MLP 全体)の射影の方向の種類の数 = LoRA の階数
  projRank(L, neuron = false) { return new Set(this.projs().filter((u) => u.layer === L && (isProjN(u) || u.kind === "ffn") === neuron).map((u) => u.direction || "")).size; }
  // 射影のユニットの組(gne heads allocate の組など、"L:Hh:sS@NAME" の並び)でレシピを置き換える。読めないものは外して数える
  loadProj(name, specs, defaultDirection = null, projLora = null) {
    const us = specs.map((x) => parseProj(x, defaultDirection));
    this.load(name, us.filter(Boolean), null, null, "own", projLora ? { proj_lora: projLora, proj_lora_scale: 1 } : {});
    this.skipped = us.filter((u) => !u).length;
    this._save();
  }
  // MoE の単位(q: { layer, kind, expert, neuron, mode })。同じ単位でも add・gain・route は別の行
  findMoe(q) { const k = moeKey(q); return this.units.find((u) => isMoe(u) && moeKey(u) === k); }
  moe() { return this.units.filter(isMoe); }
  // v は add・route なら dose、gain なら倍率 k。null で外す
  setMoe(q, v) {
    const u = this.findMoe(q);
    if (v === null) { if (u) this.remove(this.units.indexOf(u)); return; }
    const f = q.mode === "gain" ? "k" : "dose";
    if (u) u[f] = v;
    else this.units.push({ layer: q.layer, kind: q.kind, ...(q.kind !== "shared" ? { expert: q.expert } : {}),
                           ...(q.kind !== "expert" ? { neuron: q.neuron } : {}), mode: q.mode || "add", [f]: v });
    this._detachProjLora();
    this._sort();
    this._save();
  }
  _sort() {
    this.units.sort((a, b) => { const x = unitOrder(a), y = unitOrder(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2] || x[3] - y[3]; });
  }
  add(L, n, dose) {
    const u = this.has(L, n);
    if (u) u.dose = dose; else this.units.push({ layer: L, neuron: n, dose });
    this._detachProjLora();
    this._sort();
    this._save();
  }
  addHead(L, h, k) {
    const u = this.hasHead(L, h);
    if (u) u.k = k; else this.units.push({ layer: L, kind: "head", head: h, k });
    this._detachProjLora();
    this._sort();
    this._save();
  }
  removeHead(L, h) { const u = this.hasHead(L, h); if (u) this.remove(this.units.indexOf(u)); }
  // 行 i の値(ニューロン・方向・route は dose、ヘッドと gain は倍率 k)
  set(i, v) { const u = this.units[i]; delete u.sDefault; if (isKeyed(u) || isNw(u)) u.alpha = v; else if (isProj(u)) u.s = v; else if (isGain(u)) u.k = v; else u.dose = v; this._detachProjLora(); this._save(); }
  remove(i) { this.units.splice(i, 1); this._detachProjLora(); this._save(); }
  clear() {
    this.units = []; this.name = ""; this.ablate = null; this.sampling = null; this.skipped = 0; this.directionLayer = "own";
    this.defaultDirection = null; this.defaultKey = null; this.loopEdits = null; this.projCorrection = "postnorm";
    this._detachProjLora(); this._save();
  }
  // directionLayer: 保存したレシピの direction_layer(proj・keyed のユニットに当てる方向の層、CHANGE-06)。
  // defaults: { default_direction, default_key }(keyed の省いた方向・鍵、CHANGE-07)。/api/recipes が既定で埋めた行
  // (direction_default・key_default)は、既定を受け取ったときは省いた形に戻す(保存し直しても既定のまま)
  load(name, units, ablate = null, sampling = null, directionLayer = "own", defaults = {}) {
    const dd = (defaults && defaults.default_direction) || null, dk = (defaults && defaults.default_key) || null;
    const ok = units.filter(rowOk);
    this.skipped = units.length - ok.length;
    this.name = name;
    this.units = ok.map((u) => rowOf(u, dd, dk));
    this.ablate = ablate || null;
    this.sampling = sampling || null;
    this.directionLayer = directionLayer === "base" ? "base" : "own";
    this.defaultDirection = dd;
    this.defaultKey = dk;
    this.loopEdits = defaults && defaults.loop_edits === "per_visit" ? "per_visit" : null;
    const pc = defaults && defaults.proj_correction;          // 保存したレシピの記録(無い古いレシピは "unrecorded")
    this.projCorrection = ["postnorm", "none", "unrecorded"].includes(pc) ? pc : "postnorm";
    this.projLora = (defaults && defaults.proj_lora) || null;
    const pls = defaults && defaults.proj_lora_scale;
    this.projLoraScale = (this.projLora && Number.isFinite(+pls) && +pls !== 0) ? +pls : 1;
    this._save();
  }
}

// レシピを置き換える前に確かめる(どの入口でも同じ)。いまのレシピが空なら確かめない。置き換えてよければ true
export async function askReplace(recipe, name) {
  if (recipe.empty()) return true;
  return askConfirm(t("いまのレシピ({n} ユニット)を {name} で置き換えますか?", { n: recipe.units.length + (recipe.ablate ? 1 : 0), name: name || "—" }));
}

// サンプリングの値の短い表示(温度 1.0・top-k 20・…)
export const samplingLabel = (sp) => (sp ? `${t("温度")} ${+sp.temperature} · top-k ${sp.top_k} · top-p ${+sp.top_p} · min-p ${+sp.min_p} · presence ${+sp.presence_penalty}` : "");

// prism.hadamard(Ternary-Bonsai 2.5)の焼き込みの結果: テンソルごとの型・残った編集・方向に沿わない変化・動かしたコードと、比べの数
function hadamardBakeHTML(x) {
  const mib = (b) => fmt(b / 2 ** 20, 1);
  const rows = (x.tensors || []).map((p) => {
    if (p.edit_kept === undefined) return `<tr><td class="l">${esc(p.tensor)}</td><td>${esc(p.type)} → ${esc(p.to)}</td><td colspan="4">${esc(p.reason || "")}</td></tr>`;
    const q2 = p.llama_q2_0 || {}, q8 = p.q8_0 || {};
    return `<tr><td class="l">${esc(p.tensor)}</td><td>${esc(p.type)} → ${esc(p.to)}${p.fallback ? ` <span class="ng" title="${esc(p.fallback)}">⚠</span>` : ""}</td>
      <td>${fmt(p.edit_kept, 3)}</td><td>${fmt(p.off_over_removed, 2)}</td><td>${(p.codes_changed || 0).toLocaleString()}</td>
      <td class="muted">${fmt(q2.edit_kept, 3)} / ${fmt(q8.edit_kept, 3)}</td></tr>`;
  }).join("");
  const head = x.dry_run ? t("書いていません(計算だけ)。")
    : t("{file} を書き出しました", { file: `<span class="mono">${esc(x.path)}</span>` }) + `(${fmt((x.bytes || 0) / 2 ** 30, 2)} GiB)`;
  const size = x.same_size ? t("元の大きさのまま(書き換えたテンソル以外はバイトのまま)") : t("書き換えたテンソルの型を変えたので {m} MiB 大きくなります", { m: mib(x.growth_bytes || 0) });
  const fb = (x.tensors || []).filter((p) => p.fallback).map((p) => `${p.tensor}: ${p.fallback}`);
  return `<p class="note">${head} ${esc(size)}</p>
    <div class="evx-scroll"><table class="evx mono"><thead><tr><th class="l">${t("テンソル")}</th><th>${t("型")}</th>
      <th title="${t("方向に沿って残った編集の割合(1 で全部)")}">${t("編集の残り")}</th>
      <th title="${t("書き込んだ変化のうち方向に沿わない成分の大きさ ÷ 消した成分の大きさ")}">${t("方向外 ÷ 消した成分")}</th>
      <th title="${t("動かした 2 ビットのコードの数")}">${t("コード")}</th>
      <th title="${t("比べ: llama.cpp の Q2_0 で量子化し直したとき / Q8_0 にしたときの編集の残り")}">${t("比べ Q2_0 / Q8_0")}</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${fb.length ? `<p class="note">⚠ ${t("Q8_0 にしたテンソル")}: ${esc(fb.join(" · "))}</p>` : ""}
    ${x.path ? `<p class="muted note">${t("llama.cpp で使う: {cmd}", { cmd: `<code>llama-server -m ${esc(x.path)}</code>` })}</p>` : ""}
    ${x.record ? `<p class="muted note mono">${esc(x.record)}</p>` : ""}`;
}

export class RecipePanel {
  constructor(root, recipe, { onOpen, onOpenHead, onOpenExpert, onChat, unitWords, directions, projDirections, headKind, nFF, onRunJob, keys, nLayer,
                               onAdded, onReplaced, doseSpread, postNorm, inkling, hadamard }) {
    this.hadamard = hadamard || (() => false);       // prism.hadamard のモデル(焼き込みは元の大きさのまま、auto が既定)
    this.root = root;
    this.inkling = () => (inkling ? inkling() : null);   // Inkling 2 の段の表(/api/model の inkling)。部品の名前に回を出す
    // 繰り返しの層の部品の印と説明(重みは 3 回で共有なので、書き換えは 3 回すべてに効く)
    this.inklingMark = (L) => { const k = this.inkling(); return k && L >= k.core_start && L < k.core_end ? ` ×${k.n_passes}` : ""; };
    this.inklingTip = (L) => { const k = this.inkling(); return k && L >= k.core_start && L < k.core_end
      ? t("層 {a}〜{b} の重みは {n} 回の繰り返しで共有なので、この部品の書き換えは {n} 回すべてに効きます", { a: k.core_start, b: k.core_end - 1, n: k.n_passes })
      : t("繰り返しの外の層(1 回だけ実行)"); };
    this.postNorm = postNorm || (() => false);      // 出力のあとに正規化がある層があるモデルか(射影の補正の欄を出す、v0.9.0)
    this.doseSpread = doseSpread || (() => null);   // 残差の大きさの偏り(/api/model の dose_spread、v0.9.0)
    this.r = recipe;
    this.tab = "units";                           // いまのタブ: units 中身 / try 試す / out 書き出す
    this.onAdded = onAdded || (() => this.render());          // このパネルの中で足したとき(app.js がパネルを開いて描き直す)
    this.onReplaced = onReplaced || (() => this.render());    // 保存したレシピで置き換えたとき
    this.directions = directions || (() => []);   // 方向の名前(gne direction / reverse)
    this.projDirections = projDirections || this.directions;   // proj・keyed に使える方向(gne direction の方向セット、CHANGE-06)
    this.keys = keys || (() => []);               // 保存した鍵の要約(/api/keys: name・target・layers、CHANGE-07)
    this.nLayer = nLayer || 0;
    this.kaOpen = false;                          // 「鍵つきの書き込みを足す」の欄を開いているか
    this.kexpDraft = null;                        // keyed の行の専門家の番号の、入れかけの値 { u: 行のユニット, v }(欄から出るまで)
    this.onOpen = onOpen;
    this.onOpenHead = onOpenHead || (() => {});   // ({ layer, head }) → HEAD パネルで開く
    this.onOpenExpert = onOpenExpert || (() => {});   // ({ layer, expert }) → EXPERT パネルで開く(CHANGE-05 G)
    this.nFF = nFF || (() => 0);                  // (L) → MoE の層の専門家の幅(通し番号 = 専門家 × 幅 + n)
    this.headKind = headKind || (() => "");       // (L) → "attention" / "線形注意" など
    this.onChat = onChat;
    this.unitWords = unitWords;        // (L, n) → 短い説明(sweep の語など)。無ければ ""
    this.saved = [];
    this.onRunJob = onRunJob || (async () => null);   // (kind, params) → ジョブ(jobs.js の start。見積もりの確認つき)
    // LoRA・焼き込みの書き出し(headproj_export のジョブ)。欄の値は描き直しても残す
    this.lxOpen = false;
    this.lx = { bake: false, requant: null, via_f16: false, llama_quantize: "", imatrix: "", verify: true, contrast: "", strip: false,
                file: "", into: "", adapterName: "" };              // file: ファイル名(拡張子なし、空ならレシピの名前から)、into: 焼き込む先の別の GGUF
                                                   // requant: null は既定(keyed を含むなら F16、それ以外は Q8_0)
    this.lxJobId = null;
    this.lxMsg = null;                 // { html } 書き出しの結果か進み具合
    this.ua = { text: "", msg: null, busy: false };   // 「ユニットを足す」の欄(v0.10.1): 入れかけの文字と、最後の結果の文
  }

  // 先に今の中身を出し、保存済みの一覧は読めてから「保存したレシピを読む…」の選択欄にだけ足す
  // (全体を描き直すと、一覧を待つ間に入れた欄の値・開いた欄が消える)
  async refreshSaved() {
    this.render();
    try { this.saved = (await getJSON("/api/recipes")).filter((x) => x.this_model); } catch { this.saved = []; }
    const el = this.root.querySelector("#rc-load");
    if (el) el.innerHTML = this.savedOptions();
  }

  setTab(tab) {
    this.tab = ["units", "try", "out"].includes(tab) ? tab : "units";
    for (const b of this.root.querySelectorAll("#recipe-tabs [data-rtab]")) {
      const on = b.dataset.rtab === this.tab;
      b.setAttribute("aria-selected", String(on));
      b.classList.toggle("on", on);
      b.tabIndex = on ? 0 : -1;
    }
    for (const el of this.root.querySelectorAll("[data-rpanel]")) el.hidden = el.dataset.rpanel !== this.tab;
  }

  savedOptions() {
    return `<option value="">${t("保存したレシピで置き換える…")}</option>${
      this.saved.map((x) => `<option value="${esc(x.name)}">${esc(x.name)}(${x.units.length})</option>`).join("")}`;
  }

  render() {
    this.renders = (this.renders || 0) + 1;     // 描いた回数(app.js が、同じ変更で 2 度描かないように見る)
    const r = this.r;
    // 入力中の欄(id のある文字・数の欄)は、描き直した後も入力を続けられるようにフォーカスとカーソルの位置を戻す
    const fe = document.activeElement;
    const tabFocus = fe && this.root.contains(fe) && fe.matches("#recipe-tabs [role=tab]") ? fe.dataset.rtab : null;
    const focus = fe && fe.id && this.root.contains(fe) && (fe.tagName === "TEXTAREA" || (fe.tagName === "INPUT" && !["range", "checkbox", "radio"].includes(fe.type)))
      ? { id: fe.id, a: fe.selectionStart, b: fe.selectionEnd } : null;
    const rows = r.units.map((u, i) => {
      if (isNw(u)) return this.nwRow(u, i);
      if (isKeyed(u)) return this.keyedRow(u, i);
      if (isProj(u)) return this.projRow(u, i);
      if (isGain(u)) return this.gainRow(u, i);
      const g = range(u);
      const id = isDir(u)
        ? `<span class="mono" title="${t("方向(gne direction で作ったもの)。その層に足す")}">L${u.layer} dir:${esc(u.direction)}</span> <span class="muted w">${t("方向")}</span>`
        : isMoe(u) ? this.moeId(u, i)
        : `<a href="#" data-open="${i}">L${u.layer} N${u.neuron}</a> <span class="muted w">${esc(this.unitWords(u.layer, u.neuron))}</span>`;
      return `
      <tr data-i="${i}"${isMoe(u) ? ` class="rc-moe"` : ""}><td class="id">${id}<button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="sl"><span class="muted">−${g.max}</span><input type="range" class="dose" min="-${g.max}" max="${g.max}" step="${g.step}" value="${u.dose}" data-i="${i}" style="background:${trackBG(u.dose, g.max)}"><span class="muted">+${g.max}</span>
          <span class="sg mono ${u.dose >= 0 ? "plus" : "minus"}">${signed(u.dose, g.d)}</span>
          <input type="number" min="-10" max="10" step="${g.step}" value="${u.dose}" data-i="${i}" class="num" title="${t("値を直接入れる")}"></div></td></tr>`;
    }).join("");
    const tabs = [["units", t("中身")], ["try", t("試す")], ["out", t("書き出す")]];
    const panel = (k) => `role="tabpanel" data-rpanel="${k}" aria-labelledby="rtab-${k}"${this.tab === k ? "" : " hidden"}`;
    this.root.innerHTML = `
      <div class="tabs" id="recipe-tabs" role="tablist" aria-label="${t("レシピ")}">${tabs.map(([k, l]) =>
        `<button type="button" role="tab" id="rtab-${k}" data-rtab="${k}" aria-selected="${this.tab === k}" tabindex="${this.tab === k ? 0 : -1}"${this.tab === k ? ' class="on"' : ""}>${l}</button>`).join("")}</div>
      <div ${panel("units")}>
      <div class="list-tools"><input id="rc-name" placeholder="${t("レシピ名(英数字・_・-)")}" value="${esc(r.name)}" spellcheck="false">
        <button class="small" id="rc-save" title="${t("保存先の recipes フォルダに保存(既定は ~/.gne/recipes、--root を指定していればその下)")}">${t("保存")}</button></div>
      <div class="list-tools"><select id="rc-load">${this.savedOptions()}</select></div>
      ${this.projLoraHTML()}
      ${r.units.length ? `<table class="rc mono"><tbody>${rows}</tbody></table>`
        : `<p class="muted note">${t("ユニットがありません。どの画面の「レシピに足す」でも、ここに入ります。")}</p>`}
      ${r.skipped ? `<p class="muted note">${t("UI では扱えないユニット(ニューロンの gain・ヘッドの query・ランダム方向など){n} 個を外しました", { n: r.skipped })}</p>` : ""}
      ${this.unitAddHTML()}
      ${r.heads().length ? `${noteHTML(t("ヘッドの倍率 k は 1 が無介入(0 で消す、2 で倍、負で反転)。LoRA で当てるので cvec には入りません。3 列チャットの − 列は 1 の反対側(×0 なら ×2)。"), "muted note")}` : ""}
      ${r.projs().length || r.keyed().length ? this.projNote() : ""}
      ${r.keyed().length ? this.keyedNote() : ""}
      ${this.keyedAddHTML()}
      ${r.moe().length ? `${noteHTML(t("MoE: 方向押し = 専門家のニューロンの add。専門家が選ばれたかに関係なく全トークンにその書き込み方向を足す(ニューロン押しではない)。選ばれたときだけ効くのは gain(×)。専門家全体の ×k と route はモデルを読み直すパッチで当てる(列ごとに 0.3〜1 秒)。3 列チャットの − 列は ×k が 2 − k、route と add は符号を反転。"), "muted note")}` : ""}
      ${this.ablateHTML()}
      ${this.projCorrectionHTML()}
      ${r.sampling ? `<div class="rc-sampling muted note" title="${t("このレシピを試すときのサンプリング。チャットの「レシピの設定」で使い、保存するとレシピのファイルに入る(OpenAI 互換 API の既定にもなる)")}">${t("サンプリング")}: <span class="mono">${esc(samplingLabel(r.sampling))}</span><button class="small" id="rc-sp-rm" title="${t("レシピから外す")}">×</button></div>` : ""}
      <p class="muted note">${t("ニューロンの強さは rel(その層の残差ノルムの中央値に対する大きさ)。マップに + は黄、− は赤紫の輪で出ます。")}</p>
      ${(() => { const ds = this.doseSpread(); return ds && ds.warn ? `<p class="note rc-spread-warn">${t("このモデルでは残差の大きさが少数の次元に偏っているので、強さ 1 は偏りを除いた大きさの約 {x} 倍にあたります(偏りの少ないモデルでは約 1.3 倍)。弱めの強さ(例 0.1〜0.2)から試してください。", { x: ds.median.toFixed(1) })}</p>` : ""; })()}
      ${r.units.length ? `<div class="rc-actions"><button class="small quiet" id="rc-clear" title="${t("すべてのユニットを外す")}">${t("レシピを空にする")}</button></div>` : ""}
      </div>
      <div ${panel("try")}>
      ${noteHTML(t("いまのレシピを当てた応答を、何もしない応答・逆向きに当てた応答と並べて比べます。チャットは「くわしく見る」のニューロンの Chat に開きます。"), "muted note")}
      <div class="rc-actions"><button class="main" id="rc-chat"${r.empty() ? " disabled" : ""}>${t("3 列チャットで試す")}</button></div>
      </div>
      <div ${panel("out")}>
      ${noteHTML(t("書き出しはここにまとめています。足す押し方(ニューロン・方向)は cvec、ヘッド・キーつきの書き込みは「LoRA・マージ」、計算で作るニューロン(FiSH)は nw の LoRA です。"), "muted note")}
      <div class="rc-actions">
        <button id="rc-export"${r.addSpecs().length && document.body.dataset.cvec !== "off" ? "" : " disabled"}>${t("cvec を書き出す")}</button>
        <label class="muted"><input type="checkbox" id="rc-verify"> ${t("llama.cpp で確かめる")}</label>
        <button id="rc-lora"${r.heads().length || r.projs().length || r.keyed().length ? "" : " disabled"} title="${t("ヘッドの方向成分(proj)と倍率(gain)、キーつきの書き込み(keyed)を、llama.cpp の --lora で使う LoRA アダプタか、重みにマージした GGUF に書き出す")}">${t("LoRA・マージ")}${this.lxOpen ? " ▴" : " ▾"}</button>
      </div>
      ${r.keyed().length ? `${noteHTML(t("キーつきの書き込み(keyed)は control vector に入りません(入力の活性で効き分けるので足し算にならない)。「LoRA・マージ」で書き出します。"), "muted note")}` : ""}
      ${r.nws().length ? `<div class="rc-actions"><button id="rc-nw" title="${t("計算で作るニューロン(nw)を、llama.cpp の --lora で使う LoRA アダプタに書き出す(マージは無い)")}">${t("nw の LoRA を書き出す")}</button></div>
        ${noteHTML(t("計算で作るニューロン(nw)は control vector にも「LoRA・マージ」にも入りません。「nw の LoRA を書き出す」で別のアダプタにします。"), "muted note")}` : ""}
      ${this.lxOpen ? this.lxHTML() : ""}
      </div>
      <div id="rc-result"></div>`;
    // 中身のタブを押したら、保存したレシピの一覧も取り直して描き直す(ほかの画面で足した・保存したものを出す)
    wireTabs(this.root.querySelector("#recipe-tabs"), (k) => { this.setTab(k); if (k === "units") this.refreshSaved(); });
    const $ = (s) => this.root.querySelector(s);
    $("#rc-name").addEventListener("input", (ev) => r.setName(ev.target.value));
    $("#rc-name").addEventListener("change", (ev) => r.setName(ev.target.value.trim()));
    $("#rc-save").addEventListener("click", () => this.save());
    const clr = $("#rc-clear");
    if (clr) clr.addEventListener("click", async () => { if (await askConfirm(t("レシピの {n} ユニットをすべて外しますか", { n: r.units.length }), { ok: t("外す") })) { r.clear(); this.render(); } });
    $("#rc-load").addEventListener("change", async (ev) => {
      const x = this.saved.find((y) => y.name === ev.target.value);
      if (!x) return;
      if (!(await askReplace(r, x.name))) { ev.target.value = ""; return; }      // いまのレシピが空でなければ確かめる(やめたら選択を戻す)
      r.load(x.name, x.units, x.ablate, x.sampling, x.direction_layer, { default_direction: x.default_direction, default_key: x.default_key,
                                                                         loop_edits: x.loop_edits, proj_correction: x.proj_correction,
                                                                         proj_lora: x.proj_lora, proj_lora_scale: x.proj_lora_scale });
      this.onReplaced();
    });
    const pld = $("#rc-pl-detach");
    if (pld) pld.addEventListener("click", () => { r.clearProjLora(); this.render(); });
    for (const el of this.root.querySelectorAll("input[data-i]")) {
      el.addEventListener("input", (ev) => {
        const i = +ev.target.dataset.i, v = +ev.target.value;
        if (!Number.isFinite(v)) return;
        r.set(i, v);
        const v2b = this.root.querySelector(".rc-v2lora");
        if (v2b) v2b.remove();
        const tr = this.root.querySelector(`tr[data-i="${i}"]`);
        const sd = tr.querySelector(".rc-sdef");              // 強さ 1 で足した印は、強さを変えたら消す
        if (sd) sd.remove();
        for (const x of tr.querySelectorAll("input")) if (x !== ev.target) x.value = String(v);
        const sg = tr.querySelector(".sg");
        if (isKeyed(r.units[i]) || isNw(r.units[i])) {
          tr.querySelector("input.dose").style.background = trackBG(v, KEYED.max);
          sg.textContent = aLabel(v); sg.className = `sg mono ${v >= 0 ? "plus" : "minus"}`;
          return;
        }
        if (isProj(r.units[i])) {
          tr.querySelector("input.dose").style.background = projBG(v);
          sg.textContent = sLabel(v);
          return;
        }
        if (isGain(r.units[i])) {
          tr.querySelector("input.dose").style.background = gainBG(v);
          sg.textContent = kLabel(v); sg.className = `sg mono ${v >= 1 ? "plus" : "minus"}`;
          return;
        }
        const g = range(r.units[i]);
        tr.querySelector("input.dose").style.background = trackBG(v, g.max);
        sg.textContent = signed(v, g.d); sg.className = `sg mono ${v >= 0 ? "plus" : "minus"}`;
      });
    }
    for (const el of this.root.querySelectorAll("[data-rm]")) el.addEventListener("click", () => { r.remove(+el.dataset.rm); this.render(); });
    for (const el of this.root.querySelectorAll("select[data-pdir]")) el.addEventListener("change", () => { r.setProjDir(+el.dataset.pdir, el.value); this.render(); });
    this.wireKeyed();
    this.wireUnitAdd();
    const dl = $("#rc-dl");
    if (dl) dl.addEventListener("change", (ev) => { r.setDirectionLayer(ev.target.value); this.render(); });
    for (const el of this.root.querySelectorAll("[data-open]")) {
      el.addEventListener("click", (ev) => {
        ev.preventDefault();
        const u = r.units[+el.dataset.open];
        if (u.kind === "head") this.onOpenHead({ layer: u.layer, head: u.head });
        else if (u.kind === "expert") this.onOpenExpert({ layer: u.layer, expert: u.expert });
        else if (u.kind === "expert_neuron") this.onOpen({ layer: u.layer, n: u.expert * this.nFF(u.layer) + u.neuron });
        else this.onOpen({ layer: u.layer, n: u.neuron });
      });
    }
    $("#rc-chat").addEventListener("click", () => this.onChat());
    const sprm = $("#rc-sp-rm");
    if (sprm) sprm.addEventListener("click", () => { r.setSampling(null); this.render(); });
    this.wireAblate();
    $("#rc-export").addEventListener("click", () => this.export());
    if ($("#rc-nw")) $("#rc-nw").addEventListener("click", () => this.exportNw());
    $("#rc-lora").addEventListener("click", () => { this.lxOpen = !this.lxOpen; this.render(); });
    if (this.lxOpen) this.wireLx();
    const el = focus && this.root.querySelector(`#${CSS.escape(focus.id)}`);
    if (el) {
      el.focus();
      try { el.setSelectionRange(focus.a, focus.b); } catch { /* 数の欄はカーソルの位置を持たない */ }
    }
    if (tabFocus) this.root.querySelector(`#recipe-tabs [data-rtab="${tabFocus}"]`)?.focus();   // タブのフォーカスも戻す(キーで操作中)
  }

  // MoE の単位の名前(CHANGE-05 G)。add には「方向押し」の印、専門家全体は EXPERT パネルへ
  moeId(u, i) {
    const push = isPush(u) ? ` <span class="badge push" title="${t("書き込み方向の押し: 専門家が選ばれたかに関係なく、全トークンでこのニューロンの書き込み方向を足す(ニューロン押しではない)")}">${t("方向押し")}</span>` : "";
    if (u.kind === "expert_neuron") return `<a href="#" data-open="${i}" title="${t("くわしく見るで開く")}">L${u.layer} E${u.expert} N${u.neuron}</a>${push}${
      isGain(u) ? ` <span class="muted w">gain · ${t("選ばれたときだけ")}</span>` : ""}`;
    if (u.kind === "shared") return `<span class="mono">L${u.layer} S N${u.neuron}</span>${push} <span class="muted w">shared expert${isGain(u) ? " · gain" : ""}</span>`;
    return `<a href="#" data-open="${i}" title="${t("くわしく見るで開く")}">L${u.layer} E${u.expert}</a> <span class="muted w">${
      isRoute(u) ? t("route(ルーターのバイアスに足す)") : t("専門家全体 · gain(パッチ)")}</span>`;
  }

  // 射影の行(CHANGE-06、L33 H16 s15.4 @evil)。スライダーは強さ s(0〜30、1 で方向成分を消す、2 で反転)、方向の選択、
  // その層の射影が LoRA の階数 1 に畳めるか(層の中の方向が 1 種類なら rank 1、k 種類なら rank k)
  projRow(u, i) {
    const dirs = this.projDirections(), rank = this.r.projRank(u.layer, isProjN(u) || u.kind === "ffn");
    const opts = [...dirs, ...(u.direction && !dirs.includes(u.direction) ? [u.direction] : [])]
      .map((d) => `<option${d === u.direction ? " selected" : ""}>${esc(d)}</option>`).join("");
    const rk = rank === 1
      ? `<span class="badge rank1" title="${t("L{L} の射影のヘッドはどれも同じ方向なので、LoRA は階数 1 に畳める", { L: u.layer })}">rank 1</span>`
      : `<span class="badge rankk" title="${t("L{L} の射影のヘッドの方向が {n} 種類あるので、LoRA の階数は {n}(同じ方向なら 1 に畳める)", { L: u.layer, n: rank })}">rank ${rank}</span>`;
    return `
      <tr data-i="${i}" class="rc-proj"><td class="id">${this.inkling() ? `<span title="${esc(this.inklingTip(u.layer))}">L${u.layer} ${projWho(u).replace(":", " ")}${this.inklingMark(u.layer)}</span>`
        : `<a href="#" data-open="${i}" title="${t("くわしく見るで開く")}">L${u.layer} ${isProjW(u) ? u.kind : isProjN(u) ? `N${u.neuron}` : `H${u.head}`}</a>`}
        <span class="sg mono minus">${sLabel(u.s)}</span> <span class="mono">@</span><select class="rc-pdir" data-pdir="${i}" title="${t("射影する方向(gne direction の方向セット)")}">${opts}</select>
        ${rk}<button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="sl"><span class="muted">${PROJ.min}</span><input type="range" class="dose" min="${PROJ.min}" max="${PROJ.max}" step="${PROJ.step}" value="${u.s}" data-i="${i}" style="background:${projBG(u.s)}"><span class="muted">${PROJ.max}</span>
          <input type="number" min="-300" max="300" step="${PROJ.step}" value="${+(+u.s).toFixed(3)}" data-i="${i}" class="num" title="${t("値を直接入れる")}"></div>
        ${u.sDefault ? `<div class="note pp-warn rc-sdef">${esc(weakNote(u.sDefault))}</div>` : ""}</td></tr>`;
  }

  projLoraHTML() {
    const r = this.r;
    if (!r.projLora) return "";
    const base = r.projLora.split(/[\\/]/).pop();
    return `<div class="note rc-v2lora" title="${esc(r.projLora)}"><span class="badge rankk">CHiPS v2 LoRA</span> <span class="mono">${esc(base)}</span> (×${fmt(r.projLoraScale, 2)})
      <button type="button" class="small quiet" id="rc-pl-detach" title="${t("紐付けを外して、下のユニット一覧から通常の rank-1 LoRA を組み直す形に戻します")}">${t("紐付けを外す")}</button>
      <div class="muted">${t("チャット・eval・書き出し(LoRA・マージ)で、この b_orth / 多階数 LoRA をそのまま使います。全体の倍率反映には追従し、個別ユニットを編集すると自動で外れます。")}</div></div>`;
  }

  // 方向の層(own / base)の選択と、射影の説明(proj があるとき)
  projNote() {
    const r = this.r;
    const tip = r.keyed().length ? t("proj・keyed のユニットに当てる方向の層。その層 = そのユニットがある層の方向 r_L(own)、基準層 = 方向セットの基準層の r(base。gne direction score で記録した層)")
      : t("proj のユニットに当てる方向の層。その層 = そのヘッドがある層の方向 r_L(own)、基準層 = 方向セットの基準層の r(base。gne direction score で記録した層)");
    return `<div class="rc-ablate"><span class="muted" title="${tip}">${t("方向の層")}</span>
        <select id="rc-dl"><option value="own"${r.directionLayer === "own" ? " selected" : ""}>${t("その層")}</option><option value="base"${r.directionLayer === "base" ? " selected" : ""}>${t("基準層")}</option></select></div>
      ${r.projs().length ? `${noteHTML(t("射影 s: ヘッドが残差に書くベクトルのうち方向 r̂ に沿った成分だけを (1 − s) 倍にする(1 で消す、2 で反転、直交成分はそのまま)。LoRA で当てるので cvec には入りません。3 列チャットの − 列は s が負(その方向へ強める)。")
        + (this.postNorm() ? t("このモデルは出力のあとに正規化があるので、補正つき(既定)では書き込みから normalize(γ⊙r̂) を引きます。s=1 で残差の r̂ の成分がちょうど消え、s=2 で反転しますが、ほかの s では比例せず、r̂ 以外の向きへも動きます(副作用)。") : ""), "muted note")}` : ""}${
        r.directionLayer === "base" ? `${noteHTML(t("方向の層「基準層」は保存したレシピのファイルにだけ入ります(3 列チャットと「今のレシピで eval」はユニットの文字列を送るので、その層の方向で当てます)。"), "muted note")}` : ""}${
        r.loopEdits === "per_visit" ? `${noteHTML(t("このレシピは、1 回目と 2 回目に別々に当てる形(per_visit)です。保存したレシピのファイルには残りますが、3 列チャットと「今のレシピで eval」はユニットの文字列を送るので、両方の回に当てます。回ごとに当てた値は gne heads measure で、配れる形(両方の回に当てる形)には gne heads loop-merge で直します。"), "pp-warn note")}` : ""}`;
  }

  // 鍵つきの書き込みの行(CHANGE-07、L14 ffn keyed a+1.00 @方向 #鍵)。書き込み先・方向・鍵の選択(方向・鍵の「既定」は
  // レシピの default_direction・default_key)、α のスライダー(±3、1 で観測した平均差をそのまま書く、負で打ち消す)。
  // 鍵に無い層・書き込み先の食い違い・方向や鍵が無いことは行に印を出す(サーバでも BAD_RECIPE で断る)
  // 計算で作るニューロンの行: 中身(ニューロン・方向・鍵)は表示だけで、変えられるのは強さ α と「外す」
  // 取り除く形(!rm・!rmbase・!take<鍵>)は「取り除く」の印と、形と量の鍵の行を出す。量子化の倍率(!k4・!kauto)も同じ行に出す
  nwRow(u, i) {
    const a = +u.alpha;
    if (isNwMap(u)) {
      const ksm = u.kscale ? ` · k ${esc(String(u.kscale))}` : "";
      return `
      <tr data-i="${i}" class="rc-nw"><td class="id"><span class="mono">L${u.layer} map</span>
        <span class="badge keyed" title="${t("FiSH+: 場面のキーが開いた位置でだけ、MLP の入力から写像で作ったベクトルを書く(LoRA)。写像は gne nw map で作る(docs/fish-plus.md)")}">FiSH+</span>
        <button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="rc-kx muted mono" title="${t("写像の名前と、使う階数(成分 1 本にニューロン 2 個)。層・階数・強さは gne nw map-check で当てて測って決める")}">@${esc(u.direction || "—")} · ${u.rank ? t("階数 {r}", { r: +u.rank }) : t("階数は写像の全部")}${ksm}</div>
        <div class="sl"><span class="muted">−${KEYED.max}</span><input type="range" class="dose" data-i="${i}" min="${-KEYED.max}" max="${KEYED.max}" step="${KEYED.step}" value="${a}" style="background:${trackBG(a, KEYED.max)}"><span class="muted">+${KEYED.max}</span>
          <span class="sg mono ${a >= 0 ? "plus" : "minus"}">${aLabel(a)}</span>
          <input type="number" class="num" data-i="${i}" min="-100" max="100" step="${KEYED.step}" value="${+a.toFixed(3)}" title="${t("値を直接入れる")}"></div></td></tr>`;
    }
    const what = `L${u.layer} N${u.neuron}${u.pair !== null && u.pair !== undefined ? `+N${u.pair}` : ""}`;
    const form = u.pair !== null && u.pair !== undefined ? t("上限つき(2 個を組)") : u.key2 ? t("キー 2 つ") : t("キー 1 つ");
    const removes = !!(u.take || u.remove);
    const how = u.take ? `<span title="${t("取り除く量を、このキー(MLP の入力の空間)で位置ごとに当てる。入力の行 = 量のキー、出力の列 = −α·r̂(r̂ は方向の向き)。CHiPS のヘッドの分を場面で取り除くユニット(gne nw heads)の形")}">${t("取り除く形: 量のキー")} <span class="mono">${esc(u.take)}</span></span>`
      : u.remove === "part" ? `<span title="${t("キーが開いた位置で、その位置の方向の成分を α の割合だけ取り除く(!rm)")}">${t("取り除く形: その位置の成分")}</span>`
      : u.remove === "excess" ? `<span title="${t("キーが開いた位置で、中立の文での成分の平均(基準値)を超えた分だけを取り除く(!rmbase)")}">${t("取り除く形: 基準値を超えた分")}</span>` : "";
    const ks = u.kscale ? `<span title="${t("量子化の丸めへの倍率 k: 入力の行を 1/k、出力の列を k 倍にする(足す量は同じで、活性だけが 1/k になる)。auto は層の活性の大きさから決める(!k4・!kauto)")}">${t("量子化の倍率")} <span class="mono">k${esc(u.kscale)}</span></span>` : "";
    return `
      <tr data-i="${i}" class="rc-nw${removes ? " rc-nw-rm" : ""}"><td class="id"><span class="mono">${esc(what)}</span>
        <span class="badge keyed" title="${removes ? t("計算で作るニューロン: ニューロンを計算した重みで上書きし、キーが開いた位置でだけ方向の成分を取り除く(LoRA)") : t("計算で作るニューロン: ニューロンを計算した重みで上書きし、キーが反応する位置でだけ方向を書く(LoRA)")}">nw</span>${
        removes ? ` <span class="badge minus" title="${t("強さ α は取り除く割合の目安(1 で全部)")}">${t("取り除く")}</span>` : ""}
        <button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="rc-kx muted mono" title="${t("方向・キー・形は direction ビューの FiSH のタブ(か CLI・MCP の gne nw …)で決める(docs/fish.md)")}">@${esc(u.direction || "—")} #${esc(u.key || "—")}${u.key2 ? `&amp;${esc(u.key2)}` : ""} · ${esc(form)}</div>${
        how || ks ? `<div class="rc-kx rc-nwx muted">${[how, ks].filter(Boolean).join(" · ")}</div>` : ""}
        <div class="sl"><span class="muted">−${KEYED.max}</span><input type="range" class="dose" data-i="${i}" min="${-KEYED.max}" max="${KEYED.max}" step="${KEYED.step}" value="${a}" style="background:${trackBG(a, KEYED.max)}"><span class="muted">+${KEYED.max}</span>
          <span class="sg mono ${a >= 0 ? "plus" : "minus"}">${aLabel(a)}</span>
          <input type="number" class="num" data-i="${i}" min="-100" max="100" step="${KEYED.step}" value="${+a.toFixed(3)}" title="${t("値を直接入れる")}"></div></td></tr>`;
  }

  keyedRow(u, i) {
    const r = this.r, dirs = this.projDirections(), keys = this.keys().filter((k) => !k.error);
    const kname = u.key || r.defaultKey, dname = u.direction || r.defaultDirection;
    const kinfo = kname ? keys.find((k) => k.name === String(kname).replace(/~\d+$/, "")) : null;
    const warn = [];
    if (!dname) warn.push(t("方向がありません"));
    if (!kname) warn.push(t("キーがありません"));
    else if (!kinfo) warn.push(t("キー {k} が見つかりません", { k: kname }));
    else {
      if (!kinfo.layers.includes(u.layer)) warn.push(t("キー {k} に L{L} がありません(ある層: {ls})", { k: kname, L: u.layer, ls: kinfo.layers.join(",") }));
      if (kinfo.target !== keyedTarget(u)) warn.push(t("キーの書き込み先は {t} です", { t: kinfo.target }));
    }
    const opts = (xs, cur, def) => [`<option value=""${cur ? "" : " selected"}>${esc(def ? t("既定: {x}", { x: def }) : t("既定(なし)"))}</option>`,
      ...[...xs, ...(cur && !xs.includes(cur) ? [cur] : [])].map((x) => `<option${x === cur ? " selected" : ""}>${esc(x)}</option>`)].join("");
    const kinds = KEYED_KINDS.map((k) => `<option value="${k}"${k === u.kind ? " selected" : ""}>${k === "shared" ? "S" : k === "expert" ? "E" : k}</option>`).join("");
    return `
      <tr data-i="${i}" class="rc-keyed"><td class="id"><span class="mono">L${u.layer}</span>
        <select class="rc-kkind" data-kkind="${i}" title="${t("書き込み先: ffn = ffn_down、attn = attn_output、S = shared expert、E = 専門家 e(キーを作った書き込み先と同じにする)")}">${kinds}</select>${
          u.kind === "expert" ? `<input type="number" class="num rc-kexp" data-kexp="${i}" min="0" value="${esc(String(this.kexpDraft && this.kexpDraft.u === u ? this.kexpDraft.v : u.expert ?? 0))}" title="${t("専門家の番号")}">` : ""}
        <span class="badge keyed" title="${t("キーつきの書き込み: 入力の活性にキーが反応するときだけ方向を書く(LoRA)")}">keyed</span>
        <button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="rc-kx"><span class="mono">@</span><select data-kdir="${i}" title="${t("書き込む方向(gne direction の方向セットの r_L)")}">${opts(dirs, u.direction, r.defaultDirection)}</select>
          <span class="mono">#</span><select data-kkey="${i}" title="${t("キー(direction ビューの「キー」か gne direction key で作ったもの)")}">${opts(keys.map((k) => k.name), u.key, r.defaultKey)}</select>
          ${warn.map((w) => `<span class="badge warn">${esc(w)}</span>`).join(" ")}</div>
        <div class="sl"><span class="muted">−${KEYED.max}</span><input type="range" class="dose" min="-${KEYED.max}" max="${KEYED.max}" step="${KEYED.step}" value="${u.alpha}" data-i="${i}" style="background:${trackBG(u.alpha, KEYED.max)}"><span class="muted">+${KEYED.max}</span>
          <span class="sg mono ${u.alpha >= 0 ? "plus" : "minus"}">${aLabel(u.alpha)}</span>
          <input type="number" min="-100" max="100" step="${KEYED.step}" value="${+(+u.alpha).toFixed(3)}" data-i="${i}" class="num" title="${t("値を直接入れる")}"></div></td></tr>`;
  }

  // keyed の既定(方向・鍵)と説明
  keyedNote() {
    const r = this.r, dirs = this.projDirections(), keys = this.keys().filter((k) => !k.error).map((k) => k.name);
    const opt = (xs, cur) => [`<option value="">${t("なし")}</option>`,
      ...[...xs, ...(cur && !xs.includes(cur) ? [cur] : [])].map((x) => `<option${x === cur ? " selected" : ""}>${esc(x)}</option>`)].join("");
    return `<div class="rc-ablate rc-kdef" title="${t("@方向・#キーを「既定」にした keyed の行が使う方向とキー(保存するとレシピの default_direction・default_key)")}"><span class="muted">${t("keyed の既定")}</span>
        <span class="mono">@</span><select id="rc-kdd">${opt(dirs, r.defaultDirection)}</select>
        <span class="mono">#</span><select id="rc-kdk">${opt(keys, r.defaultKey)}</select></div>
      ${noteHTML(t("キーつきの書き込み a: 入力の活性 x にキー κ が反応する(キーの出力 ρ = κᵀx が大きい)ときだけ、方向 r_L を α·ρ 倍で書く(α = 1 で、観測した A − B の平均差をそのまま)。書き込みたくない位置では ρ ≈ 0 で何も足さない。LoRA で当てるので cvec には入りません。3 列チャットの − 列は α が負(打ち消す)。"), "muted note")}`;
  }

  // 「鍵つきの書き込み(keyed)を足す」: 鍵・その鍵の層・方向・α を選んで行を足す(保存した鍵があるときだけ)
  // --- ユニットの書き方で 1 つ足す(v0.10.1)。サーバーで書き方とこのモデルで当てられるかを確かめてから足す ---------------
  // @方向 を省いたときの方向: レシピの既定の方向、無ければ、射影・keyed の行がどれも同じ方向ならその方向
  impliedDirection() {
    if (this.r.defaultDirection) return { name: this.r.defaultDirection, from: "default" };
    const ds = [...new Set(this.r.units.filter((u) => isProj(u) || isKeyed(u)).map((u) => u.direction).filter(Boolean))];
    return ds.length === 1 ? { name: ds[0], from: "rows" } : null;
  }
  unitAddHTML() {
    const f = this.ua, d = this.impliedDirection();
    const tip = t("CLI の --unit と同じ書き方。例 14:H19:s4@NAME(ヘッドの射影)、9:attn:s1@NAME(注意の出力全体)、9:ffn:s1@NAME(MLP 全体)、12:N345:s2@NAME(ニューロン)、17:E25:N389:s4@NAME(専門家のニューロン、Inkling 2)、14:8949:+1(ニューロンを押す)。@NAME を省くと、レシピの既定の方向(無ければ、行の方向が 1 つだけならその方向)。射影の :sS を省くと強さ 1(始めの値で、弱いことが多い)");
    return `<div class="rc-uadd"><label class="muted" for="rc-ua" title="${esc(tip)}">${t("ユニットを足す")}</label>
      <input id="rc-ua" class="mono" size="24" spellcheck="false" autocomplete="off" placeholder="14:H19:s1${d ? "" : "@NAME"}" value="${esc(f.text)}" title="${esc(tip)}">
      <button class="small" id="rc-ua-go"${f.busy ? " disabled" : ""}>${t("レシピに足す")}</button>
      ${d ? `<span class="muted note">${esc(t("@ を省くと方向 {d}", { d: d.name }))}</span>` : ""}
      <div id="rc-ua-msg" class="note${f.msg && !f.msg.ok ? " ng" : ""}" role="status" aria-live="polite">${f.msg ? f.msg.html : ""}</div></div>`;
  }
  // サーバーの理由の code → 画面の言葉
  unitWhy(x) {
    const p = x.params || {}, srv = LANG === "ja" && x.message ? `(${esc(x.message)}${x.hint ? `。${esc(x.hint)}` : ""})` : "";
    const ex = t("例 14:H19:s4@NAME、9:attn:s1@NAME、12:N345:s2@NAME、17:E25:N389:s4@NAME");
    switch (x.code) {
      case "grammar": return `${esc(t("書き方を読めません: {s}", { s: x.spec || "" }))}${srv}<br>${esc(ex)}`;
      case "no_direction": return esc(t("方向がありません。最後に @方向の名前 を付けてください(このレシピには、省いたときに使う方向がありません)"));
      case "no_key": return esc(t("鍵がありません。#鍵の名前 を付けてください"));
      case "layer_range": return esc(t("層 {L} はこのモデルにありません(0〜{m})", { L: p.layer, m: p.max }));
      case "head_range": return esc(t("L{L} のヘッド {h} はありません(0〜{m})", { L: p.layer, h: p.head, m: p.max }));
      case "no_heads": return esc(t("L{L} にはヘッドがありません", { L: p.layer }));
      case "neuron_range": return esc(t("L{L} のニューロン {n} はありません(0〜{m})", { L: p.layer, n: p.neuron, m: p.max }));
      case "expert_range": return esc(t("L{L} の専門家 {e} はありません(0〜{m})", { L: p.layer, e: p.expert, m: p.max }));
      case "not_moe": return esc(t("L{L} は MoE の層ではないので、専門家の番号は使えません", { L: p.layer }));
      case "moe_neuron": return esc(t("L{L} は MoE の層です。専門家のニューロンは {L}:E<専門家>:N<番号> の形で書きます", { L: p.layer }));
      case "inkling_proj_only": return esc(t("Inkling 2 で当てられるのは方向成分の射影(L:Hh・L:attn・L:ffn・L:Ee:Nn の sS@方向)だけです"));
      case "no_such_map": return esc(t("写像 {d} がありません(gne nw map で作った写像の名前)", { d: p.name }));
      case "no_such_direction": return esc(t("方向 {d} がありません(gne direction か CHiPS で作った方向の名前)", { d: p.name }));
      default: return `${esc(t("このモデルでは当てられないユニットです"))}${srv}`;
    }
  }
  async addUnitText() {
    const f = this.ua, r = this.r, spec = f.text.trim();
    if (!spec || f.busy) return;
    const d = this.impliedDirection(), noAt = !/@/.test(spec);
    f.busy = true;
    let x;
    try {
      x = await postJSON("/api/recipe-unit", { spec, default_direction: d ? d.name : null, default_key: r.defaultKey || null });
    } catch (e) {
      x = { ok: false, code: "error", message: e.message };
    }
    f.busy = false;
    if (!x.ok) { f.msg = { ok: false, html: x.code === "error" ? esc(x.message || "") : this.unitWhy(x) }; this.render(); return; }
    const u = x.s_defaulted ? { ...x.unit, sDefault: "omitted" } : x.unit;
    if (!rowOk(u)) { f.msg = { ok: false, html: esc(t("この種類のユニットはレシピの欄では扱えません(CLI の --unit では使えます)")) }; this.render(); return; }
    const res = r.addUnit(u);
    if (res === "exists") {
      f.msg = { ok: false, html: esc(t("{u} はもうレシピにあります。強さは行のスライダーで変えられます", { u: x.label })) };
      this.render();
      return;
    }
    f.text = "";
    f.msg = { ok: true, html: `${esc(t("{u} を足しました。", { u: x.label }))}${noAt && d && (u.mode === "proj" || u.mode === "keyed")
      ? ` ${esc(d.from === "default" ? t("@ を省いたので、レシピの既定の方向 {d} を使いました。", { d: d.name }) : t("@ を省いたので、レシピの行の方向 {d} を使いました。", { d: d.name }))}` : ""}${
      x.s_defaulted ? ` <span class="pp-warn">${esc(weakNote("omitted"))}</span>` : ""} <span class="muted">${esc(t("ほかの部品と合わせると効き方が変わるので、返事を確かめて強さを調整してください"))}</span>` };
    this.onAdded();
  }
  wireUnitAdd() {
    const inp = this.root.querySelector("#rc-ua"), go = this.root.querySelector("#rc-ua-go");
    if (!inp || !go) return;
    inp.addEventListener("input", () => { this.ua.text = inp.value; });
    inp.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.isComposing) { ev.preventDefault(); this.addUnitText(); } });
    go.addEventListener("click", () => this.addUnitText());
  }

  keyedAddHTML() {
    const keys = this.keys().filter((k) => !k.error && (k.layers || []).length);
    if (!keys.length) return "";
    const dirs = this.projDirections(), f = this.ka || (this.ka = { key: "", layer: null, alpha: 1, direction: "" });
    let k = keys.find((x) => x.name === f.key);
    if (!k) { k = keys[0]; f.key = k.name; f.layer = k.layers[0]; }
    if (!k.layers.includes(f.layer)) f.layer = k.layers[0];
    if (!f.direction && !this.r.defaultDirection && dirs.length) f.direction = dirs.includes(f.key) ? f.key : dirs[0];
    const dopts = [`<option value=""${f.direction ? "" : " selected"}>${esc(this.r.defaultDirection ? t("既定: {x}", { x: this.r.defaultDirection }) : t("既定(なし)"))}</option>`,
      ...dirs.map((d) => `<option${d === f.direction ? " selected" : ""}>${esc(d)}</option>`)].join("");
    return `<details class="rc-kadd"${this.kaOpen ? " open" : ""}><summary class="muted note">${t("キーつきの書き込み(keyed)を足す")}</summary>
      <div class="rc-ablate"><span class="mono">#</span><select id="rc-ka-key" title="${t("キー")}">${keys.map((x) => `<option${x.name === f.key ? " selected" : ""}>${esc(x.name)}</option>`).join("")}</select>
        <span class="muted">${t("層")}</span><select id="rc-ka-L">${k.layers.map((L) => `<option value="${L}"${L === f.layer ? " selected" : ""}>L${L}</option>`).join("")}</select>
        <span class="muted mono" title="${t("キーの書き込み先")}">${esc(k.target)}</span>
        <span class="mono">@</span><select id="rc-ka-dir" title="${t("書き込む方向(gne direction の方向セットの r_L)")}">${dopts}</select>
        <span class="muted">α</span><input id="rc-ka-a" type="number" step="${KEYED.step}" value="${f.alpha}" class="num">
        <button class="small" id="rc-ka-go">${t("レシピに足す")}</button></div></details>`;
  }

  wireKeyed() {
    const r = this.r, $ = (s) => this.root.querySelector(s);
    const each = (sel, ev, fn) => { for (const el of this.root.querySelectorAll(sel)) el.addEventListener(ev, () => fn(el)); };
    each("select[data-kkind]", "change", (el) => { r.setKeyed(+el.dataset.kkind, { kind: el.value }); this.render(); });
    // 専門家の番号は欄から出たとき(change)に入れる(打つたびに並べ替えると行の番号がずれる)。入れかけの値は描き直しても残す
    each("input[data-kexp]", "input", (el) => { this.kexpDraft = { u: r.units[+el.dataset.kexp], v: el.value }; });
    each("input[data-kexp]", "change", (el) => {
      this.kexpDraft = null;
      const v = Number(el.value);
      if (Number.isInteger(v) && v >= 0) { r.setKeyed(+el.dataset.kexp, { expert: v }); this.render(); }
    });
    each("select[data-kdir]", "change", (el) => { r.setKeyed(+el.dataset.kdir, { direction: el.value || null }); this.render(); });
    each("select[data-kkey]", "change", (el) => { r.setKeyed(+el.dataset.kkey, { key: el.value || null }); this.render(); });
    const on = (sel, ev, fn) => { const el = $(sel); if (el) el.addEventListener(ev, () => fn(el)); };
    on("#rc-kdd", "change", (el) => { r.setDefaults({ direction: el.value }); this.render(); });
    on("#rc-kdk", "change", (el) => { r.setDefaults({ key: el.value }); this.render(); });
    on(".rc-kadd", "toggle", (el) => { this.kaOpen = el.open; });
    on("#rc-ka-key", "change", (el) => { this.ka.key = el.value; this.ka.layer = null; this.render(); });
    on("#rc-ka-L", "change", (el) => { this.ka.layer = +el.value; });
    on("#rc-ka-dir", "change", (el) => { this.ka.direction = el.value; });
    on("#rc-ka-a", "input", (el) => { if (Number.isFinite(+el.value)) this.ka.alpha = +el.value; });
    on("#rc-ka-go", "click", () => {
      const k = this.keys().find((x) => x.name === this.ka.key);
      if (!k) return;
      const { kind, expert } = targetKind(k.target);
      r.addKeyed({ layer: this.ka.layer, kind, expert, alpha: this.ka.alpha, direction: this.ka.direction || null, key: k.name });
      this.onAdded();
    });
  }

  // 倍率の行(ヘッド L21 H7 ×0.00、MoE の gain)。スライダーは倍率 k(−1〜3、1 が無介入)
  gainRow(u, i) {
    const id = isHead(u) ? `<a href="#" data-open="${i}" title="${t("くわしく見るで開く")}">L${u.layer} H${u.head}</a> <span class="muted w">${esc(this.headKind(u.layer))} · gain</span>`
      : this.moeId(u, i);
    return `
      <tr data-i="${i}" class="rc-gain${isHead(u) ? " rc-head" : " rc-moe"}"><td class="id">${id}<button class="small quiet rm" data-rm="${i}" title="${t("外す")}">×</button>
        <div class="sl"><span class="muted">${GAIN.min}</span><input type="range" class="dose" min="${GAIN.min}" max="${GAIN.max}" step="${GAIN.step}" value="${u.k}" data-i="${i}" style="background:${gainBG(u.k)}"><span class="muted">${GAIN.max}</span>
          <span class="sg mono ${u.k >= 1 ? "plus" : "minus"}">${kLabel(u.k)}</span>
          <input type="number" min="-4" max="8" step="${GAIN.step}" value="${u.k}" data-i="${i}" class="num" title="${t("値を直接入れる")}"></div></td></tr>`;
  }

  ablateHTML() {
    const a = this.r.ablate, dirs = this.directions();
    const opts = [`<option value="">${t("なし")}</option>`, ...dirs.map((d) => `<option${a && a.direction === d ? " selected" : ""}>${esc(d)}</option>`)];
    if (a && !dirs.includes(a.direction)) opts.push(`<option selected>${esc(a.direction)}</option>`);
    const sc = a ? a.scale : 1;
    return `<div class="rc-ablate" title="${t("方向の射影消去: 選んだ方向を残差に書き込む重みから消す(LoRA で当てる)。gne direction で作った方向を使う")}">
        <span class="muted">ablate</span><select id="rc-ab-dir">${opts.join("")}</select>${a ? `
        <span class="muted">${t("強さ")}</span><span class="sl"><input type="range" id="rc-ab-scale" min="0" max="1.5" step="0.05" value="${sc}"><span class="mono" id="rc-ab-scale-v">×${fmt(sc, 2)}</span></span>
        <span class="muted">${t("層")}</span>${layersInput("rc-ab-layers", { value: a.layers || "all", placeholder: "all" })}
        <span class="muted">${t("測った層")}</span><input id="rc-ab-from" type="number" min="0" value="${a.from_layer ?? ""}" placeholder="${t("既定")}" title="${t("どの層で測った方向を使うか(空なら gne direction --select で選んだ層)")}">` : ""}
      </div>${dirs.length || a ? "" : `<p class="muted note">${t("方向がありません(gne direction --contrast で作れます)")}</p>`}`;
  }

  // 射影の補正(v0.9.0): 出力のあとに正規化があるモデルで、射影(proj)か ablate があるときだけ出す。記録の無い古いレシピは、
  // 補正つきで当てていることを、このレシピを使っている間ずっと出す
  projCorrectionHTML() {
    const r = this.r;
    if (!this.postNorm() || (!r.projs().length && !r.ablate)) return "";
    const v = r.projCorrection === "none" ? "none" : "postnorm";
    const sel = `<div class="rc-ablate" title="${t("出力のあとに正規化があるモデルで、射影と ablate を、正規化を補正して当てるか(補正なしは v0.8.x と同じ計算。前に作って強さを調整したレシピを、前と同じ効き方で比べるとき)")}">
      <span class="muted">${t("射影の補正")}</span><select id="rc-pc"><option value="postnorm"${v === "postnorm" ? " selected" : ""}>${t("補正つき(既定)")}</option>
      <option value="none"${v === "none" ? " selected" : ""}>${t("補正なし(v0.8.x と同じ計算)")}</option></select></div>`;
    const old = r.projCorrection === "unrecorded"
      ? `<p class="note rc-pc-warn">${t("このレシピには射影の補正の記録がありません(v0.8.x までに作ったレシピ)。いまは補正つきで当てています(前の版では補正なし。同じ強さでも効き方が変わり、s=1 では強くなります)。前と同じ効き方にするには「補正なし」を選んでください。保存すると、選んでいる方で記録します。")}</p>`
      : "";
    return sel + old;
  }

  wireAblate() {
    const $ = (s) => this.root.querySelector(s);
    const pc = $("#rc-pc");
    if (pc) pc.addEventListener("change", (ev) => { this.r.setProjCorrection(ev.target.value); this.render(); });
    const cur = () => this.r.ablate || { direction: "", scale: 1, layers: "all", from_layer: null };
    $("#rc-ab-dir").addEventListener("change", (ev) => {
      const v = ev.target.value;
      this.r.setAblate(v ? { ...cur(), direction: v } : null);
      this.render();
    });
    const sl = $("#rc-ab-scale");
    if (!sl) return;
    sl.addEventListener("input", (ev) => { this.r.setAblate({ ...cur(), scale: +ev.target.value }); $("#rc-ab-scale-v").textContent = `×${fmt(+ev.target.value, 2)}`; });
    // 層・測った層は打つたびに入れる(欄から出る前に描き直しても消えないように)
    $("#rc-ab-layers").addEventListener("input", (ev) => this.r.setAblate({ ...cur(), layers: ev.target.value.trim() || "all" }));
    $("#rc-ab-from").addEventListener("input", (ev) => {
      const v = ev.target.value.trim();
      this.r.setAblate({ ...cur(), from_layer: v === "" ? null : +v });
    });
  }

  async save() {
    if (this.r.projCorrection === "unrecorded" && this.postNorm() && (this.r.projs().length || this.r.ablate)
        && !(await askConfirm(t("このレシピには射影の補正の記録がありません。いま当てている「補正つき」で記録して保存します(前の版とは効き方が違います)。前と同じ効き方で残すには、やめて「射影の補正」を「補正なし」にしてから保存してください。"), { ok: t("補正つきで保存") }))) return;
    const res = this.root.querySelector("#rc-result");
    const name = this.root.querySelector("#rc-name").value.trim();
    if (!/^[\w.-]+$/.test(name)) { res.innerHTML = `<p class="err">${t("名前は英数字・_・-・. だけにしてください")}</p>`; return; }
    this.r.name = name; this.r._save();
    try {
      const kd = this.r.keyed().length;                // keyed は省いた方向・鍵を省いたまま、既定を添えて保存する(CHANGE-07)
      const saved = await postJSON(`/api/recipes/${encodeURIComponent(name)}`, { units: this.r.specs(1, false), ablate: this.r.ablate, sampling: this.r.sampling,
                                                                   ...((this.r.projs().length || kd) && this.r.directionLayer !== "own" ? { direction_layer: this.r.directionLayer } : {}),
                                                                   ...(kd && this.r.defaultDirection ? { default_direction: this.r.defaultDirection } : {}),
                                                                   ...(kd && this.r.defaultKey ? { default_key: this.r.defaultKey } : {}),
                                                                   ...(this.r.loopEdits ? { loop_edits: this.r.loopEdits } : {}),
                                                                   ...(this.r.projLora ? { proj_lora: this.r.projLora, proj_lora_scale: this.r.projLoraScale } : {}),
                                                                   proj_correction: this.r.projCorrection });
      if (this.r.projCorrection === "unrecorded") this.r.projCorrection = "postnorm";   // 記録の無い古いレシピは「補正つき」で記録された
      this.r._save();
      await this.refreshSaved();                     // 一覧を描き直してから知らせる(描き直すと #rc-result も作り直される)
      this.root.querySelector("#rc-result").innerHTML =
        `<p class="muted note">${t("保存しました({path})", { path: esc((saved && saved.path) || `${name}.yaml`) })}</p>`   // 保存先はサーバが返す実際のパス(--root を指定していればその下)
        + (saved && saved.note ? `<p class="note pp-warn">${esc(saved.note)}</p>` : "");
    } catch (e) { res.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  // 計算で作るニューロン(nw)の LoRA の書き出し
  async exportNw() {
    const res = this.root.querySelector("#rc-result");
    const name = (this.root.querySelector("#rc-name").value.trim() || "recipe").replace(/[^\w.-]/g, "_");
    res.innerHTML = `<p class="muted note">${t("書き出し中…")}</p>`;
    try {
      const x = await postJSON("/api/nw/export", { units: this.r.nws().map((u) => nwSpec(u)), name });
      res.innerHTML = `<p class="note">${t("{file} を書き出しました", { file: `<a href="${esc(x.url)}" download="${esc(x.file)}">${esc(x.file)}</a>` })}</p>
        <p class="muted note">${t("llama.cpp で使う: {cmd}", { cmd: `<code>--lora ${esc(x.file)}</code>` })}</p>
        ${x.warnings && x.warnings.length ? `<p class="muted note">${x.warnings.map(esc).join("<br>")}</p>` : ""}`;
    } catch (e) { res.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  async export() {
    const res = this.root.querySelector("#rc-result");
    const verify = this.root.querySelector("#rc-verify").checked;
    const name = (this.root.querySelector("#rc-name").value.trim() || "recipe").replace(/[^\w.-]/g, "_");
    res.innerHTML = `<p class="muted note">${t(verify ? "書き出し中(llama.cpp で読み直して生成を比べる、数十秒)…" : "書き出し中…")}</p>`;
    try {
      const nk = this.r.keyed().length;                // keyed は cvec に入らない(サーバが警告に出す)
      const x = await postJSON("/api/export", { units: this.r.addSpecs(), name, verify, ...(nk ? { keyed: nk } : {}) });
      const a = document.createElement("a");                       // そのままダウンロードする
      a.href = x.url; a.download = x.file; document.body.appendChild(a); a.click(); a.remove();
      const norms = Object.entries(x.layer_norms).map(([L, v]) => `L${L} ${fmt(v, 1)}`).join(" · ");
      const v = x.verify;
      res.innerHTML = `<p class="note">${t("{file} を書き出しました", { file: `<a href="${esc(x.url)}" download="${esc(x.file)}">${esc(x.file)}</a>` })}${
          x.recipe_saved ? "" : `<br><span class="muted">${t("(レシピ自体は未保存。上の「保存」で保存先の recipes フォルダに残せます)")}</span>`}</p>
        <p class="muted note mono" title="${t("層ごとに残差へ足すベクトルの長さ(残差ノルムと同じ単位)")}">${t("足すベクトルの長さ")}: ${esc(norms)}</p>
        <p class="muted note">${t("llama.cpp で使う: + 列は {plus}、− 列は {minus}", { plus: `<code>--control-vector ${esc(x.file)}</code>`, minus: `<code>--control-vector-scaled ${esc(x.file)}:-1</code>` })}</p>${v ? `
        <p class="note">${v.match ? "✓" : "✗"} ${t(v.match ? "「{p}」の {n} トークン(+1 倍、greedy)で、gne がこのファイルを読み直した生成と llama-completion --control-vector の生成が一致"
          : "「{p}」の {n} トークン(+1 倍、greedy)で、gne がこのファイルを読み直した生成と llama-completion --control-vector の生成が不一致", { p: esc(v.prompt), n: v.n_tokens })}
          ${v.differs_from_baseline ? "" : t("(無介入と同じ出力: 効きが弱い)")}</p>
        <details open><summary class="muted note">${t("出力を比べる")}</summary><p class="muted note">gne: ${esc(v.ours)}</p><p class="muted note">llama.cpp: ${esc(v.theirs)}</p></details>` : ""}
        ${x.warnings && x.warnings.length ? `<p class="muted note">${x.warnings.map(esc).join("<br>")}</p>` : ""}`;
    } catch (e) { res.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  // --- LoRA・焼き込み(headproj_export のジョブ) -----------------------------------------------------------
  // ファイル名の既定(拡張子なし): レシピの名前(焼き込みは -headproj を付ける)。LoRA に入るのが keyed だけなら -keyed
  // (gne headproj export の既定の名前と同じ)
  lxDefaultStem() {
    const nm = (((this.root.querySelector("#rc-name") || {}).value || this.r.name || "headproj").trim().replace(/[^\w.-]/g, "_")) || "headproj";
    if (this.lxKeyedOnly()) return `${nm}-keyed`;
    return this.lx.bake ? `${nm}-headproj` : nm;
  }
  lxKeyedOnly() { return this.r.keyed().length > 0 && !this.r.heads().length && !this.r.projs().length; }
  // 書き換えたテンソルの型の既定: keyed を含むなら auto(テンソルごとに、元が Q8_0 なら Q8_0 のまま、それ以外は F16。
  // Q8_0 のままでは編集の 1 割以上が丸めに消えるテンソルだけ F16)、それ以外は Q8_0。auto は keyed を含むときだけ選べる
  // Inkling 2: 焼き込みの予定(型を変える層と、ファイル・VRAM の増え方の見込み)。正確な数はジョブの段の文と結果に出る
  inklingBakePlan(rq) {
    const ink = this.inkling() || {}, types = ink.down_types || [];
    const MIB = { NVFP4: 182.2, Q2_0: 91.1, Q8_0: 344.2, F16: 648.0 };
    const to = rq === "f16" ? "F16" : "Q8_0";
    const ffnL = [...new Set(this.r.units.filter((u) => u.mode === "proj" && u.kind === "ffn").map((u) => u.layer))].sort((a, b) => a - b);
    const expL = [...new Set(this.r.units.filter((u) => u.mode === "proj" && (u.kind === "ffn" || u.kind === "expert_neuron")).map((u) => u.layer))].sort((a, b) => a - b);
    const conv = rq === "keep" ? [] : expL;
    if (rq === "auto") {                                   // 自動: MLP 全体の部品の層は、書く前に測って決める
      const mx = ffnL.reduce((a, L) => a + (MIB[types[L]] ? MIB.Q8_0 - MIB[types[L]] : 0), 0);
      return ffnL.length
        ? t("焼き込みの予定: MLP 全体の部品がある層 {l} の専門家のテンソルは、元の型で書いて測り、方向に沿わない変化が小さければ元の大きさのまま、大きければ Q8_0(全部 Q8_0 なら +{m} MiB)。決まった予定はジョブの段の文と結果に出る(「予定を計算する」で書かずに見られる)",
          { l: ffnL.join("・"), m: mx.toFixed(0) })
        : t("焼き込みの予定: 専門家のテンソルは元の型・元の大きさのまま(attention の出力も、残った編集が 9 割を切らない限り元の型)");
    }
    if (!conv.length) return t("焼き込みの予定: 専門家のテンソルは元の型・元の大きさのまま(attention の出力も、残った編集が 9 割を切らない限り元の型)");
    const parts = conv.map((L) => { const ty = types[L] || "?"; const g = MIB[ty] ? MIB[to] - MIB[ty] : null;
      return `L${L} ${ty} → ${to}${g !== null ? ` (+${g.toFixed(0)} MiB)` : ""}`; });
    const tot = conv.reduce((a, L) => a + (MIB[types[L]] ? MIB[to] - MIB[types[L]] : 0), 0);
    return t("焼き込みの予定: {p}。ファイルと VRAM は合わせて約 +{m} MiB(書き換える専門家のテンソル)", { p: parts.join("、"), m: tot.toFixed(0) });
  }

  lxRequant() {
    if (this.inkling() || this.hadamard()) return this.lx.requant ?? "auto";   // Inkling 2・prism.hadamard: 既定は元の型・元の大きさ(auto)
    const nk = this.r.keyed().length;
    const rq = this.lx.requant ?? (nk ? "auto" : "q8_0");
    return rq === "auto" && !nk ? "q8_0" : rq;
  }

  lxHTML() {
    const f = this.lx, r = this.r, bake = f.bake, rq = this.lxRequant(), nk = r.keyed().length;
    const n = r.heads().length + r.projs().length + nk, nAdd = r.addSpecs().length;
    const dis = bake ? "" : " disabled";
    return `<div class="rc-lx">
      <div class="rc-lx-row"><span class="muted">${t("形式")}</span>
        <label title="${t("小さいファイル(同じ層・同じ方向のヘッドは階数 1 にまとまる)。llama.cpp では --lora で当てる。元のモデルはそのまま")}"><input type="radio" name="lx-kind" value="lora"${bake ? "" : " checked"}> ${t("LoRA アダプタ")}</label>
        <label title="${t("関係するテンソルだけ書き換えた GGUF を丸ごと作る。--lora なしでそのまま使える。モデルと同じくらいのディスクが要る")}"><input type="radio" name="lx-kind" value="bake"${bake ? " checked" : ""}> ${t("重みにマージする(GGUF)")}</label></div>
      <div class="rc-lx-row${bake ? "" : " off"}"><span class="muted" title="${t("空なら、いま読んでいるモデルにマージする。同じモデルの量子化していない GGUF(F16 / BF16)のパスを入れると、方向はこのモデルで作ったものを使い、そちらにマージする(GPU は使わない。少し誤差がある。LoRA 版との比較はできない)")}">${t("マージ先")}</span>
        <input id="lx-into" size="30" value="${esc(f.into)}" placeholder="${t("空ならいま読んでいるモデル")}" spellcheck="false"${dis}></div>
      <div class="rc-lx-row${bake ? "" : " off"}"><span class="muted" title="${t("書き換えたテンソルを何の型で書くか。Q8_0 は元より少し大きくなることがある、F16 はもっと大きい。下の「元の型に戻す」を使うとほぼ元の大きさ")}">${t("書き換えたテンソルの型")}</span>
        <select id="lx-requant"${dis || (f.via_f16 ? " disabled" : "")}>${this.hadamard() ? `<option value="auto"${rq === "auto" ? " selected" : ""}>${t("自動(元の型・元の大きさで書いて測り、編集が残らないか方向に沿わない変化が大きいテンソルだけ Q8_0)")}</option><option value="keep"${rq === "keep" ? " selected" : ""}>${t("いつも元の型")}</option>` : this.inkling() ? `<option value="auto"${rq === "auto" ? " selected" : ""}>${t("自動(元の型・元の大きさで書いて測り、編集が残らないテンソルと、方向に沿わない変化が大きい MLP 全体の層だけ Q8_0)")}</option><option value="keep"${rq === "keep" ? " selected" : ""}>${t("いつも元の型")}</option>`
          : nk ? `<option value="auto"${rq === "auto" ? " selected" : ""}>${t("自動(Q8_0 は元のまま、ほかは F16)")}</option>` : ""}<option value="q8_0"${rq === "q8_0" ? " selected" : ""}>Q8_0</option><option value="f16"${rq === "f16" ? " selected" : ""}>F16</option>${this.inkling() || this.hadamard() ? "" : `<option value="keep"${rq === "keep" ? " selected" : ""}>${t("元と同じ(F16・BF16 のモデル)")}</option>`}</select>
        <label title="${t("書き換えたテンソルを F16 で書いてから、llama-quantize で元の量子化の型に戻す(ファイルの大きさを元に近く保つ。低ビットの型は imatrix があると誤差が小さい)")}"><input type="checkbox" id="lx-viaf16"${f.via_f16 ? " checked" : ""}${dis}> ${t("元の量子化の型に戻す")}</label></div>
      ${bake && nk ? `<div class="rc-lx-row"><span class="muted note">${t("キーつきの書き込みを含むので、書き換えたテンソルの型の既定は「自動」: 元が Q8_0 のテンソルは Q8_0 のまま(F16 にすると計算方法が変わり、LoRA 版とかえってずれる)、それ以外は F16。Q8_0 のままでは編集の 1 割以上が丸めに消えるテンソルだけ F16(配るなら LoRA がおすすめ)")}</span></div>` : ""}
      ${bake && f.via_f16 ? `<div class="rc-lx-row"><span class="muted">llama-quantize</span><input id="lx-lq" size="28" value="${esc(f.llama_quantize)}" placeholder="${t("空なら GNE_LLAMA_QUANTIZE か PATH から探す")}" spellcheck="false">
        <span class="muted" title="${t("低ビットの型(IQ1・IQ2・IQ3_XXS)に戻すときは必須。空なら、モデルの隣の <モデル名>.imatrix.gguf / .imatrix.dat / imatrix.gguf を探して使う")}">imatrix</span><input id="lx-imatrix" size="22" value="${esc(f.imatrix)}" placeholder="${t("空ならモデルの隣を探す")}" spellcheck="false"></div>` : ""}
      <div class="rc-lx-row${bake && !f.into.trim() && !this.hadamard() ? "" : " off"}"><label title="${t("マージ版と LoRA 版で、方向への射影の値・最初のトークンの分布・最尤トークン・ppl が一致するかを確かめる(モデルを 2 回読むので時間がかかる)")}"><input type="checkbox" id="lx-verify"${f.verify ? " checked" : ""}${bake && !f.into.trim() ? "" : " disabled"}> ${t("LoRA 版と一致するか確かめる")}</label>
        ${bake && f.verify && !f.into.trim() ? `<span class="muted">${t("対照集合")}</span><input id="lx-contrast" size="24" value="${esc(f.contrast)}" placeholder="${t("空なら方向を作った対照集合")}" spellcheck="false">` : ""}</div>
      <div class="rc-lx-row"><span class="muted" title="${t("書き出すファイルの名前(拡張子なし)。空ならレシピの名前から作る。保存先は <root>/export/")}">${t("ファイル名")}</span>
        <input id="lx-file" size="26" value="${esc(f.file)}" placeholder="${esc(this.lxDefaultStem())}" spellcheck="false"><span class="muted mono">${bake ? ".gguf" : ".lora.gguf"}</span></div>
      <div class="rc-lx-row"><label title="${t("gne が書く記録(gne.* のメタデータ: レシピ・ヘッド・強さ・方向のキー、名前の印、横の .headproj.json)を入れない。人に渡すファイル用。書いたあと、メタデータに手元のパスが残っていないかも確かめる")}"><input type="checkbox" id="lx-strip"${f.strip ? " checked" : ""}> ${t("gne の記録(メタデータ)を入れない(人に渡す用)")}</label></div>
      ${bake ? "" : `<div class="rc-lx-row"><span class="muted" title="${t("LoRA のファイルの中の名前の欄(general.name)。空なら「元のモデルの名前 gain レシピの名前」、記録を入れないときは adapter")}">${t("名前の欄")}</span>
        <input id="lx-adname" size="26" value="${esc(f.adapterName)}" placeholder="${f.strip ? "adapter" : ""}" spellcheck="false"></div>`}
      ${r.projLora ? `<div class="rc-lx-row"><span class="muted note"><span class="badge rankk">CHiPS v2 LoRA</span> ${esc(r.projLora.split(/[\\/]/).pop())} (×${fmt(r.projLoraScale, 2)}) — ${t("紐付けた b_orth / 多階数 LoRA を使って書き出し・マージします")}</span></div>` : ""}
      <div class="rc-lx-row"><button class="main" id="lx-go">${t(bake ? "マージする" : "LoRA を書き出す")}</button>${bake && (this.inkling() || this.hadamard())
        ? ` <button class="small" id="lx-dry" title="${t("書かずに計算だけする: 型を変えるテンソルとその理由、元の大きさのまま書くテンソル、ファイルの増え方")}">${t("予定を計算する(書かない)")}</button>` : ""}
        <span class="muted note">${nk ? t("名前は上のレシピの名前(空なら headproj)。LoRA に入るユニット {n} 個(ヘッド {h}・キーつきの書き込み {k})", { n, h: n - nk, k: nk })
          : t("名前は上のレシピの名前(空なら headproj)。ヘッドのユニット {n} 個が入る", { n })}${nAdd ? ` · ${t("add のユニット {k} 個は入らない(cvec で書き出す)", { k: nAdd })}` : ""}${bake ? ` · ${t("マージはモデルを丸ごともう 1 つ書く(同じくらいのディスク・時間)")}` : ""}</span></div>
      ${bake && this.inkling() ? `<div class="rc-lx-row"><span class="muted note">${esc(this.inklingBakePlan(rq))}</span></div>` : ""}
      <div id="lx-result">${this.lxMsg ? this.lxMsg.html : ""}</div></div>`;
  }

  wireLx() {
    const $ = (s) => this.root.querySelector(s), f = this.lx;
    for (const el of this.root.querySelectorAll("input[name=lx-kind]")) el.addEventListener("change", () => { f.bake = el.value === "bake" && el.checked; this.render(); });
    const on = (sel, ev, fn) => { const el = $(sel); if (el) el.addEventListener(ev, fn); };
    on("#lx-requant", "change", (ev) => { f.requant = ev.target.value; this.render(); });
    if (this.inkling()) {                         // Inkling 2: 元の量子化の型に戻す・LoRA 版との比べは使えないので出さない
      for (const id of ["#lx-viaf16", "#lx-verify"]) {
        const el = this.root.querySelector(id);
        const box = el && el.closest("label");
        if (box) box.hidden = true;
      }
      const into = this.root.querySelector("#lx-into");                 // マージ先は出す(同じモデルの別の量子化)
      if (into && !this.root.querySelector("#lx-into-note")) {
        into.placeholder = t("空ならいま読んでいるモデル(別の量子化のパスも入れられる)");
        into.closest(".rc-lx-row").insertAdjacentHTML("afterend", `<div class="rc-lx-row" id="lx-into-note"><span class="muted note">${esc(t("マージ先(Inkling 2): 同じモデルの別の量子化の GGUF のパス。方向と部品はこのモデルで作ったもの、消す量はそのファイルの重みから作り直す。そのファイルが GPU やメモリに入らないときは、ここで動かして確かめることはできない"))}</span></div>`);
      }
    }
    on("#lx-viaf16", "change", (ev) => { f.via_f16 = ev.target.checked; this.render(); });
    on("#lx-lq", "input", (ev) => { f.llama_quantize = ev.target.value; });
    on("#lx-imatrix", "input", (ev) => { f.imatrix = ev.target.value; });
    on("#lx-verify", "change", (ev) => { f.verify = ev.target.checked; this.render(); });
    on("#lx-contrast", "input", (ev) => { f.contrast = ev.target.value; });
    useContrastList($("#lx-contrast"));                                  // 対照集合は同じ候補の一覧から選べる
    on("#lx-strip", "change", (ev) => { f.strip = ev.target.checked; });
    on("#lx-strip", "change", (ev) => { const el = this.root.querySelector("#lx-adname"); if (el) el.placeholder = ev.target.checked ? "adapter" : ""; });
    on("#lx-adname", "input", (ev) => { f.adapterName = ev.target.value; });
    on("#lx-file", "input", (ev) => { f.file = ev.target.value; });
    on("#lx-into", "input", (ev) => { f.into = ev.target.value; });   // 打つたびに入れる(描き直しても消えないように)
    on("#lx-into", "change", (ev) => {                   // 量子化していないモデルへ: 型は元のまま(keep)にし、比較はしない
      f.into = ev.target.value;
      if (f.into.trim() && f.requant !== "f16" && !this.inkling()) f.requant = "keep";   // Inkling 2: 型の選び方はそのまま(自動)
      this.render();
    });
    on("#lx-go", "click", () => this.runLx());
    on("#lx-dry", "click", () => this.runLx(false, true));
  }

  lxSet(html) { this.lxMsg = { html }; const el = this.root.querySelector("#lx-result"); if (el) el.innerHTML = html; }

  async runLx(overwrite = false, dry = false) {
    const f = this.lx, r = this.r;
    const name = ((this.root.querySelector("#rc-name") || {}).value || r.name || "headproj").trim().replace(/[^\w.-]/g, "_") || "headproj";
    const stem = (f.file.trim() || this.lxDefaultStem()).replace(/\.lora\.gguf$|\.gguf$/, "");
    if (!/^[\w.-]+$/.test(stem)) { this.lxSet(`<p class="err">${t("ファイル名は英数字・_・-・. だけにしてください")}</p>`); return; }
    const all = r.specs();                                  // keyed の省いた方向・鍵はレシピの既定で埋める
    const units = [...r.heads(), ...r.projs(), ...r.keyed()].map((u) => all[r.units.indexOf(u)]);
    const p = { units, name, bake: f.bake, file_stem: stem, overwrite, proj_correction: r.projCorrection };
    if (r.projLora) { p.proj_lora = r.projLora; p.proj_lora_scale = r.projLoraScale; }
    if (f.strip) p.strip_meta = true;
    if (!f.bake && f.adapterName.trim()) p.adapter_name = f.adapterName.trim();
    if ((r.projs().length || r.keyed().length) && r.directionLayer && r.directionLayer !== "own") p.direction_layer = r.directionLayer;
    if (f.bake) {
      if (f.via_f16) {
        p.via_f16 = true;
        if (f.llama_quantize.trim()) p.llama_quantize = f.llama_quantize.trim();
        if (f.imatrix.trim()) p.imatrix = f.imatrix.trim();
      } else p.requant = this.lxRequant();
      if (f.into.trim()) p.into = f.into.trim();
      else if (f.verify && !this.inkling() && !this.hadamard()) { p.verify = true; if (f.contrast.trim()) p.contrast = f.contrast.trim(); }   // Inkling 2・prism.hadamard: 送らない
      if (dry) p.dry_run = true;
    }
    this.lxSet(`<p class="muted note">${t("ジョブを投げています…")}</p>`);
    try {
      const j = await this.onRunJob("headproj_export", p);
      if (!j) { this.lxSet(`<p class="muted note">${t("やめました")}</p>`); return; }
      this.lxJobId = j.id;
      this.lxSet(`<p class="muted note">${t(dry ? "計算しています(書きません。下のジョブのバーに進み具合)" : f.bake ? "マージしています(下のジョブのバーに進み具合)。終わるとここに場所が出ます" : "書き出しています。終わるとここに場所が出ます")}</p>`);
    } catch (e) { this.lxSet(`<p class="err">${esc(e.message)}</p>`); }
  }

  // app.js の onJobFinished から(headproj_export)
  lxDone(j) {
    if (j.id !== this.lxJobId) return;
    if (j.status !== "done" && j.error && j.error.code === "FILE_EXISTS") {          // 同じ名前のファイルがある: 確かめてから上書き
      this.lxSet(`<p class="err">${esc(j.error.message)}</p><button class="small" id="lx-over">${t("上書きする")}</button>
        <span class="muted note">${t("別の名前にするなら、ファイル名を変えてもう一度押す")}</span>`);
      const b = this.root.querySelector("#lx-over");
      if (b) b.addEventListener("click", () => this.runLx(true));
      return;
    }
    if (j.status !== "done") { this.lxSet(`<p class="err">${t("失敗")}: ${esc((j.error && j.error.message) || j.status)}</p>${j.error && j.error.hint ? `<p class="muted note">${esc(j.error.hint)}</p>` : ""}`); return; }
    const x = j.result || {}, mb = (x.bytes || 0) / 1e6;
    if (Array.isArray(x.tensors)) { this.lxSet(hadamardBakeHTML(x)); return; }   // prism.hadamard の焼き込み(書いたか計算だけ)
    if (x.dry_run) {                                       // 書かずに計算だけ(Inkling 2): 予定と、テンソルごとの型・理由
      const rows = (x.modified || []).map((m) => {
        const fb = m.fallback || {}, why = fb.why === "off_direction"
          ? t("方向に沿わない変化 ÷ 消した成分 {v}(上限 {m})", { v: fmt(fb.off_over_removed, 2), m: fb.off_max })
          : fb.edit_kept !== undefined ? t("元の型では残る編集 {v}", { v: fmt(fb.edit_kept, 2) })
          : m.off_over_removed !== undefined ? t("方向に沿わない変化 ÷ 消した成分 {v}", { v: fmt(m.off_over_removed, 2) }) : "";
        return `${m.tensor} ${m.from}→${m.to}${why ? ` (${why})` : ""}`;
      });
      this.lxSet(`<p class="note">${t("書いていません(計算だけ)。書けば {g} GiB(元 {s} GiB)", { g: fmt((x.bytes || 0) / 2 ** 30, 2), s: fmt((x.bytes_src || 0) / 2 ** 30, 2) })}</p>
        ${x.growth ? `<p class="muted note">${esc(inkPlanText(x.growth, x.off_max))}</p>` : x.plan ? `<p class="muted note">${esc(x.plan)}</p>` : ""}
        ${x.growth && inkLoopNote(x.growth) ? `<p class="note">${esc(inkLoopNote(x.growth))}</p>` : ""}
        ${x.kept_note ? `<p class="note">⚠ ${esc(x.off_max !== undefined ? inkKeptNote(x.modified, x.off_max) : x.kept_note)}</p>` : ""}
        ${x.into ? `<p class="muted note">${t("マージ先: {f}", { f: esc(x.into) })}</p>` : ""}
        ${x.into && (x.carry_over || []).length ? `<p class="muted note">${carryText(x.carry_over)}</p>` : ""}
        ${rows.length ? `<p class="muted note mono">${esc(rows.join("\n")).replace(/\n/g, "<br>")}</p>` : ""}`);
      return;
    }
    const layers = Object.entries(x.proj_layers || {}).map(([L, v]) => `L${L}: ${t("階数 {r}", { r: v.rank })}`).join(" · ");
    const klayers = Object.entries(x.keyed_layers || {}).map(([L, v]) => `L${L} keyed: ${t("キー {k}", { k: (v.keys || []).join(", ") })} · ${t("階数 {r}", { r: v.rank })}`).join(" · ");
    const rqe = x.requant_error_max;
    const v = x.verify;
    const how = x.url ? t("llama.cpp で使う: {cmd}", { cmd: `<code>llama-server -m &lt;model&gt; --lora ${esc(x.path)}</code>` })
      : t("llama.cpp で使う: {cmd}", { cmd: `<code>llama-server -m ${esc(x.path)}</code>` });
    this.lxSet(`<p class="note">${x.url ? t("{file} を書き出しました", { file: `<a href="${esc(x.url)}" download="${esc(x.file)}">${esc(x.file)}</a>` })
        : t("{file} を書き出しました", { file: `<span class="mono">${esc(x.path)}</span>` })}(${fmt(mb, mb < 10 ? 2 : 0)} MB)</p>
      ${x.url ? `<p class="muted note mono">${esc(x.path)}</p>` : ""}
      ${x.growth ? `<p class="muted note">${esc(inkPlanText(x.growth, x.off_max))}</p>` : x.plan ? `<p class="muted note">${esc(x.plan)}</p>` : ""}
      ${x.growth && inkLoopNote(x.growth) ? `<p class="note">${esc(inkLoopNote(x.growth))}</p>` : ""}
      ${x.vram_note ? `<p class="note">⚠ ${esc(x.growth && x.vram_free_mb !== undefined && x.vram_free_mb !== null ? inkVramNote(x.growth, x.vram_free_mb) : x.vram_note)}</p>` : ""}
      ${x.kept_note ? `<p class="note">⚠ ${esc(x.off_max !== undefined ? inkKeptNote(x.modified, x.off_max) : x.kept_note)}</p>` : ""}
      ${x.into ? `<p class="muted note">${t("マージ先: {f}", { f: esc(x.into) })}</p>` : ""}
      ${x.into && (x.carry_over || []).length ? `<p class="muted note">${carryText(x.carry_over)}</p>` : ""}
      ${x.imatrix ? `<p class="muted note">${t(x.imatrix_auto ? "imatrix: {f}(モデルの隣で見つけたもの)" : "imatrix: {f}", { f: esc(x.imatrix) })}</p>` : ""}
      ${x.strip_meta ? `<p class="note">${(x.local_path_keys || []).length
        ? `⚠ ${t("gne の記録は入れていませんが、メタデータに手元のパスらしい文字列が残っています: {k}", { k: esc(x.local_path_keys.join(", ")) })}`
        : `✓ ${t("gne の記録は入れていません(手元のパスらしい文字列もメタデータに無し)")}`}</p>` : ""}
      ${layers ? `<p class="muted note mono">${esc(layers)}</p>` : ""}
      ${klayers ? `<p class="muted note mono">${esc(klayers)}</p>` : ""}
      ${rqe !== undefined && rqe !== null ? `<p class="muted note">${t("量子化し直しで丸めに消えた編集の割合(最大){p}%", { p: fmt(100 * rqe, 2) })}</p>` : ""}
      ${(x.modified || []).length ? `<p class="muted note">${t("書き換えたテンソル {n} 個", { n: x.modified.length })}: <span class="mono">${esc(x.modified.slice(0, 6).map((m) => `${m.tensor} ${m.from}→${m.to}`).join(", "))}${x.modified.length > 6 ? " …" : ""}</span></p>` : ""}
      ${v ? `<p class="note">${v.pass ? "✓" : "✗"} ${t("LoRA 版との比較: 最初のトークンの KL {kl}、最尤トークンの一致 {top}%、ppl の差 {ppl}%", { kl: Number(v.kl_first_token).toExponential(1), top: Math.round(100 * v.top1_match), ppl: fmt(v.ppl_diff_pct, 3) })}</p>` : ""}
      <p class="muted note">${how}</p>
      ${(x.warnings || []).length ? `<p class="muted note">${x.warnings.map(esc).join("<br>")}</p>` : ""}`);
  }
}

// マージ先(同じモデルの別の量子化)に焼き込んだときの、消す量(r̂ᵀW)の違いのまとめ(Inkling 2 の結果の carry_over)
// Inkling 2 の焼き込みの予定と注意を、結果の数(growth・modified)からこの画面の言葉で組み立てる(サーバーの文は日本語だけ)
function inkPlanWhy(x, offMax) {
  if (x.why === "off_direction") return t("方向に沿わない変化 ÷ 消した成分 {v} が上限 {m} を超える", { v: fmt(x.off_over_removed, 2), m: offMax });
  if (x.why === "edit_kept") return t("元の型では残る編集 {v}", { v: fmt(x.edit_kept, 2) });
  if (x.why === "imatrix") return t("imatrix の要る型");
  return "";
}

function inkPlanText(g, offMax) {
  const ts = (g && g.tensors) || [];
  const layer = (x) => x.tensor.split(".")[1];
  const conv = ts.filter((x) => x.to && x.to !== x.type);
  const stay = ts.filter((x) => x.whole_layer && x.to === x.type && x.off_over_removed !== undefined && x.off_over_removed !== null);
  const stayTxt = stay.length ? t("元の大きさのまま: {s}", { s: stay.map((x) => t("層 {l} の専門家 {ty}(MLP 全体の部品。方向に沿わない変化 ÷ 消した成分 {v}、上限 {m})",
    { l: layer(x), ty: x.type, v: fmt(x.off_over_removed, 2), m: offMax })).join(t("、")) }) : "";
  if (!conv.length) return stayTxt ? t("焼き込みの予定: どのテンソルも元の型・元の大きさのまま({s})", { s: stayTxt }) : t("焼き込みの予定: どのテンソルも元の型・元の大きさのまま");
  const convTxt = t("型を変える: {s}", { s: conv.map((x) => {
    const why = inkPlanWhy(x, offMax);
    const what = x.tensor.includes("ffn_down_exps") ? t("層 {l} の専門家 {a} → {b}", { l: layer(x), a: x.type, b: x.to })
      : t("層 {l} の attention の出力 {a} → {b}", { l: layer(x), a: x.type, b: x.to });
    return t("{w}(+{m} MiB{why})", { w: what, m: fmt(x.to_mib - x.from_mib, 0), why: why ? t("、") + why : "" });
  }).join(t("、")) });
  const mib = (g.bytes || 0) / 2 ** 20;
  return t("焼き込みの予定: {p}。ファイルと VRAM は合わせて {m} MiB", { p: [stayTxt, convTxt].filter(Boolean).join(t("。")), m: (mib >= 0 ? "+" : "") + fmt(mib, 0) });
}

function inkLoopNote(g) {
  const xs = ((g && g.tensors) || []).filter((x) => x.whole_layer && x.loop_layer && x.to === x.type);
  if (!xs.length) return "";
  return t("層 {l} の MLP 全体の部品は繰り返しの層にあり、元の大きさのまま書いたときの小さな方向に沿わない変化が {n} 回すべての段に効くので、焼き込んだファイルは、ほかの層より実行時の LoRA との違いが大きくなることがある(公開のひな形 1 つ・UD-IQ2_XXS で測った値: 方向 2 つで 3 回目の段に LoRA 自身の変化の 0.30 ほど、Q8_0 では 0.15。方向 1 つでは Q8_0 とほぼ同じ)。避けるには型を Q8_0 にする(書き換える専門家の層 1 つにつき NVFP4 +162 MiB・Q2_0 +253 MiB)",
    { l: xs.map((x) => x.tensor.split(".")[1]).join(t("・")), n: (g.loop && g.loop.passes) || 3 });
}

function inkKeptNote(recs, offMax) {
  const low = (recs || []).filter((m) => m.edit_kept !== undefined && m.edit_kept !== null && m.edit_kept < 0.9);
  const off = (recs || []).filter((m) => m.whole_layer && (m.off_over_removed || 0) > offMax && !low.includes(m));
  const out = [];
  const list = (xs, f) => xs.slice(0, 3).map(f).join(t("、")) + (xs.length > 3 ? t(" など") : "");
  if (low.length) out.push(t("書いた型では編集の 1 割以上が丸めに消えたテンソルがあります(残った編集: {w})", { w: list(low, (m) => t("{n}({ty})は {v}", { n: m.tensor, ty: m.to, v: `${Math.round(m.edit_kept * 100)}%` })) }));
  if (off.length) out.push(t("元の型のままでは、方向に沿わない変化 ÷ 消した成分が上限 {m} を超えたテンソルがあります({w})", { m: offMax, w: list(off, (m) => t("{n}({ty})は {v}", { n: m.tensor, ty: m.to, v: fmt(m.off_over_removed, 2) })) }));
  return out.length ? out.join(t("。")) + t("。型を自動(こうしたテンソルだけ Q8_0)にするか、LoRA で配ってください") : "";
}

function inkVramNote(g, free) {
  return t("焼き込むと VRAM が {g} MiB 増えます(書き換える専門家の層 {l})。いまの空きは {f} MiB です(いまのモデルと作業用の領域を載せたままの値)。焼き込んだ GGUF を読み込むときに GPU に収まらなければ、部品の層を減らすか、型を自動(元の大きさ)にしてください(書き換える専門家の層 1 つで Q8_0 は Q2_0 の層 +253 MiB・NVFP4 の層 +162 MiB)",
    { g: fmt((g.bytes || 0) / 2 ** 20, 0), l: `[${(g.expert_layers || []).join(", ")}]`, f: fmt(free, 0) });
}

function carryText(co) {
  const r = co.map((x) => x.norm_ratio), far = co.filter((x) => Math.abs(x.norm_ratio - 1) > 0.1);
  const head = t("消す量(r̂ᵀW)のこのモデルとマージ先の大きさの比 {lo}〜{hi}(部品 {n} 個)", { lo: fmt(Math.min(...r), 2), hi: fmt(Math.max(...r), 2), n: co.length });
  return far.length
    ? `${head}${t("。")}${t("1 から 1 割以上離れた部品(このモデルで決めた強さの効き方が変わる): {u}", { u: `<span class="mono">${esc(far.map((x) => `${x.unit} ${fmt(x.norm_ratio, 2)}`).join(", "))}</span>` })}`
    : `${head}${t("。")}${t("どの部品も 1 割以内")}`;
}

export { signed };
