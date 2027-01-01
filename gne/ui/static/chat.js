// NEURON の Chat タブ(別冊 §5.3)。writes = −d / 0 / +d の 3 列で押して生成(多ターン、SSE で逐次表示)、
// reads you = 文章を流して、このニューロンの活性をトークンごとに色で見る(§5.5 の 1 ニューロン版)。
// 会話の状態はブラウザが持ち、毎ターン列ごとの履歴をサーバに送る(サーバは状態を持たない)。
import { postJSON, postSSE } from "./api.js";
import { t as tr, tl } from "./i18n.js";             // t は会話のターンの変数名に使っているので tr
import { esc, tokHTML } from "./panels.js";
import { samplingLabel, scaledName } from "./recipe.js";
import { Mic } from "./mic.js";
import { askConfirm } from "./ui.js";

// 足す位置(when)。値はジョブ・CLI と同じ、表示は画面の言葉
const WHEN = [["all", "全位置"], ["gen", "生成中だけ"], ["assistant", "assistant の発話だけ"], ["skip-replies", "過去の応答以外"], ["after", "文字列が出てから"], ["ramp", "倍率を a から b へ"]];

// "14:8949:+1" → "L14 N8949 +1"、ヘッドの gain "21:H7:x0" → "L21 H7 ×0"、方向 "30:dir:NAME:+0.3" → "L30 dir:NAME +0.3"。
// MoE(CHANGE-05): "12:E37:N511:+0.8" → "L12 E37 N511 +0.8"、"12:E3:x0" → "L12 E3 ×0"、"12:E3:route:+2" → "L12 E3 route +2"、
// "12:S:N5:+0.5" → "L12 S N5 +0.5"
export const unitLabel = (spec) => {
  const pj = String(spec).match(/^(\d+):H(\d+):s([^@]+)(?:@(.+))?$/i);      // ヘッドの方向成分の射影(CHANGE-06)
  if (pj) return `L${pj[1]} H${pj[2]} s${+(+pj[3]).toFixed(4)}${pj[4] ? ` @${pj[4]}` : ""}`;
  const nw = String(spec).match(/^(\d+):(N\d+(?:\+N\d+)?):nw:a([^@#!]+)(.*)$/i);     // 計算で作るニューロン(mode: nw)
  if (nw) return `L${nw[1]} ${nw[2]} nw a${+(+nw[3]).toFixed(4)}${nw[4] ? ` ${nw[4]}` : ""}`;
  const p = spec.split(":"), last = p[p.length - 1], mid = p.slice(1, -1);
  const who = mid[0] === "dir" ? `dir:${mid.slice(1).join(":")}` : mid.map((x) => (/^\d+$/.test(x) ? `N${x}` : x)).join(" ");
  if (last.startsWith("x")) return `L${p[0]} ${who} ×${+(+last.slice(1)).toFixed(4)}`;
  const d = +last;
  return `L${p[0]} ${who} ${(d >= 0 ? "+" : "−") + +Math.abs(d).toFixed(4)}`;
};
const fmt = (x, d = 2) => (x === null || x === undefined || !Number.isFinite(+x) ? "—" : (+x).toFixed(d));

// サンプリングの型。値は gne/steer.py の SAMPLING_PRESETS と同じ。recipe = 読み込んだレシピの sampling、custom = 自由
const SP_PRESETS = {
  llama_server: { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, presence_penalty: 0 },
  common: { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: 0.9 },
};
const SP_FIELDS = [["temperature", "温度", 0.05], ["top_k", "top-k", 1], ["top_p", "top-p", 0.01], ["min_p", "min-p", 0.01],
                   ["presence_penalty", "presence", 0.1]];
const SP_KEY = "gne.chat.sampling";            // このブラウザに覚えておく(使えなければ覚えない)
const COLS_KEY = "gne.chat.single";            // 1 列(+ の列だけ)で話すか
const THINK_KEY = "gne.chat.showThinking";      // 思考の欄を開いて出すか(既定は閉じる)
const THINK_OPEN = "<think>\n", THINK_CLOSE = "\n</think>";

// 答えの前に思考を書くモデル(Inkling 2)の返事: サーバは思考を <think> … </think> で囲んで送る → {think, answer, open(まだ思考の途中)}
export function splitThink(text) {
  if (!text || !text.startsWith(THINK_OPEN)) return null;
  // 閉じは "</think>" で探す(Inkling 2 の表示は "\n</think>\n\n"、<think> の形のモデルは自分で書いた改行 + </think>)
  const close = THINK_CLOSE.trim(), i = text.indexOf(close, THINK_OPEN.length);
  if (i < 0) return { think: text.slice(THINK_OPEN.length), answer: "", open: true };
  return { think: text.slice(THINK_OPEN.length, i).replace(/\n$/, ""), answer: text.slice(i + close.length).replace(/^\s+/, ""), open: false };
}

export class ChatPanel {
  constructor({ recipe, onStatus, onAdded, plain, effortChoices, reasoningFirst, thinkInfo }) {
    this.reasoningFirst = reasoningFirst || (() => false);   // 答えの前に思考を書くモデル(Inkling 2): 応答の長さの既定を長くする
    this.thinkInfo = thinkInfo || (() => null);   // <think> の形のモデルの思考の切り替え({switch, default, effort_numeric}。無ければ null)
    this.thinking = null;                  // 思考あり(null = モデルの既定。テンプレートが既定で思考する形なら思考あり)
    this.recipe = recipe;
    this.plain = plain || (() => false);   // 介入できないモデル(Inkling 2): 無介入の 1 列だけで話す
    this.effortChoices = effortChoices || (() => null);   // チャットテンプレートの reasoning_effort の名前(使わないテンプレートは null)
    this.effort = "";                      // 思考の量(空 = テンプレートの既定)
    this.onStatus = onStatus || (() => {});
    this.onAdded = onAdded || (() => {});    // レシピに足したとき(app.js がレシピのパネルを開く。どの入口でも同じ)
    this.mode = "writes";
    this.target = "neuron";
    this.dose = 0.8;
    this.scale = 1.0;
    this.applied = null;               // 強さをレシピに反映した直後の取り消し用 { prev(元のレシピ), scale(元の強さ), after(反映の後の指定) }
    this.maxTokens = 128;
    this.spPreset = "greedy";          // greedy / llama_server / common / recipe / custom。列はどれも同じ seed で引く
    this.sp = { ...SP_PRESETS.common };  // custom の値
    this.seedFixed = false;            // seed を固定する(強さだけ変えて送り直したとき、違いが介入だけになる)
    this.seed = 1234;
    try {
      const d = JSON.parse(localStorage.getItem(SP_KEY) || "null");
      if (d) { Object.assign(this, { spPreset: d.preset || "greedy", sp: { ...this.sp, ...(d.sp || {}) }, seedFixed: !!d.seedFixed, seed: +d.seed || 1234 }); }
    } catch { /* 覚えていなくても使える */ }
    this.when = "all";                 // 足す位置(本体設計 §6.15): all / gen / assistant / skip-replies / after / ramp
    this.whenArg = "";                 // after の文字列、ramp の a-b
    this.turns = [];                   // [{ user, labels, replies: [], finish: [] }]
    this.neuron = null;                // { layer, n }
    this.busy = false;
    this.sid = null;
    this.readsText = "";
    this.readsOut = null;
    this.system = "";                  // system プロンプト(空なら無し)。音声で話すときは "Respond in text."(LFM3-Omni)
    this.draft = "";                   // 入力欄の文(描き直しても消えないように)
    this.mic = new Mic();              // 音声で話しかける(mic.js)
    this.micTimer = null;
    this.speak = false;                // 右の列の返事をブラウザの音声で読み上げる
    this.single = false;               // 1 列: レシピ(またはこのニューロンの +)を当てた返事だけを生成する
    try { this.single = localStorage.getItem(COLS_KEY) === "1"; } catch { /* 覚えていなくても使える */ }
    this.showThinking = false;         // 思考の欄を全部開いて出す(既定は閉じる。返事ごとに開ける)
    try { this.showThinking = localStorage.getItem(THINK_KEY) === "1"; } catch { /* 覚えていなくても使える */ }
  }

  // 列の数を切り替える。履歴は列ごとなので、会話があれば確かめてから消す
  async setSingle(on) {
    if (on === this.single || this.busy) return;
    if (this.turns.length && !(await askConfirm(tr("列の数を変えると、今の会話を消します。切り替えますか?")))) { this.render(); return; }
    this.single = on;
    this.turns = [];
    this.status = "";
    try { localStorage.setItem(COLS_KEY, on ? "1" : "0"); } catch { /* 置けなくても使える */ }
    this.render();
  }

  // NEURON パネルが別のニューロンを開いたとき。ニューロンを相手にした会話はやり直す
  setNeuron(L, n, detail) {
    if (!this.neuron || this.neuron.layer !== L || this.neuron.n !== n) {
      if (this.target === "neuron" && !this.busy) this.turns = [];
      this.readsOut = null;
    }
    this.neuron = { layer: L, n };
    this.detail = detail;
  }

  useRecipe() {
    this.target = "recipe"; this.mode = "writes";
    if (this.recipe.sampling) { this.spPreset = "recipe"; this.saveSp(); }      // レシピにサンプリングがあればそれで試す
  }

  saveSp() {
    try { localStorage.setItem(SP_KEY, JSON.stringify({ preset: this.spPreset, sp: this.sp, seedFixed: this.seedFixed, seed: this.seed })); } catch { /* 置けなくても使える */ }
  }

  // 今の型のサンプリングの値(greedy なら null)
  spValues() {
    if (this.spPreset === "greedy") return null;
    if (this.spPreset === "recipe") return this.recipe.sampling || SP_PRESETS.common;
    if (this.spPreset === "custom") return this.sp;
    return SP_PRESETS[this.spPreset] || SP_PRESETS.common;
  }

  samplingHTML() {
    const recipeSp = this.target === "recipe" && this.recipe.sampling;
    const opts = [["greedy", tr("サンプリングなし(greedy)")], ["llama_server", tr("llama-server の既定")], ["common", tr("よく使う設定")],
                  ...(recipeSp || this.spPreset === "recipe" ? [["recipe", tr("レシピの設定"), !recipeSp]] : []), ["custom", tr("自由")]];
    const v = this.spValues();
    const sel = `<span class="muted" title="${tr("greedy は毎回いちばん確率の高い語を選ぶ(同じ入力なら毎回同じ応答)。サンプリングは llama.cpp と同じ順番(presence penalty → top-k → top-p → min-p → 温度)で、3 列とも同じ乱数で引くので、違いは介入の違いだけ")}">${tr("サンプリング")}</span><select id="ch-sp">${
      opts.map(([k, label, dis]) => `<option value="${k}"${k === this.spPreset ? " selected" : ""}${dis ? " disabled" : ""}>${label}</option>`).join("")}</select>`;
    if (!v) return sel;
    const fields = SP_FIELDS.map(([k, label, step]) => `<span class="muted">${k === "temperature" ? tr(label) : label}</span><input class="sp-v" data-k="${k}" type="number" step="${step}" min="${k === "presence_penalty" ? -2 : 0}" value="${v[k]}">`).join("");
    return `${sel}</div><div class="ch-tools ch-sp">${fields}
      <label class="muted" title="${tr("固定すると、強さやレシピだけ変えて送り直したときに違いが介入だけになる。切ると毎回変える")}"><input type="checkbox" id="ch-seed-fixed"${this.seedFixed ? " checked" : ""}> ${tr("種を固定")}</label><input id="ch-seed" type="number" min="0" step="1" value="${this.seed}"${this.seedFixed ? "" : " disabled"}>
      ${this.target === "recipe" && this.spPreset !== "recipe" ? `<button class="small" id="ch-sp-to-recipe" title="${tr("このサンプリングをレシピに足す(レシピを保存するとファイルに入る)")}">${tr("レシピに足す")}</button>` : ""}`;
  }

  // 送る本文の sampling(greedy なら無し)。seed は固定か、毎回新しく引く
  samplingBody() {
    const v = this.spValues();
    if (!v) return { body: {}, label: "greedy" };
    const seed = this.seedFixed ? this.seed : Math.floor(Math.random() * 2 ** 31);
    return { body: { sampling: { ...v, seed } }, label: `${samplingLabel(v)} · seed ${seed}` };
  }

  // 列。cls は見た目(minus / 無介入 / plus)。1 列のときは plus の列だけ
  columns() {
    if (this.plain()) return [{ label: tr("0(無介入)"), units: [], cls: "" }];
    let cols;
    if (this.target === "recipe") {                // − 列はレシピ全体の符号を反転したもの(− のユニットだけ、ではない)
      const s = this.scale, pl = this.recipe.projLora, pls = this.recipe.projLoraScale || 1;
      cols = [{ label: tr("レシピ×({s})", { s: `−${fmt(s, 2)}` }), units: this.recipe.specs(-s), ablate: this.recipe.ablateAt(-s),
                ...(pl ? { proj_lora: pl, proj_lora_scale: +(pls * -s).toFixed(4) } : {}), cls: "minus" },
              { label: tr("0(無介入)"), units: [], cls: "" },
              { label: tr("レシピ×({s})", { s: `+${fmt(s, 2)}` }), units: this.recipe.specs(s), ablate: this.recipe.ablateAt(s),
                ...(pl ? { proj_lora: pl, proj_lora_scale: +(pls * s).toFixed(4) } : {}), cls: "plus" }];
    } else {
      const { layer: L, n } = this.neuron, d = this.dose, x = this.detail;
      const who = x && x.expert !== undefined && x.expert !== null ? `E${x.expert}:N${x.expert_neuron}` : n;   // MoE の層は L:Ee:Nn(方向押し)
      cols = [{ label: `−${fmt(d, 2)}`, units: [`${L}:${who}:-${d}`], cls: "minus" }, { label: tr("0(無介入)"), units: [], cls: "" },
              { label: `+${fmt(d, 2)}`, units: [`${L}:${who}:+${d}`], cls: "plus" }];
    }
    return this.single ? [cols[2]] : cols;
  }

  mount(el) {
    this.el = el;
    // 返事ごとの思考の欄の開け閉め(描き直しても保つ)。toggle は泡立たないので捕捉で受ける
    el.addEventListener("toggle", (ev) => {
      const d = ev.target;
      if (!d.matches || !d.matches("details.ch-think")) return;
      const c = d.closest(".ch-cell"), turn = c && this.turns[+c.dataset.t];
      if (turn) { turn.thinkOpen = turn.thinkOpen || {}; turn.thinkOpen[+c.dataset.c] = d.open; }
    }, true);
    this.render();
  }

  render() {
    if (!this.el) return;
    const d = this.detail, nR = this.recipe.units.length;
    const lens = [];
    if (d && d.sweep) lens.push(`${tr("語")} ${d.sweep.words.slice(0, 5).map(([w]) => esc(w)).join(" · ")}`);
    if (d && d.steer_lens) lens.push(`steer+ ${d.steer_lens.up.slice(0, 4).map(tokHTML).join("")}`);
    if (d && d.logit_lens) lens.push(`logit+ ${d.logit_lens.up.slice(0, 4).map(tokHTML).join("")}`);
    const seg = (name, items, cur) => `<span class="seg">${items.map(([v, t, dis]) =>
      `<button data-${name}="${v}"${v === cur ? ' class="on"' : ""}${dis ? " disabled" : ""}>${t}</button>`).join("")}</span>`;
    if (this.plain()) {                                    // Inkling 2: 反応を見る(中間のテンソルを読む)は使えない
      this.mode = "writes";
      if (!this.plainInit) { this.plainInit = true; if (this.maxTokens === 128) this.maxTokens = 1024; }   // 答えの前に思考を書くので長めに
    } else if (this.reasoningFirst()) {                    // Inkling 2 のレシピのチャット: 反応を見るは使えない。答えの前に思考を書くので長めに
      this.mode = "writes";
      if (!this.plainInit) { this.plainInit = true; if (this.maxTokens === 128) this.maxTokens = 1024; }
    } else if (this.thinkOn() && !this.thinkInit) {      // 思考ありの <think> の形のモデル: 答えの前に思考を書くので長めに
      this.thinkInit = true;
      if (this.maxTokens === 128) this.maxTokens = 1024;
    }
    this.el.innerHTML = `
      ${this.plain() ? `<p class="muted note">${esc(tr("レシピを当てずに 1 列で話します(思考は返事ごとに折りたたんで出します。「思考を表示」で全部開く)。レシピを当てて話すときは、レシピのタブの「会話する」から"))}</p>` : `
      <div class="ch-tools">${seg("mode", [["writes", tl("押して話す", "steer & chat")], ["reads", tl("反応を見る", "read a text")]], this.mode)}
        ${this.mode === "writes" ? seg("target", [["neuron", tr("このニューロン")], ["recipe", tr("レシピ({n})", { n: nR }), !nR]], this.target) : ""}</div>`}
      ${this.mode === "writes" ? this.writesHTML() : this.readsHTML()}
      ${lens.length && this.target === "neuron" ? `<div class="ch-lens">${lens.join("<span class='muted'> | </span>")}</div>` : ""}`;
    for (const b of this.el.querySelectorAll("[data-mode]")) b.addEventListener("click", () => { this.mode = b.dataset.mode; this.render(); });
    for (const b of this.el.querySelectorAll("[data-target]")) b.addEventListener("click", () => { this.target = b.dataset.target; this.render(); });
    if (this.mode === "writes") this.wireWrites(); else this.wireReads();
  }

  // --- writes ----------------------------------------------------------------------------------------
  writesHTML() {
    const cols = this.columns();
    const amount = this.target === "recipe"
      ? `${tr("強さ")} <button class="small" data-step="-0.25" title="${tr("小さく")}">▼</button><input id="ch-dose" type="number" step="0.25" value="${this.scale}"><button class="small" data-step="0.25" title="${tr("大きく")}">▲</button>${this.applyHTML()}`
      : `${tr("強さ")} <button class="small" data-step="-0.1" title="${tr("小さく")}">▼</button><input id="ch-dose" type="number" step="0.1" value="${this.dose}"><button class="small" data-step="0.1" title="${tr("大きく")}">▲</button>
         <span class="seg"><button class="on" title="${tr("rel(残差ノルムの中央値に対する大きさ)で足す")}">${tr("足す")}</button><button disabled title="${tr("活性を何倍にするやり方は、まだ使えません")}">×</button></span>${
          this.detail && this.detail.expert !== undefined && this.detail.expert !== null
            ? `<span class="badge push" title="${tr("MoE の専門家のニューロンの add は書き込み方向の押し(専門家が選ばれたかに関係なく全トークンに足す)。選ばれたときだけ効く gain は NEURON の ×0 / ×2 からレシピで試す")}">${tr("方向押し")}</span>` : ""}`;
    const turns = this.turns.map((t, ti) => `
      <div class="ch-user"><span class="muted">${tr("あなた")}</span> ${t.audio ? `🎤 <audio controls src="data:audio/wav;base64,${t.audio}"></audio><span class="muted note">${tr("{s} 秒の音声", { s: fmt(t.seconds, 1) })}</span> ` : ""}${esc(t.user)}${t.labels.join() !== cols.map((c) => c.label).join() ? `<span class="muted note">(${t.labels.map(esc).join(" / ")})</span>` : ""}${t.sp ? `<span class="muted note ch-sp-used">${esc(t.sp)}</span>` : ""}</div>
      <div class="ch-row">${t.replies.map((r, ci) => `<div class="ch-cell ${(t.cls || ["minus", "", "plus"])[ci] || ""}" data-t="${ti}" data-c="${ci}">${this.cellHTML(t, ci)}</div>`).join("")}</div>`).join("");
    const colSeg = `<span class="seg" title="${tr("3 列: −・無介入・+ を並べて比べる / 1 列: + の列(レシピありか、このニューロンを + で押した応答)だけで話す。1 列は生成が 3 分の 1 で、長い会話を試すのに向く")}">${
      [["3", tr("3 列")], ["1", tr("1 列")]].map(([v, l]) => `<button data-cols="${v}"${(this.single ? "1" : "3") === v ? ' class="on"' : ""}${this.busy ? " disabled" : ""}>${l}</button>`).join("")}</span>`;
    const plain = this.plain();
    return `
      <div class="ch-tools">${plain ? "" : colSeg + amount}<span class="muted">${tr("応答の長さ")}</span><input id="ch-max" type="number" min="1" max="2048" value="${this.maxTokens}">${
        this.thinkInfo() ? `<label class="muted" title="${tr("思考ありで話す(テンプレートの <think> を開く。履歴には答えだけを入れる)。既定はモデルの既定")}"><input type="checkbox" id="ch-thinking"${this.thinkOn() ? " checked" : ""}${this.busy ? " disabled" : ""}> ${tr("思考あり")}</label>` : ""}${
        plain || this.reasoningFirst() || this.thinkOn() ? `<label class="muted" title="${tr("答えの前に書く思考の欄を、全部の返事で開いて出す(既定は閉じる。返事ごとにも開ける)")}"><input type="checkbox" id="ch-think"${this.showThinking ? " checked" : ""}> ${tr("思考を表示")}</label>` : ""}
        <span class="muted"${plain ? ' hidden' : ""} title="${tr("足す位置: all = 全位置 / gen = 生成中だけ(プロンプトの理解を壊さない)/ assistant = assistant の発話だけ / skip-replies = 過去の応答以外(過去の応答は素のまま読む)/ after = 出力にその文字列が出てから / ramp = 倍率を a から b へ変える")}">${tr("足す位置")}</span><select id="ch-when"${plain ? " hidden" : ""}>${
          WHEN.map(([w, l]) => `<option value="${w}"${this.when === w ? " selected" : ""}>${tr(l)}</option>`).join("")}</select>${
          this.when === "after" || this.when === "ramp" ? `<input id="ch-when-x" size="8" value="${esc(this.whenArg)}" placeholder="${this.when === "after" ? tr("結論:") : "1.5-0.5"}">` : ""}</div>
      <div class="ch-tools">${this.samplingHTML()}</div>
      ${this.effortHTML()}
      <div class="ch-tools"><span class="muted">system</span><input id="ch-system" class="ch-system" value="${esc(this.system)}" placeholder="${tr("空なら無し(音声で話すなら Respond in text.)")}">
        <label class="muted" title="${tr("右の列の応答を、ブラウザの音声で読み上げる")}"><input type="checkbox" id="ch-speak"${this.speak ? " checked" : ""}> 🔊 ${tr("読み上げ")}</label></div>
      <div class="ch-log${this.single || plain ? " single" : ""}">
        <div class="ch-row ch-head">${cols.map((c) => `<div class="${c.cls}">${esc(c.label)}${c.proj_lora ? ` <span class="badge rankk">v2 LoRA</span>` : ""}${
          this.target === "recipe" && c.units.length ? `<div class="ch-units muted">${c.units.map((u) => `<span class="u">${esc(unitLabel(u))}</span>`).join(" · ")}</div>` : ""}</div>`).join("")}</div>
        ${turns || `<p class="muted note">${plain ? tr("無介入のモデルの応答だけを生成します。") : this.single ? tr("+ の列(レシピありか、このニューロンを + で押した応答)だけで話します。比べたいときは 3 列に切り替えてください。")
          : tr("同じ発話を 3 列で生成します(左から −、無介入、+)。返答は列ごとに別の履歴になります。")}</p>`}
      </div>
      <div class="ch-input"><textarea id="ch-text" rows="2" placeholder="${tr("メッセージ(Ctrl+Enter で送る)")}"${this.busy ? " disabled" : ""}>${esc(this.draft)}</textarea>
        <button class="main" id="ch-send"${this.busy ? " disabled" : ""}>${tr("送る")}</button><button id="ch-mic" class="${this.mic.recording ? "rec" : ""}" title="${tr("音声で話しかける(押して話し、もう一度押すと送る。入力欄の文も一緒に送る)")}"${this.busy ? " disabled" : ""}>${this.mic.recording ? `■ ${tr("止めて送る")}` : `🎤 ${tr("話す")}`}</button><button id="ch-stop"${this.busy ? "" : " disabled"}>${tr("止める")}</button><button id="ch-reset" title="${tr("会話を消して、最初から話す(どの列も)")}"${this.busy ? " disabled" : ""}>${tr("新しい会話")}</button></div>
      <div class="ch-status muted note" id="ch-status" role="status">${esc(this.status || "")}</div>`;
  }

  // 思考の量(チャットテンプレートの reasoning_effort)。テンプレートが使わないモデルでは出さない
  effortHTML() {
    const ch = this.effortChoices();
    if (ch === null || ch === undefined) return "";
    const ti = this.thinkInfo();
    if (ti && !this.thinkOn()) return "";                  // <think> の形のモデル: 思考の量は思考ありのときだけ
    const num = !ti || ti.effort_numeric;                  // 数(0〜0.99)を受けるテンプレートだけ数の欄を出す
    const title = num ? tr("チャットテンプレートに渡す思考の量(reasoning_effort)。空はテンプレートの既定。名前のほかに 0〜0.99 の数も書ける")
      : tr("チャットテンプレートに渡す思考の量(reasoning_effort)。空はテンプレートの既定");
    const field = ch.length
      ? `<select id="ch-effort">${[["", tr("テンプレートの既定")], ...ch.map((x) => [x, x])].map(([v, l]) => `<option value="${esc(v)}"${v === this.effort ? " selected" : ""}>${esc(l)}</option>`).join("")}</select>`
        + (num ? `<input id="ch-effort-num" size="5" placeholder="0〜0.99" value="${ch.includes(this.effort) ? "" : esc(this.effort)}">` : "")
      : `<input id="ch-effort-num" size="8" value="${esc(this.effort)}">`;
    return `<div class="ch-tools"><span class="muted" title="${title}">${tr("思考の量")}</span>${field}</div>`;
  }

  // 「この強さをレシピに反映」: いまの強さを各ユニットの強さに掛け込み、全体の強さを 1 に戻す(+ 列と同じレシピになる)。
  // 3 列のときは − 列の強さ(向きが反対)も反映できる。0 と 1 は反映しない(押せない理由を説明に出す。aria-disabled で選べるまま)
  applyHTML() {
    const s = this.scale, can = s > 0 && s !== 1, name = scaledName(this.recipe.name, s);
    const why = s === 0 ? tr("強さ 0 は反映できません(全部のユニットが無介入になる)") : tr("強さが 1 なので、反映しても変わりません");
    return ` <button class="small" id="ch-apply" aria-disabled="${can ? "false" : "true"}" title="${can
      ? tr("強さ ×{s} を各ユニットの強さに掛け込み、全体の強さを 1 に戻す(+ 列の応答と同じレシピになる)。レシピの名前は {name} にする(保存はレシピの「保存」で)", { s: +s.toFixed(3), name })
      : why}">${tr("この強さをレシピに反映")}</button>${!this.single && can
      ? ` <button class="small" id="ch-apply-minus" title="${tr("− 列の強さ ×−{s} を各ユニットの強さに掛け込む(向きが反対になる。− 列の応答と同じレシピになる)", { s: +s.toFixed(3) })}">${tr("− 列の強さを反映")}</button>` : ""}${this.applied
      ? ` <button class="small" id="ch-undo" title="${tr("反映する前のレシピと強さ ×{s} に戻す(1 回だけ)", { s: +this.applied.scale.toFixed(3) })}">${tr("反映を取り消す")}</button>` : ""}`;
  }

  async applyScale(sign) {
    const s = this.scale * sign;
    if (!(this.scale > 0) || this.scale === 1 || this.target !== "recipe") return;
    if (sign < 0 && !(await askConfirm(tr("− 列の強さ ×−{s} を反映すると、各ユニットの向きが反対になります(射影の強さ・dose・α の符号が変わり、gain は 1 の反対側になる)。反映しますか?", { s: +this.scale.toFixed(3) })))) return;
    const prev = this.recipe.applyScale(s);
    if (!prev) return;
    this.applied = { prev, scale: this.scale, after: JSON.stringify(this.recipe.specs(1, false)) };
    this.scale = 1;
    this.render();
    this.setStatus(tr("強さ ×{s} をレシピのユニット {n} 個に反映し、全体の強さを 1 に戻しました。名前を {name} にしました(変えてから「保存」で保存できます)", {
      s: +s.toFixed(3), n: this.recipe.units.length + (this.recipe.ablate ? 1 : 0), name: this.recipe.name }));
    this.onAdded();
  }

  async undoApply() {
    const a = this.applied;
    if (!a) return;
    if (JSON.stringify(this.recipe.specs(1, false)) !== a.after
        && !(await askConfirm(tr("反映の後にレシピが変わっています。取り消すと、その変更も消えます。取り消しますか?")))) return;
    this.recipe.undoScale(a.prev);
    this.scale = a.scale;
    this.applied = null;
    this.render();
    this.setStatus(tr("反映を取り消しました(強さ ×{s})", { s: +a.scale.toFixed(3) }));
    this.onAdded();
  }

  // 思考ありで話すか(<think> の形のモデル)。切り替えの無いモデルは false
  thinkOn() {
    const ti = this.thinkInfo();
    if (!ti) return false;
    return this.thinking === null ? !!ti.default : !!this.thinking;
  }

  // 返事の思考の欄を折りたたむか(Inkling 2 と <think> の形のモデル。<think> で始まる返事だけを分ける)
  foldable() { return this.reasoningFirst() || !!this.thinkInfo(); }

  cellHTML(t, ci) {
    const f = t.finish[ci];
    const badge = f === "length" ? `<span class="badge" title="${tr("max_tokens で打ち切り")}">${tr("打ち切り")}</span>` : f === "stopped" ? `<span class="badge">${tr("止めた")}</span>` : "";
    const cur = this.busy && t === this.turns[this.turns.length - 1] && this.activeCol === ci ? `<span class="caret">▍</span>` : "";
    const sp = this.foldable() ? splitThink(t.replies[ci]) : null;     // 思考の欄を分けるのは Inkling 2 と <think> の形のモデル(ほかはそのまま)
    if (!sp) return `${badge}<div class="txt">${esc(t.replies[ci])}${cur}</div>`;
    // 思考の欄は折りたたむ(返事ごとに開ける。「思考を表示」で全部開く)。見えるのは回答
    const n = (t.thinkTokens || {})[ci] || 0;
    const open = (t.thinkOpen || {})[ci] !== undefined ? t.thinkOpen[ci] : this.showThinking;
    const label = sp.open ? tr("思考中…({n} トークン)", { n }) : tr("思考({n} トークン)", { n });
    const cut = f === "length" && !sp.answer.trim() ? ` <span class="badge" title="${tr("回答の前に上限で切れた")}">${tr("回答なし")}</span>` : "";
    return `${badge}<details class="ch-think"${open ? " open" : ""}><summary class="muted">${label}${cut}</summary>`
      + `<div class="txt think">${esc(sp.think)}${sp.open ? cur : ""}</div></details>`
      + `<div class="txt">${esc(sp.answer)}${sp.open ? "" : cur}</div>`;
  }

  whenSpec() {
    if (this.when === "after") return this.whenArg ? `after:${this.whenArg}` : "all";
    if (this.when === "ramp") return `ramp:${this.whenArg || "1.5-0.5"}`;
    return this.when;
  }

  wireWrites() {
    const $ = (s) => this.el.querySelector(s);
    const dose = $("#ch-dose");
    if (dose) dose.addEventListener("change", () => {
      const v = Math.abs(+dose.value);
      if (Number.isFinite(v)) { if (this.target === "recipe") this.scale = v; else this.dose = v; }
      this.render();
    });
    const ap = $("#ch-apply"), apm = $("#ch-apply-minus"), un = $("#ch-undo");
    if (ap) ap.addEventListener("click", () => { if (ap.getAttribute("aria-disabled") !== "true") this.applyScale(1); });
    if (apm) apm.addEventListener("click", () => this.applyScale(-1));
    if (un) un.addEventListener("click", () => this.undoApply());
    for (const b of this.el.querySelectorAll("[data-step]")) {
      b.addEventListener("click", () => {
        const k = this.target === "recipe" ? "scale" : "dose";
        this[k] = Math.max(0, +(this[k] + +b.dataset.step).toFixed(3));
        this.render();
      });
    }
    $("#ch-max").addEventListener("change", (ev) => { this.maxTokens = Math.max(1, Math.min(2048, +ev.target.value || 128)); });
    const tk = $("#ch-thinking");
    if (tk) tk.addEventListener("change", (ev) => { this.thinking = ev.target.checked; this.render(); });   // 思考あり(次の発話から)
    const th = $("#ch-think");
    if (th) th.addEventListener("change", (ev) => {                 // 思考を表示: 全部の返事の思考の欄を開く・閉じる
      this.showThinking = ev.target.checked;
      for (const t of this.turns) t.thinkOpen = {};
      try { localStorage.setItem(THINK_KEY, this.showThinking ? "1" : "0"); } catch { /* 覚えなくても使える */ }
      this.render();
    });
    $("#ch-sp").addEventListener("change", (ev) => {
      const v = this.spValues();
      this.spPreset = ev.target.value;
      if (this.spPreset === "custom" && v) this.sp = { ...v };          // 今の値から自由に変える
      this.saveSp(); this.render();
    });
    for (const el of this.el.querySelectorAll(".sp-v")) {
      el.addEventListener("change", () => {                              // 値を変えたら「自由」に切り替える
        const n = +el.value;
        if (!Number.isFinite(n)) return;
        this.sp = { ...(this.spValues() || SP_PRESETS.common), [el.dataset.k]: el.dataset.k === "top_k" ? Math.max(0, Math.round(n)) : n };
        this.spPreset = "custom"; this.saveSp(); this.render();
      });
    }
    const sf = $("#ch-seed-fixed");
    if (sf) sf.addEventListener("change", (ev) => { this.seedFixed = ev.target.checked; this.saveSp(); this.render(); });
    const sd = $("#ch-seed");
    if (sd) sd.addEventListener("change", (ev) => { this.seed = Math.max(0, Math.floor(+ev.target.value || 0)); this.saveSp(); });
    const tor = $("#ch-sp-to-recipe");
    if (tor) tor.addEventListener("click", () => { this.recipe.setSampling(this.spValues()); this.spPreset = "recipe"; this.saveSp(); this.render(); this.onAdded(); });
    $("#ch-when").addEventListener("change", (ev) => { this.when = ev.target.value; this.render(); });
    const wx = $("#ch-when-x");
    if (wx) wx.addEventListener("change", (ev) => { this.whenArg = ev.target.value.trim(); });
    $("#ch-reset").addEventListener("click", async () => {
      if (this.turns.length && !(await askConfirm(tr("いまの会話を消して、最初から話しますか?")))) return;
      this.turns = []; this.status = ""; this.render();
      const ta = this.el.querySelector("#ch-text");
      if (ta) ta.focus();
    });
    for (const b of this.el.querySelectorAll("[data-cols]")) b.addEventListener("click", () => this.setSingle(b.dataset.cols === "1"));
    const text = $("#ch-text");
    text.addEventListener("input", () => { this.draft = text.value; });
    text.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) this.send(text.value); });
    $("#ch-send").addEventListener("click", () => this.send(text.value));
    $("#ch-mic").addEventListener("click", () => this.toggleMic());
    $("#ch-system").addEventListener("change", (ev) => { this.system = ev.target.value.trim(); });
    const ef = $("#ch-effort"), en = $("#ch-effort-num");
    if (ef) ef.addEventListener("change", () => { this.effort = ef.value; if (en) en.value = ""; });
    if (en) en.addEventListener("change", () => { this.effort = en.value.trim(); if (ef && this.effort) ef.value = ""; });
    $("#ch-speak").addEventListener("change", (ev) => { this.speak = ev.target.checked; if (!this.speak && window.speechSynthesis) speechSynthesis.cancel(); });
    $("#ch-stop").addEventListener("click", () => { if (this.sid) postJSON(`/api/steer/${this.sid}/stop`, {}); });
    const log = $(".ch-log");
    log.scrollTop = log.scrollHeight;
  }

  // 音声で話しかける: 1 回目で録音を始め、2 回目で止めて送る(入力欄の文があれば音声の後に添える)
  async toggleMic() {
    if (this.busy) return;
    if (!this.mic.recording) {
      try { await this.mic.start(); } catch (e) {
        this.setStatus(e.message === "no-mic" ? tr("このページではマイクを使えません(http://127.0.0.1 か localhost で開いてください)")
          : tr("マイクを使えませんでした: {e}", { e: e.name === "NotAllowedError" ? tr("許可されていません") : e.message }));
        return;
      }
      this.render();
      this.micTimer = setInterval(() => this.setStatus(tr("録音中… {s} 秒(もう一度押すと送る)", { s: fmt(this.mic.seconds(), 1) })), 200);
      return;
    }
    clearInterval(this.micTimer);
    this.micTimer = null;
    this.setStatus(tr("音声を変換しています…"));
    let r = null;
    try { r = await this.mic.stop(); } catch (e) { this.setStatus(`${tr("録音できませんでした")}: ${e.message}`); this.render(); return; }
    if (!r) { this.status = tr("録音できませんでした"); this.render(); return; }
    const el = this.el && this.el.querySelector("#ch-text");
    await this.send(el ? el.value : this.draft, r);
  }

  speakReply(text) {
    const sp = this.foldable() ? splitThink(text) : null;   // 思考の欄は読み上げない
    if (sp) text = sp.answer;
    if (!this.speak || !text || !window.speechSynthesis) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = /[\u3040-\u30ff\u4e00-\u9fff]/.test(text) ? "ja-JP" : "en-US";
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
  }

  async send(user, audio = null) {
    user = (user || "").trim();
    if ((!user && !audio) || this.busy) return;
    const cols = this.columns();
    const sp = this.samplingBody();
    const turn = { user, audio: audio ? audio.b64 : null, seconds: audio ? audio.seconds : null,
                   labels: cols.map((c) => c.label), cls: cols.map((c) => c.cls), replies: cols.map(() => ""), finish: cols.map(() => null),
                   sp: sp.label };
    this.draft = "";
    const prev = this.turns.slice();
    this.turns.push(turn);
    this.busy = true;
    this.activeCol = null;
    this.status = tr("GPU を待っています(ジョブが走っていればその切れ目まで)…");
    this.failed = false;
    this.render();
    const t0 = performance.now();
    // 音声の発話は input_audio の部品(base64 の WAV)。サーバはローカルのファイルを読まない
    const said = (t) => t.audio ? [{ type: "input_audio", input_audio: { data: t.audio, format: "wav" } }, ...(t.user ? [{ type: "text", text: t.user }] : [])] : t.user;
    const body = {
      max_tokens: this.maxTokens,
      ...sp.body,
      when: this.whenSpec(),
      ...(this.system ? { system: this.system } : {}),
      ...(this.effort !== "" && this.effortChoices() !== null && (!this.thinkInfo() || this.thinkOn()) ? { reasoning_effort: this.effort } : {}),
      ...(this.thinkInfo() ? { thinking: this.thinkOn() } : {}),
      columns: cols.map((c, ci) => ({
        label: c.label, units: c.units, ...(c.ablate ? { ablate: c.ablate } : {}),
        ...(c.proj_lora ? { proj_lora: c.proj_lora, proj_lora_scale: c.proj_lora_scale } : {}),
        ...(this.target === "recipe" ? { proj_correction: this.recipe.projCorrection } : {}),   // 射影の補正(v0.9.0)
        messages: [...prev.flatMap((t) => [{ role: "user", content: said(t) }, { role: "assistant", content: t.replies[ci] }]),
                   { role: "user", content: said(turn) }],
      })),
    };
    const cell = (ci) => this.el && this.el.querySelector(`.ch-cell[data-t="${this.turns.length - 1}"][data-c="${ci}"]`);
    const paint = (ci) => { const c = cell(ci); if (c) c.innerHTML = this.cellHTML(turn, ci); };
    this.lastWarn = null;
    try {
      await postSSE("/api/steer", body, (ev) => {
        if (ev.type === "start") this.sid = ev.id;
        else if (ev.type === "gpu") {
          this.waited = ev.waited_s;
          this.setStatus(tr("生成中(GPU を待った時間 {s} 秒)", { s: fmt(ev.waited_s, 1) }));
        } else if (ev.type === "column") { const old = this.activeCol; this.activeCol = ev.col; if (old !== null) paint(old); paint(ev.col); }
        else if (ev.type === "text") {
          turn.replies[ev.col] += ev.text;
          const st = this.foldable() ? splitThink(turn.replies[ev.col]) : null;
          if (st && st.open) { turn.thinkTokens = turn.thinkTokens || {}; turn.thinkTokens[ev.col] = (turn.thinkTokens[ev.col] || 0) + 1; }   // 生成中は断片の数(ほぼトークン数)
          paint(ev.col);
        }
        else if (ev.type === "end") {
          if (ev.text !== null) turn.replies[ev.col] = ev.text;
          if (ev.reasoning_tokens !== undefined && ev.reasoning_tokens !== null) { turn.thinkTokens = turn.thinkTokens || {}; turn.thinkTokens[ev.col] = ev.reasoning_tokens; }
          turn.finish[ev.col] = ev.finish;
          paint(ev.col);
        } else if (ev.type === "warn") { this.lastWarn = ev.warnings; this.setStatus(ev.warnings.join(" / ")); }
        else if (ev.type === "error") { this.status = `${tr("エラー")}: ${ev.error.message}`; this.failed = true; }
        else if (ev.type === "done") {
          if (!this.failed) {
            this.status = tr("{s} 秒で {n} 列を生成(うち GPU 待ち {w} 秒)", { s: fmt(ev.seconds, 1), n: cols.length, w: fmt(this.waited, 1) })
              + (this.lastWarn && this.lastWarn.length ? ` · ${tr("警告")}: ${this.lastWarn.join(" / ")}` : "");      // 警告は生成のあとも残す
            this.speakReply(turn.replies[turn.replies.length - 1]);
          }
        }
      });
    } catch (e) { this.status = `${tr("エラー")}: ${e.message}`; }
    this.busy = false;
    this.sid = null;
    this.activeCol = null;
    this.render();
  }

  setStatus(s) {
    this.status = s;
    const el = this.el && this.el.querySelector("#ch-status");
    if (el) el.textContent = s;
  }

  // --- reads you -------------------------------------------------------------------------------------
  readsHTML() {
    const o = this.readsOut;
    const mx = o ? Math.max(1, ...o.score.map(Math.abs)) : 1;            // 濃さはこの文章の中の最大(1 未満なら 1)に対する割合
    const toks = o ? o.tokens.map((t, i) => {
      const s = o.score[i], a = Math.min(1, Math.abs(s) / mx);
      const bg = s >= 0 ? `rgba(242,210,75,${(a * 0.85).toFixed(3)})` : `rgba(201,79,167,${(a * 0.85).toFixed(3)})`;
      return `<span class="rd-tok" style="background:${bg}" title="${tr("スコア {s} · 活性 {a}", { s: fmt(s, 3), a: fmt(o.act[i], 4) })}">${tokHTML(t).replace(/^<span class="tok">|<\/span>$/g, "")}</span>`;
    }).join("<wbr>") : "";
    const top = o ? o.tokens.map((t, i) => [Math.abs(o.score[i]), t, o.score[i]]).sort((a, b) => b[0] - a[0]).slice(0, 5) : [];
    const first = o ? `<span class="rd-tok first" title="${tr("先頭のトークン(注意の受け皿になりやすいので除く)")}">${tokHTML(o.first).replace(/^<span class="tok">|<\/span>$/g, "")}</span><wbr>` : "";
    const base = o && o.normalization === "text_p99" ? tr("文章の中の層内 p99(この層は活性統計が無い)") : tr("この層の基準(活性統計の q999)");
    return `
      <div class="ch-input"><textarea id="rd-text" rows="4" placeholder="${tr("文章を貼る(このニューロンがどこで光るかを見る)")}">${esc(this.readsText)}</textarea>
        <button class="main" id="rd-run">${tr("流す")}</button></div>
      <p class="muted note">${tr("スコア = 活性 ÷ {base}。濃さはこの文章の中の最大 |スコア|{mx}に対する割合(fires の地図の色は絶対値)。黄 = 正、赤紫 = 負。先頭のトークン(灰色)は除く。マウスを当てると値。", { base, mx: o ? ` (${fmt(mx, 1)})` : "" })}</p>
      <div class="rd-out">${first}${toks}</div>
      ${top.length ? `<p class="muted note">${tr("強い順")}: ${top.map(([, t, s]) => `${tokHTML(t)}${fmt(s, 2)}`).join(" ")}</p>` : ""}
      <div class="ch-status muted note" id="ch-status">${esc(this.readsStatus || "")}</div>`;
  }

  wireReads() {
    const t = this.el.querySelector("#rd-text");
    t.addEventListener("input", () => { this.readsText = t.value; });
    this.el.querySelector("#rd-run").addEventListener("click", async () => {
      if (!this.readsText.trim()) return;
      this.readsStatus = tr("流しています…");
      this.render();
      try {
        const { layer, n } = this.neuron;
        this.readsOut = await postJSON("/api/reads", { layer, neuron: n, text: this.readsText });
        this.readsStatus = tr("{n} トークン · 基準 {b}", { n: this.readsOut.tokens.length, b: this.readsOut.normalization });
      } catch (e) { this.readsStatus = `${tr("エラー")}: ${e.message}`; }
      this.render();
    });
  }
}
