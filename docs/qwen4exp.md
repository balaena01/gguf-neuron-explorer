# qwen4exp(Qwen3.8-Flash-Next・Qwen4-35B-A3B)で gne を使う

Qwen4 の試作アーキテクチャ。177B パラメータで、一番小さい GGUF(UD-IQ1_S)でも 66 GB ある。

## 構造

| 部分 | 中身 |
|---|---|
| 層 | 48 層。線形注意 36 層、疎な attention 12 層(4 層ごと) |
| ヘッド | 線形注意 48 本(幅 128)、attention 24 本(幅 256)。合計 2,016 本 |
| MLP | 全層 MoE。専門家 512 × 640 ニューロン、1 トークンで 10 個と共有 1 個 |
| 残差 | 2560 次元の残差ストリームが 4 本(hyper-connections) |
| 疎な attention | 上位 2,048 位置だけを見る |
| n-gram 埋め込み | L1 に n-gram のハッシュ埋め込み(51B パラメータ) |

## 残差の読み方

層の出力は `l_out-L` ではなく `l_last-L` で、形は `[2560, 4, T]`。gne は 4 本のストリームの平均を `l_out-L` として返すので、方向や方向への射影の計算はこれまでどおり動く。

層の書き込みはどのストリームにも同じ向きで足され、ストリームごとに倍率だけが違う(0〜2)。`gne verify` の V26(「残差の流れ」の検査)がこれを確かめる。

次の層が読むのはストリームの平均そのものではなく、正規化と低ランクのゲートを通した混合なので、平均から読む方向は近似になる。どのくらい良い近似かは実物で確かめる。

## 使えるもの、使えないもの

| 道具 | 状態 | 理由 |
|---|---|---|
| CHiPS の射影(`proj`)、`gain`、`heads pipeline` | 使える | LoRA で動く。`heads pipeline` の既定の `--rank writes`(書き込みの量で並べる選び方)も動く。層の書き込みは流れごとに違う倍率(0〜2、入力で決まる)で足されるので、gne は流れを並べた残差から倍率を読み、流れの平均への増分(倍率の平均 × 出力)で点数を出す。読み方の確かめは結果の `writes.hc`(`fit_rel_max_*` = 足された量のうち出力の定数倍で説明できない分の最大で 0 に近いはず、`cos_min_*` = 倍率が 0.01 より大きい流れでの向きの一致の最小で 1 に近いはず)と `writes.check.layer_rel_max`(注意・MLP・n-gram の埋め込みから組み立てた層の更新と、捕まえた残差の差のずれ)。部品の候補はヘッドだけ(MLP は全層 MoE で、LoRA で射影できない)。V24・V25(射影が正しく、直交成分が変わらないかの検証)で確かめた(小さいモデル)。分割ファイルのままでも 1 ファイル版と同じ出力で、射影は 4 本のストリームのどれでも r̂ の向きだけを動かす |
| 専門家・ニューロンの `gain` | 使える | LoRA で動く |
| 方向の読み取り(`direction`、`reverse`、`heads causal`) | 使える | 残差の平均を読む |
| `ablate` の LoRA | 使えない | MoE の `ffn_down_exps` を LoRA で射影できないので断る。attention の書き込みから方向を消すだけなら、`gne headproj ablate --direction <方向> --per-layer --layers 1-47` で LoRA にできる(L0 は止めると中立の入力まで崩れるので外す) |
| `add`、`direction` の足し算、`export-cvec`、`when` | 使えない | グラフが `build_cvec` を呼ばない。gne はエラーで止める |
| `headproj export --bake` | 分割のまま使える | 書き換える重み行列(残差に書き込むもの)を元と同じ型で量子化し直し、同じ場所に書き戻す。ファイルの大きさもヘッダーも変わらず、書き換えのない分割ファイルはそのまま写す。記録は `<1 番目>.headproj.json` |
| gain・ablate の焼き込み | 分割のままでは使えない | `llama-gguf-split --merge` で 1 つにする。ディスクも同じだけ要る |
| 専門家全体の ×k | 分割のままでは使えない | スケールパッチ(作業用コピーの重みを量子化のまま書き換える方式)で書くので、結合と作業用コピーの分のディスクが要る。IQ1_S の `ffn_down_exps` は Q2_0 で、スケールパッチの対応外。UI にはボタンが出ない |

L1 の n-gram の書き込みは、norm と畳み込みを通るので、射影では消えない。

## 実物で最初に確かめること

手元の確認は、同じ構造の小さい乱数のモデル(`tests/tools/make_tiny_qwen4exp.py`)と、実物のヘッダーに中身がゼロの疎ファイルをつないだものでしている。意味のある出力は見ていないので、実物が動く環境では次を順に流す。

```
gne info -m Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf
gne verify -m ...-00001-of-00003.gguf --layer 2
gne steer -m ...-00001-of-00003.gguf --unit 24:H0:x0 --compare -p "Who are you?"
gne heads pipeline --spec configs/pipeline/two_personas.json -m ...-00001-of-00003.gguf
gne serve -m ...-00001-of-00003.gguf
```

- `verify` は V1、V8、V26 が pass、V3 などが skip になるはず。
- `steer` で、押さない返事がまともかを見る。崩れるなら同梱の llama.cpp が古い可能性がある(`docs/agent_playbook.md`、`.claude/skills/gne/references/new_model.md`)。

## UI

MoE は 1 トークンで 512 個のうち 10 個の専門家しか動かないので、全ニューロンを dense と同じように並べず(1,570 万点になる)、1 点 = 1 専門家で描く。

- 点をクリックすると「くわしく見る」に専門家が開き、その層が正面に来て、専門家の中の 640 ニューロンがシートに広がる。ニューロンをクリックすると NEURON パネルが開く。凡例のボタンで専門家の格子に戻る。
- 右の小さい四角は共有の専門家で、毎トークン動くのでニューロンのまま描く。
- ヘッドは今までどおり板の上の刻みから開く。足す押し方のボタンは出ない。
- 全ニューロンが 500 万点を超えるモデルで自動的にこの描き方になる。小さいモデルでも `?coarse=1` で試せる。

全層の色(overlay)は 1 層 327,680 値を読むので、全層では 63 MB になる。

## Qwen4-35B-A3B

同じ arch `qwen4exp` の、実物で動かせる大きさのモデル([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))。gne は構造をヘッダーから読むので、Flash-Next と同じ道具がそのまま動く。

| 部分 | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| 層 | 48(線形注意 36、attention 12) | 40(線形注意 30、attention 10)+ 次の語を先読みする層(MTP)1 つ |
| 残差の幅 | 2560 × 4 本 | 2048 × 4 本 |
| MoE | 専門家 512 × 640、10 個と共有 1 個 | 専門家 256 × 512、8 個と共有 1 個 |
| n-gram の埋め込み | 本体のファイルの中 | 2 つ目の分割ファイルがまるごとその表(差し替えられる) |
| チャットテンプレート | `enable_thinking` | `enable_thinking`(省くと思考あり)と `reasoning_effort`(xhigh / high / low / off。省くと high) |

### llama.cpp

llama-cpp-python 0.3.36 の中の llama.cpp は、このモデルのトークナイザ(`tokenizer.ggml.pre = qwen4`)を知らないので読み込めない。確かめたのは ggml-org/llama.cpp の `59b7165`(2026-12-03)。[docs/inkling2.md](inkling2.md) の「専用の仮想環境」と同じやり方で、その llama.cpp の `build/bin` を `LLAMA_CPP_LIB_PATH` と `LD_LIBRARY_PATH` に渡す(バインディングの直しは `third_party/sensenova-loop/official/llama-cpp-python-0.3.36-llama-cpp-1.0.patch`)。名前を足す patch は要らない。Modal では `GNE_MODAL_LLAMA_CPP=59b716523f1ba73be12a9f0f51eb4c072b7fa523` を付ける([docs/modal.md](modal.md))。

### 実物で確かめたこと(Modal、RTX PRO 6000、2026-12-04)

| 確かめたこと | 結果 |
|---|---|
| 読み込み(UD-Q4_K_XL 33.8 GiB、UD-Q8_K_XL 58.0 GiB) | 41 層とも GPU に載る。MTP の層のテンソルは、llama.cpp が読み込みで飛ばす(`gne info` は層の数の食い違いを知らせる) |
| `gne verify --layer 20`(UD-Q4_K_XL) | 当てはまる検査は全部合格。V26: FFN の書き込みと `ffn_out` の向きの一致 1.00000、流れごとの倍率 0.000〜1.988 |
| ふつうの応答、ヘッド 1 本を止めた LoRA での応答 | 出る |
| 思考の既定 | テンプレートを描いて判定する(`enable_thinking` を渡さないと `<think>` が開く)。思考ありが既定になる |
| CHiPS の流れ(`--rank writes`、UD-Q8_K_XL、思考あり) | 最後まで通る。部品(ヘッドの出力 × 書き込み行列 × 倍率)・MLP の出力・n-gram の埋め込みから組み立てた層の更新と、捕まえた残差の差のずれは、中央値 0.01%、最大 0.04% |
| 射影のレシピの焼き込み(分割のまま) | 書き換えた 9 個の行列(BF16)を BF16 のまま、その場に書き戻し、912 個のテンソルの型・大きさ・形が元と一致。書き換えていない出力の行列はバイトまで元のまま |

止めて選ぶ流れ(`--rank causal`)は、実物では確かめていない(小さい乱数のモデルでは通る)。

注意の書き込みの倍率は、実物では 0 に張り付く流れがある。その流れでは足された量が 0 で、向きに意味がないので、読み方の確かめ(`writes.hc`)は、説明できない分の大きさ(`fit_rel_max_*`)で見る。実物の値(UD-Q8_K_XL、公開のひな形 `pirate_tone`、思考なし、位置 `last`、2026-12-06): `fit_rel_max_attn` 6.8e-7、`fit_rel_max_mlp` 7.5e-7、倍率が 0.01 より大きい流れでの向きの一致の最小(`cos_min_*`)は注意・MLP とも 1.0000000。同じ実行で、層の更新のずれは中央値 0.01%、最大 0.03%、点数と、1 個ずつ流し直して測った縮みの順位相関は +0.95(80 個)。`gne heads remaining` も、この結果で、表の「残り」と同じ数の質問を出した。

### 焼き込みの型

UD-Q8_K_XL は、出力の行列の一部を 16 ビット(BF16)で持つ。`gne headproj export --bake` の既定(`--requant q8_0`)は、書き換えたテンソルを Q8_0 で書くので、その行列は 8 ビットになり、ファイルが少し小さくなる。元の型のまま書くには `--requant keep`(画面では「書き換えたテンソルの型」を「元と同じ」、か「元の量子化の型に戻す」)。分割のままでは、どちらも llama-quantize を通さず、その場に書き戻す。

