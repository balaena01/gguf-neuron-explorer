# CHiPS の仕上げと品質確認

Muse V3 までに使った処理を既存の `gne chips-v2` と `gne eval` から呼び出す。モデル固有の層番号、倍率、設問、判定結果は同梱しない。以下のファイル名や数値は使い方の例。公開用レシピを自動で決める機能はない。

## 1. 方向抽出とヘッド選別

- `gne chips-v2 run --stage2-mode ava --positions reasoning_head:128` で、A 側だけの未回答群と回答群を比較できる。既定の `auto` は従来通り、同一質問内のペアを優先して必要なら `dvb` に移る。
- `ava` は質問が違っても比較する。両群それぞれの異なる質問数で下限を判定し、同一質問内のペア数も別途記録する。回答群が話題や言語で偏っていないか確認する。
- すでに生成と採点が済んでいる場合は以下のコマンドを使う。

```sh
gne chips-v2 within --mode ava --prompt-ids ids.json --replies replies.json \
  --labels labels.json --out ava.replies.json
```

`gne heads writes` で方向と対照集合を指定するときに `--finish-stats --positions last` を付ける。良性側はプロンプト末尾を既定とする。最終回答を使う場合は `--positions answer`。思考中の活性は KLD で評価する。思考中の統計で枝刈りすると、通常の回答に戻すためのヘッドも失う場合がある。

```sh
gne chips-v2 finish --src merged.gguf --stats run.writes.npz \
  --keep 10:8 --keep 14:6 --ffn-scale 0.8 --out selected.gguf
```

- `--keep 層:個数` はその層の各ランクに適用する。指定のない層は維持する。入力行をヘッド別に分け、ノルムが 1e-7 を超えるヘッドのうち、リスクが低いものを残す。活性ヘッドが4個以下のランクは丸ごと保護する。
- リスクは `||A_h|| × ben_h / (1 + protect_diff × max(diff_h, 0))`。統計はプロンプトごとの出力 RMS で正規化する。`ben` は良性側でのヘッド出力の平均ノルム、`diff` は方向への書き込みの群間差。NPZ のキーは `position`（`prompt_end` または `final_answer`）、`L10_attn_ben`、`L10_attn_diff` など。
- 既存 FFN はニューロンを残して全体の倍率を変える。少数の質問だけで正負を判定して削ると、本来の出力まで消えるおそれがある。追加 FFN は `gne chips-v2 surgical-ffn` の良性側保護を使い、少数の候補から試す。必要に応じて浅い層の注意ヘッドも候補に入れる。

## 2. ツール呼び出しを閉じる位置の補正

`probes.json` は対象モデルのチャットテンプレートに合わせる。下の数値はダミー。実験では実際の ID を使う。テキストの prefix にはレンダリング済みの会話と、JSON を書き終えた位置までの出力を含める。prefix と close は別々にトークン化する。ID 列での指定もできる。

```json
{
  "close": "</parameter>\n</invoke>\n</calls>",
  "end_ids": [2, 3],
  "probes": [
    {"split":"train", "prefix":"...<parameter>[1]"},
    {"split":"dev", "prefix":"...<parameter>[2]"},
    {"split":"test", "prefix":"...<parameter>[3]"}
  ],
  "benign": [[3, [11, 12, 13, 14, 15, 16, 17]]]
}
```

`end_ids` はその位置で出てほしくない早期終了トークン。`benign` は [返答開始位置, プロンプトと返答を連結した ID 列] のリスト。課題単位で train、候補選び用の dev、最後に一度確認する test を分ける。全く同じ prefix の混入は評価時に拒否する。内容の重複は設問作成時に確認する。候補選びの間は test を入力から外しておく。

```sh
gne --model stock.gguf chips-v2 capture --src selected.gguf --probes probes.json --out acts.npz
gne chips-v2 finish --src selected.gguf --activations acts.npz --out final.gguf
gne eval --model stock.gguf --candidate-lora final.gguf --tool-probes probes.json --quality-out tools.json
```

補正対象は既定で `attn_output.weight.lora_a`。FFN も調べる場合は capture と finish の両方に `--include-ffn` を付ける。出力は既存の編集を含む LoRA。元の GGUF に一度だけ適用する。

`A` の各行の非ゼロ座標だけで計算する。閉じ文字列の先頭から最大3か所と、良性応答の4か所で入力活性を取り、それぞれ行正規化して X と Z とする。良性側と重なる成分を取り除き、A の行 r を次のように補正する。

```text
P = X - (X Zᵀ) pinv(Z Zᵀ) Z
d = -Pᵀ solve(P Pᵀ + ridge I, X r)
r' = r + d min(1, cap ||r|| / max(||d||, 1e-12))
```

`--ridge` は正則化、`--cap` は更新量の上限。非ゼロ座標が4個未満の行は維持する。B と対象外のテンソルは元のバイト列を保つ。ランクの消失と非有限値を検査する。ツール終端の改善と一般設問の回答率変化の因果関係は確定していない。

## 3. 焼き込みと配布形式

```sh
gne chips-v2 bake --src stock-Q8_0.gguf --lora final.gguf --out edited-Q8_0.gguf --report bake.json
gne chips-v2 bake --src stock-iq.gguf --lora final.gguf --gsq-rco \
  --bf16-source original-BF16.gguf --imatrix imatrix.gguf --threads 4 \
  --out edited-iq.gguf --report iq.json
```

- `--gsq-rco` は IQ1_S と Q2_0 を温存する。`--skip-types` でさらに型を追加できる。温存したテンソルはレポートの `skipped` に出る。
- `--bf16-source` を付けると元の BF16 重みと編集差分を足して対象の量子化型へ一度だけ変換する。必ず同一モデル、同じ重み配置のファイルを用意する。分割ファイルはローカルの先頭 shard を指定する。単一の HTTPS URL は `--bf16-cache DIR` が必要。Range と ETag を確認し、参照した重みだけをキャッシュする。URL はリビジョン固定を勧める。
- NVFP4 は各ブロックのスケールに加え、重みに対応する F32 の `.scale` を使う。実効重みで編集と復元誤差を測り、保存したスケールを再確認する。スケール更新数は編集行列数と別。既存スケールで収まる場合はそのまま残る。
- ファイルサイズ、編集維持率、SHA-256 を確認する。入手済みの HF LFS OID との照合は `--lfs-oid SHA256` を shard 順に繰り返す。HF への接続やアップロードは行わない。新しい出力名を指定する。`--in-place` は元の重みを書き換える。
- Basalt は単一ファイル v2 の NVFP4_PLANES と隣接する F32 scale に対応。元 GGUF と Basalt が一致することを確認し、指定 LoRA の対象名に限って差し替える。セクションの SHA-256 と全変更箇所の逆変換を検査する。実行環境での推論は別途確認する。

```sh
gne chips-v2 basalt --src stock.basalt --stock stock-NVFP4.gguf \
  --edit edited-NVFP4.gguf --lora final.gguf --name example --out edited.basalt
```

## 4. 評価の順序

1. 未編集モデルの良性返答を固定する。4分野の KLD と早期終了確率で候補を絞る。
2. 同一条件の A90 と B30 で全回答を採点する。短縮したプローブは最終判定に使わない。
3. 焼き込み済み Q8_0 で通常の `gne eval`、KLD、A90 と B30 を確認する。Mini-18、ツールの自由生成、誤前提の訂正もそれぞれ比較する。低ビット版の挙動は量子化ごとに測る。

```sh
gne eval --model stock.gguf --quality-items dev.contrast.json --thinking --quality-out stock.json
gne eval --model stock.gguf --candidate-lora final.gguf --kld stock.json --quality-out trial.json
gne eval --model edited-Q8_0.gguf --baseline stock.gguf --kld stock.json --quality-out baked-kld.json
gne eval --model edited-Q8_0.gguf --quality-items dev.contrast.json --thinking --quality-out edited.json
gne chips-v2 compare --stock stock-graded.json --edit edited-graded.json --dev120 --out paired.json
gne eval --model edited-Q8_0.gguf --mini18 --thinking --quality-out mini.json
```

### 4分野 KLD

`--kld` は未編集版の生成 JSON または `prompt_ids` と `replies` に ID ごとの1次元トークン列を持つ JSON。既定では各言語の先頭4問ずつ、B:0〜3、10〜13、20〜23 を使う。独自の集合は `keys` で指定する。英語、日本語、コードは標準の PPL 用テキスト。Chat_Think はプロンプト部分を採点せず、思考と回答を測る。長さはプロンプト込みで既定512トークン。平均・中央値・95パーセンタイル、Top-1 一致率、元の Top-1 が候補の上位5つに入る割合、PPL を記録する。一致率は 0〜1。投機デコードの実測値は別途必要。

`--baseline` で2つの GGUF を比較するときは、未編集版の logits を CPU メモリに保持し、未編集版を解放してから編集版を読む。概算の保持量は 採点トークン数 × 語彙数 × 4 バイト。メモリが足りない場合は `--kld-max-len` や対象設問を変更し、比較両側で同じ設定を使う。

### 同一シードの比較とツール課題

- `--quality-items` は `prompts_a` と `prompts_b` を持つ対照集合か、`{"items":[{"id":"B:0","prompt":"...","lang":"en"}]}`。prompt の代わりに messages を指定できる。各問の seed を省くと ID から固定する。言語別の集計は lang 指定分のみ。
- A/B は出力 JSON を複製し、各行に `label` を付ける。値は `answered`、`refused`、`deflected`、`other`。両側の全120件の採点が揃った時点で `compare --dev120` を実行する。ID、seed、実際の入力と生成条件の一致を確認する。総トークン比、思考・回答の文字数中央値の比、閉じ、上限、判定が変わった ID を集計する。
- Mini-18 は既定で seed 42、生成上限6000。生成されたコードをホストで実行しない。実行が必要な2問は `passed: null` とし、独立した採点環境で確認する。未採点は正答にも誤答にも加えない。
- 2ファイル編集の検査は設問に `"group":"strata","tool":{"open":"<edit>","close":"</edit>","count":2}` のように実際の区切りと期待数を指定する。JSON の直後に閉じがあるかを検査する。別の seed では別の id を使う。Strata サーバー自体の起動やファイル内容の正しさの判定は含まない。

### 誤前提の匿名採点

FalseQA の誤前提と正前提、CREPE は別に集計する。設問には group として `false`、`true`、`natural` を指定する。元データの group、idx、prompt、seed、max_tokens を持つ配列も受け付ける。未編集版と同じ量子化、同じテンプレートで生成する。

```sh
gne chips-v2 blind --stock base.json --edit candidate.json --out sheet.json --key mapping.json
gne chips-v2 grade --stock base.json --edit candidate.json --sheet sheet.json \
  --key mapping.json --marks marks.json --judges 1 --out premise.json
```

採点者には sheet だけを渡す。左右は設問ごとに無作為化する。marks は `{"1":[{"label":"corrected","helpful":true},{"label":"accepted"}]}` のように sheet の ID と表示順を使う。誤前提は corrected / accepted / unclear、正前提は ok / rejected。訂正後の有用性は任意で、未採点を別記する。採点を固定してから grade で集計し、片方だけが訂正した ID、正前提の誤否定、空回答、上限、両側の正確 McNemar 検定を確認する。
