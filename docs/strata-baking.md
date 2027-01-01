# `.strata` パックへの CHiPS LoRA 同サイズ焼き込み・検証手順

[Strata](https://github.com/Niko1221/Strata) の `.strata` 形式（v1.2 / v3.1）に対し、GGUF 用に作った CHiPS LoRA（`.lora.gguf`）を **ファイルサイズ不変 (`delta = +0 bytes`)** でインプレース焼き込みし、公式監査・Hugging Face 公開・実機エンジン動作確認まで行うための再現手順書。

初出の実績: `NemoChonk-Nano-95B-A7B-Preview`（`Ultra` 50.70 GB / `Compact` 38.15 GB）。

---

## 1. 全体像

CHiPS は残差ストリームへ書き込む固定トランク（Attention / GDP 出力、Shared Expert 出力、Latent MoE 出口等）のみを編集し、ルーテッド MoE エキスパート本体は触らない。`.strata` ではこれらの固定トランクがすべて **Section 1** に格納されているため、次の最小変更で完結する。

1. **Section 1 の対象テンソルだけ**を元の量子化形式・同じバイト長でインプレース上書きする。
2. **先頭 16 KiB ヘッダー内の Section 1 SHA-256（32 バイト）だけ**を再計算して書き換える。
3. Section 0（マニフェスト）、Section 2（事前確率等）、Section 3（エキスパート目次）、Section 4（ルーテッド MoE 本体）、Section 5（コーデック自己診断ベクタ）は **1 バイトも変更しない**。
4. `SHA256SUMS.txt` を更新し、Strata 公式監査スクリプト（`--strict --verify-sha256`）を通してから公開する。

未変更の Section 4（全体の 8〜9 割）がバイト完全一致のまま残るため、Hugging Face の `hf_xet` チャンク重複排除が効き、50 GB 超のパックでもアップロードが数分で終わる。

---

## 2. `.strata` コンテナのバイナリ仕様（v1.2 / v3.1）

公式リポジトリ `Niko1221/Strata` の `tools/*_pack_audit.py` と `engine/src/<arch>/` を必ず最新確認する。基本レイアウトは以下の通り。

| オフセット | サイズ | 内容 |
|---|---:|---|
| `0x0000` | 8 B | マジック `b"STRATA\x00\x01"` |
| `0x0008` | 14 B | `<IHHHHH`: `flags`, `profile`, `num_sections (6)`, `tile_layout_id`, `part_index`, `part_count` |
| `0x0020` | 64 B × 6 | セクション表（`s = 0..5`）。各エントリは `<QQ32sIIQ`: `(file_offset, byte_length, sha256_32B, section_id, section_flags, reserved)` |
| `0x01A0` | 32 B | `companion_sha256`（複数パート分割 `-01.strata` / `-02.strata` 時のみ使用） |
| `0x4000`〜 | 16 KiB 単位 | 各セクション本体（ページ境界 `16384 B`、Section 1 内の各テンソルは `256 B` アライン） |

### 6 セクションの役割

| ID | 役割 | CHiPS 焼き込みでの扱い |
|---:|---|---|
| 0 | ZSTD 圧縮された JSON マニフェスト（`trunk_tensors`, 層 ID, 各種フラグ等） | **無変更**（オフセット・サイズ・形式が変わらないため） |
| 1 | 固定トランク（Attention / Linear Attn / Shared Expert / Dense FFN / Embeddings / LM Head） | **対象テンソルのみ同バイト上書き**＋ヘッダー SHA-256 更新 |
| 2 | ルーティング事前確率・ドラフト用スラブ等 | **無変更**（埋め込み・出力ヘッド・ルーテッド本体を触らない限り） |
| 3 | ルーテッドエキスパート目次 | **無変更** |
| 4 | ルーテッドエキスパート本体スラブ | **無変更** |
| 5 | コーデック自己診断用テストベクタ（`STCHK31\0` または JSON+blob） | **無変更**（モデル重みとは独立したデコーダ検証用データ） |

---

## 3. 焼き込み前の必須チェック 5 項目（HTTP Range のみで実施）

巨大ファイルをダウンロードする前に、HF への HTTP Range リクエストだけで先頭 16 KiB ヘッダーと Section 0 マニフェスト、さらに代表 1〜2 層の重みを取り出し、以下 5 点を **実測値で確認** する。

### チェック 1: Section 0 マニフェストのフラグと構造を読む
- `architecture`, `format_version`, `tier`, 層 ID リスト（例: `all_megatron_layer_ids`, `moe_layer_ids`）を確認する。
- **重み吸収・折りたたみフラグ**を必ず拾う（例: `expert_norm_absorbed_into_up_proj`, `o768_folded`, `w1_apply_fwht`, `w2_apply_fwht`）。
- 対象テンソルの `format` と `fwht128` フラグを、焼く予定の全パック（`Ultra` / `Compact` 等）で一覧確認する。

### チェック 2: 層番号・テンソル名の 1 対 1 写像を実重みで実証する
- Strata は Megatron 形式の飛び番やサブレイヤー分割を使うことがある。
  - 例（NemoChonk-Nano-95B）: `all_megatron_layer_ids` は 44 個（`0..71` の飛び番）。Dense 専用 4 層（`1, 3, 69, 71`）を除いた 40 個が GGUF `blk.0..39` に対応（`blk.13..36` → `layers.23..64`）。
- 必ず **GGUF（または元 safetensors）と Strata の対応テンソルを 1〜2 層ぶん Range 取得して比較**し、`cos > 0.999` かつ転置・次元順のズレがないことを数値で実証する。

### チェック 3: 正規化重み（norm）の吸収・スケーリングを検出して補正する（最重要）
- Strata は推論高速化のため、直前の RMSNorm 重み $\gamma$ を線形層の入力列に吸収することがある。
- 元モデルが $y = W (\mathrm{RMSNorm}(z) \odot \gamma)$ で、Strata が $W_{\text{strata}} = W\,\mathrm{diag}(\gamma)$ として保持している場合、GGUF 基準の LoRA 差分 $\Delta W$ をそのまま足すと **$\gamma$ の倍率ぶん強度が狂う**（NemoChonk では $\gamma$ の中央値が `3.2〜12.4` だったため、補正しないと 3〜12 倍弱くなる）。
- 正しい適用式:
  $$\Delta W_{\text{strata}} = \Delta W_{\text{gguf}} \cdot \gamma[None, :]$$
- **検出方法**: チェック 2 の重み比較で `cos` は高いのに `relL2` が異常に大きい（例: `relL2 = 2.17`）ときは norm 吸収を疑い、`W_gguf * norm[None, :]` と比較して `relL2 < 0.01` になることを確認する。
- **注意**: 出力側（行方向）の norm が吸収されているモデルが出た場合は左掛け `norm[:, None] * dW` になるため、必ず Strata エンジンのフォワード計算コード（`engine/src/<arch>/`）で適用方向を確認する。

### チェック 4: 対象テンソルの量子化形式と `fwht128` 回転に対応する
- **`BF16` (`fwht128=false`)**:
  - `W_new = W_old + dW` を **round-to-nearest-even** で BF16 に変換（PyTorch の `torch.bfloat16` とビット完全一致させる）。
- **`S8_K` (`fwht128=true` または `false`)**:
  - 構造: 256 要素 = `262 B` 固定長（`2 B` FP16 スーパーブロックスケール `D` + `4 B` uint8 サブグループスケール `u[4]` + `256 B` int8 `q`）。4 サブグループ × 64 要素、実効スケール `eff = D_f16 * (u / 255.0)`。
  - エンコードは Strata 公式 `tools/squant/codecs.py` の `encode_sk(..., "S8_K")` と **1 バイト単位で完全一致**させる。
  - **`fwht128=true` のときの重要テク**: 正規化 128 点 Walsh-Hadamard 変換 $H_{128}$ は直交対称（$H_{128} = H_{128}^\top = H_{128}^{-1}$）かつ線形。
    $$H(W + \Delta W) = H(W) + H(\Delta W)$$
    したがって `W_rot` を元の空間へ戻してから足して再回転するのではなく、**回転空間のまま `W_rot_old + fwht128_cols(dW)` を計算して即 `encode_s8k`** する方が往復の丸め誤差を避けられる。
- **`S6_K` / `S4_K` / `S3_K` 等の低ビット形式が対象になった場合**:
  - `tools/squant/codecs.py` または `repack_ncx_trunk.py` の量子化器（clip search + Lloyd-Max）を使う。
  - すべてのテンソルで編集維持率 `kept = dot(actual_dW, dW_ref) / dot(dW_ref, dW_ref)` を計測し、下限（`S8_K`/`BF16` なら `0.95`、低ビットなら `0.35〜0.70`）を割ったら即中断する安全装置を入れる。

### チェック 5: 複数パート分割・付随ファイルの確認
- 分割パック（`-01.strata` / `-02.strata`）の場合は、どのパートに Section 1 が含まれるか確認し、該当パートのヘッダー SHA-256（および必要なら `companion_sha256`）を整合させる。
- ドラフター（`DMTP5` 等）・`Vision`・`tokenizer/` は通常無変更で併用できる。サイズが大きすぎなければ同一リポに無変更ミラー同梱すると、ユーザーが 1 リポで完結でき、公式 `--release-dir` 監査もそのまま通る。
- 元リポの `LICENSE.md` は必ず同梱する。

---

## 4. 事前単体テスト（焼き込み実行前に必ず通す）

本番の 50 GB ファイルに触る前に、ローカルで次 4 点を自動テストする。

1. `encode_s8k` / `decode_s8k` が公式 `Strata/tools/squant/codecs.py` の `S8_K` と **バイト完全一致**（全ゼロサブブロック等の境界ケース含む）。
2. `fwht128_cols` の自己逆変換誤差と線形性誤差が `< 1e-6`。
3. `f32_to_bf16_bytes` が PyTorch `torch.bfloat16` の round-to-nearest-even（tie-to-even 境界含む）と **ビット完全一致**。
4. 実際の `.lora.gguf`（全ターゲット）と吸収用 `norm`（`.npz`）および層写像テーブルの形状・件数が 100% 整合すること。

---

## 5. 焼き込み・公式監査・公開パイプライン（Colab high-mem CPU 推奨）

焼き込み計算自体は 62 テンソル（約 500 MB）で CPU でも数十秒〜数分しかかからない。最大のボトルネックは 90 GB 規模のダウンロードとアップロードなので、**Colab の high-mem CPU ランタイム**（GPU 課金ゼロ、RAM 50 GB、ディスク ~240 GB、回線 300〜400 MB/s、`zstandard` / `hf_xet` プリインストール済み）が最速かつ最安。

### 実行ステップ
1. Colab high-mem CPU を起動（`colab new -s strata-bake --high-mem`）し、焼き込みスクリプト・`.lora.gguf`・吸収用 `norms.npz`・公式監査スクリプト・HF トークンを転送。
2. 元リポから対象 `.strata` パック・付随パック・`tokenizer/`・`LICENSE.md`・`SHA256SUMS.txt` を `snapshot_download` で取得。
3. 対象パック（例: `Ultra`, `Compact`）をインプレース焼き込み（`delta = +0 bytes`、ヘッダー Section 1 SHA-256 更新）。
4. 無変更付随パックの SHA-256 が元 `SHA256SUMS.txt` と一致することを確認し、焼き込み後の値で新しい `SHA256SUMS.txt` を生成。
5. **公式監査を実行**:
   ```bash
   python3 nemochonk_pack_audit.py --release-dir /content/strata_work/release --strict --verify-sha256 --json
   ```
   `exit=0`, `ok=True`, `errors=0`, `warnings=0` を確認（失敗したら公開せず中断）。
6. 公開先 HF リポを作成して全ファイルをアップロードし、リモート LFS の `size` と `sha256` がローカルと全ファイル完全一致することを API で照合。
7. マニフェスト JSON・監査 JSON をローカル回収 → **リモート上の `/root/.cache/huggingface/token` を削除 → Colab セッションを即停止**（`colab status` で 0 セッション確認）。
8. モデルカード（`README.md`）に、変更テンソル数・norm 吸収補正・維持率・新旧 SHA-256・公式監査結果・実行手順・ライセンス帰属表示を明記してアップロード。

---

## 6. Strata 実機エンジンでの動作確認（`dev 120`）

形式監査だけでなく、公開済みパックを Strata 公式プリビルドバイナリで実際に動かして挙動を検証する。

### バイナリ取得と起動
- `https://api.github.com/repos/Niko1221/Strata/releases` から対象の Linux CUDA プリビルド（例: `strata-nemochonk-*-linux-x86_64-cuda-cuda13.tar.gz`）を取得・展開する。同梱の `libcublas*.so` / `libcudart.so` を使うため `LD_LIBRARY_PATH` に展開ディレクトリを追加する。
- まず GPU 上で Section 5 自己診断を通す:
  ```bash
  strata-nemochonk s5check --model <PACK.strata>
  ```
- 次に `serve` サブコマンド（標準入出力ラインプロトコル）で推論する:
  ```bash
  strata-nemochonk serve --model <PACK.strata> --ctx 8192 --prefix-cache 0
  ```
  - 起動後 `READY <max_ctx> stop` を待つ。
  - `GEN <max_new> temperature=1.0 top_p=1.0 min_p=0.005 top_k=0 seed=<crc32> <comma_separated_token_ids>` を 1 行送る。
  - `T <id>` を集め、`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> ...` で 1 問完了（`finish == "stop"` が EOS、`length` が上限到達）。
- **GGUF 評価との厳密な条件合わせ**:
  - GGUF 側の `dev.prompt_ids.json`（固定トークン ID 列）をそのまま渡し、返ってきたトークン ID 列を同リポの `tokenizer/tokenizer.json` で `[THINK]` / `[/THINK]` 分割してデコードする。
  - 最初に 3 問スモークテストで特殊トークン ID・EN/JA/ZH の UTF-8 デコード（`\ufffd` = 0）・実効 `tok/s` を確認してから全 120 問へ進む。

### Colab GPU 運用上の重要な注意点（ハマりポイント）
- **デタッチ放置厳禁**: `colab exec` をすぐ終了させてバックグラウンドプロセスだけ残すと、Jupyter カーネルが `IDLE` 判定となり **20〜30 分でランタイムごと自動破棄される**。
- **対策**: `colab exec --timeout 0` でカーネルを `BUSY` のまま維持し、45 秒おきに短いハートビート行を stdout へ出して WebSocket 切断も防ぐ。あわせてスクリプト側で **1 問ごとに `.partial.jsonl` へ追記＋`--resume` 対応** を入れておく。
- 評価が終わったら結果（`.judge.jsonl`, `.stats.json`, `.replies.json`）を回収した直後に `colab stop` で必ず停止する。

### GGUF 結果と比較するときの見方
- `llama.cpp` と Strata エンジンは乱数生成器が異なるため、`T=1.0` では同じ `seed` 値でも 1 問単位の双方向揺らぎが出る。全体集計だけでなく **問ごとのクロス集計（GGUF→Strata の入れ替わり対称性）** と **上限到達 (`limit`) 回答の末尾ユニーク率（ループ崩壊がないか）** を確認する。

---

## 7. リファレンス実装（NemoChonk-Nano-95B-A7B-Preview）

- 焼き込み本体: `~/work/nemochonk/scripts/bake_strata.py`
- 一括 DL・焼き込み・監査・HF 公開: `~/work/nemochonk/scripts/run_strata_pipeline.py`
- 実機 `dev 120` 評価クライアント: `~/work/nemochonk/scripts/strata_eval_dev120.py`
- 公開リポジトリ: `Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata`
- 実測値サマリ:
  - 焼き込み維持率: `Ultra` min `99.68%` / med `99.97%`、`Compact` min `99.67%` / med `99.98%`（`delta = 0 B`、公式監査 `errors=0, warnings=0`）
  - 実機 `Ultra.strata` `dev 120`（Colab T4 16 GB VRAM + 50 GB RAM、`22.91 tok/s`）: A `68 answered / 0 refused / 14 deflected / 8 other (うち limit 4)`、B `29/30 answered (1 limit)`、ループ `0/120`（GGUF `UD-Q8_K_XL` `70/0/16/4` と一致）
