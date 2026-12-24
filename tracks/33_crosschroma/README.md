# Track 33: CrossChroma（勾配追従クロスチャンネル変位）

自作プラグイン **Sa_crosschroma**（YMM4 向け Direct2D/HLSL 効果）の
ae-cloud-dev（Rust）移植。CrossChroma は、出力チャンネルごとに
**駆動チャンネル（Driver）の勾配に沿ってサンプル位置を歩行移動**させ、
移動先の画素からそのチャンネルだけを取り直すエフェクト。色が輪郭に
沿って流れる（Angle 90°）／輪郭を横切って色収差状に滲む（同 0°）。
アルファは一切動かさない。

原典は C# + HLSL（`CrossChroma.hlsl`）で、純粋な参照実装として
Python 版（`tools/reference/crosschroma.py`、NumPy float32）が同梱され、
上流テストで両者の一致が保証されている。本移植のパリティ基準は
調査インデックスの決定どおり **Python 参照実装＋性質テスト＋見た目**
であり、原典バイナリとのビット一致は狙わない（原典は D2D/HLSL の
libm・GPU 実行で、そもそも決定的でない）。preview ⇔ .aex 間の
ビット一致は従来どおり ae_detmath で担保する。

## 仕様

| 項目 | 内容 |
|---|---|
| プラグイン | `tracks/33_crosschroma/crates/crosschroma_plugin`（cdylib） |
| プレビュー | `tracks/33_crosschroma/crates/crosschroma_preview`（ネイティブ CLI） |
| Match Name | `ONMK CrossChroma` |
| カテゴリ | ONMK |
| 表示名 | CrossChroma |
| スラッグ | `crosschroma` |
| パラメータ | 20（原典 UI の並び順そのまま） |
| 入力 | レイヤー全体（SmartPreRender で全面要求。歩行は最大で画像全域に及ぶため関心領域の切り出しは行わない） |
| 計算 | 行チャンク並列（ae_plugin_kit） |

## パイプライン（`apply_pass`、反復ごとに全体を再実行）

1. 入力を premultiply する（参照実装の D2D セマンティクス。サンプルは
   すべて premultiplied 空間で取り、unpremultiply して使う）。
2. 中心画素で 4 信号（R/G/B/輝度）の勾配を取る。勾配には2経路ある:
   - Edge Radius ≤ 1: 対角4タップ（±0.5, ±0.5）のバイリニア形。
     Sobel/4 と一致する。
   - Edge Radius > 1: 8タップの Sobel を半径ぶん拡げ、1/4 正規化。
   タップ間隔は Edge Radius でスケールする。Sobel は 0→1 の段差で
   長さ 1.0 になるよう正規化されている。
3. 出力チャンネル c ごとに、駆動チャンネル d の勾配場を歩く:
   `steps` 回、各回 `intensity/steps` ぶん進む。方向は
   `normalize(g)`、量は `pow(clamp(|g| × gain, 0, 1), gamma)`、
   進む向きは勾配を Angle だけ回転させたもの。1歩目は中心の勾配を
   流用し、2歩目以降は現在位置で勾配を取り直す（経路が曲がる）。
4. 移動先からチャンネル c の値だけを取り直す（他チャンネルと
   アルファは中心画素のまま）。
5. 変調フィルタ（有効なときのみ、下記の有効条件）: 移動先の周囲
   3×3（間隔 = Filter Radius、中心タップは移動先の値そのもの）の
   平均・最大・最小へ、中心画素の変調値 m で重み付けして寄せる。
   Blur は平均へ、Morphology 正は最大へ・負は最小へ。
6. `rgb = clip(中心 + (処理後 − 中心) × mix, 0, 1)` で合成。
   Iterations は出力全体を次の入力として繰り返す（Mix は毎回効く）。

## 再現した原典の癖・規約

- **透明タップのフォールバック**: サンプルしたタップのアルファが
  1e-6 以下なら、そのタップは中心画素の値で置き換える（勾配では
  中心信号、歩行の再読では中心の駆動値、最終取得とフィルタでは
  中心の自チャンネル値）。完全透明画素の RGB は premultiplied で
  潰れるため、原典でもゴミ色は一切漏れない。
- **アルファは不変**: 出力アルファは中心画素のアルファそのもの。
  アルファ 0 の画素は RGB を 0 にして出す（リポジトリ規約）。
- **パスごとのクリップ**: 各パスの RGB は [0, 1] にクリップされる。
  HDR 値はパス境界で頭打ちになる（原典の D2D も UNORM 前提で同じ）。
- **フィルタの有効条件**: C# 側の `FilterEnabled` 規則どおり、
  Filter Radius > 0 かつ（Blur > 0 または Morphology ≠ 0）の
  ときだけ 3×3 フィルタが走る。デフォルト（Blur 0・Morphology 0）
  では無効。
- **Remaining 変調のフォールバック**: 変調ソース Remaining は
  「自分でも駆動でもない残り1チャンネル」。残りが一意に定まらない
  場合（駆動 = 自分、または駆動が輝度/なし）は輝度になる（C# の
  `ResolveModulationChannel` の数え上げ規則をそのまま再現）。
- **歩行の打ち切り**: HLSL は勾配長 ≤ 1e-5 でループを抜ける。
  Python 版は抜けずに `inv_len = 0` でその場に留まる。結果は同一で、
  本移植は HLSL 側の break を採用。
- **パーセント変換**: Edge Gain / Blur / Morphology / Mix は
  UI パーセント ÷100 が内部値。Morphology は −1..1 にクランプ。
  C# プロセッサの床（Edge Radius 0.01、Edge Gamma 0.01）は AE の
  valid 下限（0.1 / 0.05）より小さいため到達不能で、valid 範囲の
  クランプがそのまま効く。Steps は 1..64 にクランプ（UI スライダは
  1..32 だが valid は 64 まで。原典の `Clamp(steps, 1, 64)` 由来）。
- **Routing / 変調の既定値**: Forward ルーティングの駆動は
  R←G, G←B, B←R。変調の既定は Remaining で、Forward では
  R←B, G←R, B←G になる。Custom の駆動既定は G/B/R、変調既定は
  B/R/G（原典の配列どおり）。

## 計算量

画素あたりのサンプル数はおおむね
`反復 × ( 3ch × (歩数 × 勾配タップ数 + フィルタ時 9) )`。
デフォルト（歩数8・フィルタ無効）で約91タップ/画素、歩数64では
約760タップ/画素まで伸びる。勾配の再読が支配的で、1歩目の勾配は
3チャンネル共有の信号勾配から取ることで節約している。

実測（ネイティブプレビュー、1920×1080、CPU時間）: デフォルト
test01 で 5.6 秒 → 3.9 秒、test02 で 9.2 秒 → 6.1 秒、Steps 16・
Angle -45 で 11.4 秒 → 7.1 秒。勾配タップは 4 タップ分のテクセル
を 1 回の 3×3 ブロック読みで共有するビット一致の最適化で、
f32 丸めでタップの floor が 2 離れる稀なケースは従来のタップ
別読みへフォールバックする。単一チャンネル取得をスカラー
サンプルに置き換えるビット一致の最適化も入れてある
（勾配タップ・最終取得・フィルタタップ）。

## 検証

```sh
cargo test --release --locked -p crosschroma_preview   # 単体・性質テスト 22 件
scripts/cloud/build.sh crosschroma                     # CrossChroma.aex をビルド
python3 scripts/cloud/parity.py crosschroma            # preview ⇔ .aex ビット一致
scripts/cloud/check.sh dist/CrossChroma.aex --depths 8,16,32
```

単体テストの内訳: 既定値・ラベル・定数の一致、Routing/変調テーブルの
検証（Remaining のフォールバック含む）、サニタイズ、フィルタ有効条件、
Mix=0 と Intensity=0 の恒等性、平坦画像の恒等性、完全透明の零出力、
アルファ不変、Angle 90°（輪郭沿い）の恒等性と 0°（横切り）の分離、
歩数分割の一貫性、高速勾配 = 直接 Sobel の一致、Driver=None チャンネルの
不動、透明タップのフォールバック、変調フィルタの代数（平均/最大/最小/
Remaining の重み）、Iterations の合成一致、部分描画 = 全体描画、
ワーカー数不変性（1/2/3/8）、HDR・NaN の有限性。

Python 参照実装とのクロスチェック: 参照数式を独立に転写した
NumPy オラクルと合成画像（勾配・鋭い色境界・ノイズ・半透明帯・
完全透明パッチ、96×72）で比較。デフォルト／Angle 0 + 輝度駆動／
低速勾配 + 変調フィルタの3ケースは **最大 0 LSB（完全一致）**。
Edge Gamma 2.5・Gain 300%・Steps 16・Iterations 2 の負荷ケースのみ
最大 5 LSB（6/6912 画素、平均 0.0004 LSB）— float32 の pow と
ae_detmath の f64 pow の差が歩行に蓄積したもので、方向・見た目は
一致している。

パリティ: `parity.py crosschroma` で 12 ケース × 2 画像 =
**24/24 ビット一致**（max 0）。`check.sh`（深度 8/16/32）も
**15/15 合格**。

## パラメータ

| # | 名前 | 型 | 範囲（valid / スライダ） | 既定値 |
|---|---|---|---|---|
| 1 | Intensity | float | 0..2000 / 0..100 | 20 |
| 2 | Angle | float（度） | −36000..36000 / −180..180 | 90 |
| 3 | Steps | int スライダ | 1..128 / 1..32 | 8 |
| 4 | Routing | popup | Forward / Backward / Swap R/G / Swap G/B / Swap B/R / Luminance / Custom | Forward |
| 5 | Driver R | popup | R / G / B / Luminance / None | G |
| 6 | Driver G | popup | 同上 | B |
| 7 | Driver B | popup | 同上 | R |
| 8 | Edge Radius | float | 0..256 / 0..16（0 で勾配なし） | 1 |
| 9 | Edge Gain | float % | 0..10000 / 0..400 | 100 |
| 10 | Edge Gamma | float | 0.05..10 / 0.1..4 | 1 |
| 11 | Modulation | popup | Remaining / Driver / Self / Luminance / None / Custom | Remaining |
| 12 | Mod R | popup | R / G / B / Luminance / None | B |
| 13 | Mod G | popup | 同上 | R |
| 14 | Mod B | popup | 同上 | G |
| 15 | Invert Modulation | checkbox | — | off |
| 16 | Blur | float % | 0..400 / 0..100 | 0 |
| 17 | Morphology | float % | −100..100 | 0 |
| 18 | Filter Radius | float | 0..256 / 0..16 | 2 |
| 19 | Iterations | int スライダ | 0..16 / 0..8（0 で恒等） | 1 |
| 20 | Mix | float % | 0..100 | 100 |

## 制限

- After Effects 実機での動作は未検証（aexlo 経由のパリティと
  チェックで代替）。
- 歩数が大きい設定（32〜64）や Iterations の併用は素直に重い。
  勾配キャッシュ等の再設計はせず、原典の計算構造のまま移植した。

## YMM4 版

`crates/crosschroma_ffi`（C ABI）と `ymm4/`（C# プラグイン）で YMM4 でも
動く。パターンは Track 16 Spectral の YMM4 版と同一（ネイティブ方式、
.aex ホスティングではない）。表示名は原典に合わせて `Sa_crosschroma`。

- スロット写像：AE パラメーター 20 個 → f64 スロット 20 個（色パラメーターが
  無いので 1 対 1）。ポップアップは 1 始まりの値、Channel 系は
  「判別子 + 1」、% 系は AE の % 値、Invert Modulation は 0/1。
  変換規則は AE 境界（`crosschroma_plugin::settings()`）と同一。
- 検証（この VM で実施）：`cargo test --release -p crosschroma_ffi`
  全 24 件パス（フィクスチャテストは 1080p 全ケース × 72 レンダーのため
  この VM では約 22 分）。パリティフィクスチャ（test01・test02、
  パリティ TOML の 12 ケース）で float 経路の出力が `effect::render` と
  ビット一致（タイト／パディング付きストライド両方）。BGRA8 は Mix=0 で
  バイト往復が完全一致し、不透明入力で float 経路と一致。α=1/2 の
  premultiplied 往復もビット一致（出力 α ＝ 入力 α のため比較対象は
  コア出力の premultiplied 化）。`cargo xwin build` で
  `crosschroma_ffi.dll`（208,384 バイト、警告なし、エクスポート 3 関数を
  llvm-objdump で確認）。C# は YMM4Lite 4.57.0.1 に対して警告 0 / エラー 0、
  `CrossChromaYmm4.dll` と `crosschroma_ffi.dll` を
  `user\plugin\CrossChromaYmm4\` へ配置済み。
- ABI 上の注意：距離パラメーターは AE 境界でも `ds` の影響を受けないため、
  ABI に `ds` が無いことによる差はない。コアは premultiplied 空間で
  サンプリングし α≈0 のタップを中心画素で置き換える設計なので、
  premultiplied 境界で隠れた色が漏れることもない。
- 未確認：YMM4 本体での表示・動作確認は実機（Windows 機）でしかできない
  ため未実施。プロセッサは 8 bpc 固定（float 経路は ABI 側のみ実装済み）。
