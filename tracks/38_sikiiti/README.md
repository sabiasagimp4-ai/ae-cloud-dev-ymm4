# Track 38: Sikiiti（二値化しきい値）

自作プラグイン **Sa_sikiiti**（After Effects 向け C++、`ColorThreshold`）の
ae-cloud-dev（Rust）移植。選んだ判定基準（全15種）で各画素の「量」を
0.0–1.0 に測り、**しきい値以上なら不透明な白、未満なら透明な黒**に
二値化する（RGB とアルファの両方が二値）。輪郭もグラデーションも
残さない、マスク作り・キーイングの下ごしらえ向けの割り切った閾値
エフェクト。

正とするソースは調査ブリーフの決定どおり、単独リポジトリの旧い素朴版
ではなく **Sa_Plugins 側の性能最適化版**（`Sa_Plugins/projects/Sa_sikiiti/`）。
判定式は両コピーで同一であり、Sa_Plugins 側の差分は整数高速経路
（Decide8/Decide16）、Lab の整数ドメイン用ルックアップキャッシュ、
Alpha モード専用 SIMD のみで、いずれも正規化 float の判定と等価
（PERFORMANCE.md に検証記録あり）。本移植は f64 の参照実装
（`compute_metric`）を正とし、描画は f32 高速パスで判定する
（詳細は末尾「高速パス」）。境界ケースの期待値は Sa_Plugins 側
tests の検証観点を正とする。パリティ基準はプロジェクト標準
どおり **参照挙動＋性質テスト＋見た目** であり、原作バイナリ
とのビット一致は狙わない（preview ⇔ .aex 間のビット一致は
同一コードパスの共有で担保）。

## 仕様

| 項目 | 内容 |
|---|---|
| プラグイン | `tracks/38_sikiiti/crates/sikiiti_plugin`（cdylib） |
| プレビュー | `tracks/38_sikiiti/crates/sikiiti_preview`（ネイティブ CLI） |
| Match Name | `ONMK Sikiiti`（原作は `Sabiasagi Sa_sikiiti`。プロジェクト規律により変更し、プリセット互換は捨てる） |
| カテゴリ | ONMK（原作は Sabiasagi） |
| 表示名 | Sikiiti（原作の表示名は Sa_sikiiti） |
| スラッグ | `sikiiti` |
| パラメータ | 4（原作 UI の並び順そのまま） |
| 入力 | 画素独立（原作も PF_OutFlag_PIX_INDEPENDENT）。部分描画は全体描画の切り出しと一致 |
| 計算 | 行チャンク並列（ae_plugin_kit）。判定は f32 高速パス（参照は f64、末尾「高速パス」参照） |

## パラメータ（原作 `ParamsSetup` の登録順）

| # | 名前 | 型・範囲 | 既定 |
|---|---|---|---|
| 1 | Mode | popup（15種、下表） | Luminance（原作は Alpha。下の「原作との差」） |
| 2 | Threshold | float slider 0–100 %（精度 1/100、内部で /100） | 50 |
| 3 | Target Color | color（Distance from Color 用。他モードでは不使用だが常時表示） | 白 (255, 255, 255) |
| 4 | Invert | checkbox | off |

## 判定基準（`ColorMetrics.cpp` の `ColorThreshold_ComputeMetric` をそのまま転記）

入力・戻り値とも 0.0–1.0 正規化。判定は `metric >= threshold`
（Invert で反転）。

| # | モード | 定義 |
|---|---|---|
| 1 | Alpha | a |
| 2 | Luminance | 0.2126r + 0.7152g + 0.0722b（Rec.709、格納値のまま） |
| 3–5 | Red / Green / Blue | そのチャンネル |
| 6 | RGB Average | (r+g+b)/3 |
| 7 | RGB Max | max(r,g,b) |
| 8 | RGB Min | min(r,g,b) |
| 9 | Saturation | max=0 なら 0、他は (max−min)/max（HSV 彩度） |
| 10 | Hue | RGB→HSV の色相を /6 で 0–1 化（無彩色は 0） |
| 11 | Value (HSV) | max(r,g,b) |
| 12 | Lightness (HSL) | (max+min)/2 |
| 13 | Lightness (Lab) | sRGB→線形化（0.04045 境界、指数 2.4）→ Y=0.2126729r+0.7151522g+0.0721750b → L* の f(t)（ε=216/24389、κ=24389/27）→ (116f(Y)−16)/100 をクランプ |
| 14 | Chroma | max−min |
| 15 | Distance from Color | `1 − sqrt((r−tr)²+(g−tg)²+(b−tb)²)/sqrt(3)` をクランプ（近いほど 1） |

## 再現した原典の癖・規約

- **境界は含む**: 判定は `>=`。しきい値 0 では量 0 の画素も残り
  （黒画素の Saturation=0 を含む。原作の整数経路の
  `thresholdScaled <= 0` 分岐と同じ）、しきい値 100% では量が
  ちょうど 1 の画素だけが残る。
- **Hue の不連続性**: 色相は周期量を赤で切って 0–1 化しているため、
  赤付近で 0 と 1 に割れる。原作仕様そのまま（バグとして直さない）。
- **Distance の境界**: 原作の整数経路は「二乗距離 <= (1−threshold)²
  ×3×max²」に変形しているが、正規化 float の `metric >= threshold`
  と同じ境界である。本移植は float 形のみを持つ。
- **Lab の超越関数**: 指数 2.4 は ae_detmath の `pow`、三乗根は
  ae_color の `cbrt`（固定 Newton 反復）経由。原作は double 精度で
  計算しており、本移植の参照実装も f64 で行う（描画の高速パスは
  LUT 経由でこの値を近似する。末尾「高速パス」参照）。

## 原作との差

- **Mode の既定値（2026-12-24 変更）**: 原作の Alpha から Luminance に
  変えた。Alpha のままだと、不透明な絵にかけた直後は必ず真っ白になる。
  新しくかけたときだけに効き、保存済みのプロジェクトは保存した値を保つ
  （AE の規約は docs/parameter-compatibility.ja.md）。ポップアップの番号と
  意味は変えていない。範囲外の番号も既定の Luminance になる。
- **32bpc 対応**: 原作は SmartFX が必要になるため 8/16bpc のみで
  32bpc float は意図的に対象外。本移植はリポジトリのアルファ契約
  （docs/alpha-contract.md）に従い straight RGBA で全深度を扱う。
  判定式は正規化値に対するものなので意味は変わらない。
- **判定は straight な色に対して行う**（アルファ契約の規約）。
  半透明画素では、AE のバッファを直接読む原作 C++ と見え方が
  異なりうる。
- **高速パス（2026-11-29 追加）**: 旧版は「SIMD・整数高速経路は
  移植しない。行並列で十分に速い」という方針だったが、実測では
  Lightness (Lab) が突出して重く（1080p で他モードの 15–50 倍）、
  全パラメータ 5 ms 以内（対象 PC 基準）の要件に対して不足した
  ため、原作の最適化版が採ったのと同じ種類の高速化を描画側に
  入れた。参照実装 `compute_metric`（f64）は不変で、描画は
  `decide_fast`（f32）で判定する：
  - 全モードを f32 で再計算（しきい値から ~1e-6 以内の画素だけ
    判定が変わりうる）。
  - Lab は sRGB 線形化と CIE f を [0, 4]・4096 区間の LUT
    （線形補間）から読む。範囲外は正確な f64 式に落ちる。
  - Distance は二乗距離と `3(1−threshold)²` の比較で判定し、
    sqrt を消す（原作の整数経路と同じ変形、境界は同一）。
  - 実測（開発 VM、1080p、8 ワーカー、変更前 → 変更後）：
    Lab 332 ms → 28 ms、全 15 モードの最悪値が Lab の 28 ms、
    他は 6–14 ms。対象 PC（i7-13700KF）換算では全モード
    5 ms 以内の見込み（Lab が最も近く約 3–5 ms）。
  - 検証：preview テスト 12 件（高速パスと f64 参照の判定一致を
    ランダム画素で確認するテストを含む）、FFI テスト 14 件、
    parity 16/16 一致、check.sh 7 件合格。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、AMD EPYC 9V74（Linux、CPU 0・1 に固定）の 2 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。各パターンで BGRA8 と RGBA32F の計 7 入力を旧版とバイト比較。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 17.58 | 0.47 | 0.45 | **39.02×** |
| Mode=mode1 | 15.41 | 0.47 | 0.37 | **41.10×** |
| Mode=mode3 | 16.33 | 0.40 | 0.39 | **41.76×** |
| Mode=mode4 | 17.00 | 0.45 | 0.44 | **38.29×** |
| Mode=mode5 | 15.92 | 0.41 | 0.38 | **42.43×** |
| Mode=mode6 | 17.37 | 0.47 | 0.43 | **40.24×** |
| Mode=mode7 | 17.04 | 0.44 | 0.40 | **42.63×** |
| Mode=mode8 | 16.24 | 0.48 | 0.45 | **36.33×** |
| Mode=mode9 | 18.55 | 0.54 | 0.52 | **35.52×** |
| Mode=mode10 | 19.32 | 0.87 | 1.01 | **19.04×** |
| Mode=mode11 | 17.14 | 0.44 | 0.39 | **44.14×** |
| Mode=mode12 | 16.83 | 0.49 | 0.43 | **39.01×** |
| Mode=mode13 | 33.60 | 1.01 | 1.23 | **27.23×** |
| Mode=mode14 | 15.20 | 0.47 | 0.41 | **37.14×** |
| Mode=mode15 | 15.72 | 0.61 | 0.49 | **32.35×** |
| Threshold=0 | 16.23 | 0.46 | 0.48 | **33.91×** |
| Threshold=100 | 15.49 | 0.48 | 0.41 | **37.92×** |
| Invert=1 | 16.83 | 0.47 | 0.46 | **36.58×** |
<!-- speed:end -->
