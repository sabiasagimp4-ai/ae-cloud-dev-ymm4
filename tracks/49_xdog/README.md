# Track 49 — Sa_xdog 2

Sabia_effects の `Sa_xdog` を Rust に移植した、XDoG（拡張 Difference-of-Gaussians）による線画エフェクト。画像の暗い輪郭や陰影をインクで描き、明るい部分を紙色にする。CPU SmartFX で 8/16/32 bpc に対応し、共通キットとの入出力はストレート RGBA。

| 項目 | 対応 |
| --- | --- |
| AE プラグイン | `xdog_plugin` → `Sa_xdog.aex` |
| 表示名 / カテゴリ / マッチ名 | `Sa_xdog 2` / `Sabiasagi` / `Sabiasagi Sa_xdog2` |
| ネイティブプレビュー | `xdog_preview` |
| 画像処理 | [effect.rs](crates/xdog_plugin/src/effect.rs) |
| AE パラメーターと SmartFX | [lib.rs](crates/xdog_plugin/src/lib.rs) |

## 処理

1. 透明画素の隠し色を輝度に含めず、可視 RGB から Rec.709 輝度を作る。
2. 輝度面に幅 σ・1.6σ の分離ガウスをかける。カーネル半径は `ceil(3σ)` を 1～64 に丸め、入力端はクランプする。
3. `u = (1 + τ) × Gσ − τ × G1.6σ` を計算する。Threshold 以上は紙、未満は Threshold Falloff を係数とする tanh でインク量を求める。
4. プリマルチプライド空間でインクを紙に重ね、Amount で入力と補間してストレート RGBA に戻す。Paper Opacity 0 ではインクの被覆が出力アルファになる。

世界座標付き SmartFX の入出力、画素変換、行単位の並列処理には `ae_plugin_kit` を使用する。隣接画素を読む範囲は幅広ガウスの半径で決まる。ダウンサンプル時は原典と同様、x・y の比率の平均で Sigma をスケールしてからクランプする。ガウスの exp と閾値の tanh には `ae_detmath` の決定的な exp を使う。

## パラメーター

| # | 名前 | 種類・有効範囲 / スライダー範囲 | 既定値 |
| --- | --- | --- | --- |
| 1 | Line Scale | float、0.1–20 / 0.1–6 | 1 |
| 2 | Sharpness | float、0–100% | 97% |
| 3 | Threshold | float、0–200% / 0–150% | 72% |
| 4 | Threshold Falloff | float、0–200 / 0–60 | 18 |
| 5 | Ink Color | RGB | 黒 |
| 6 | Paper Color | RGB | 白 |
| 7 | Paper Opacity | float、0–100% | 100% |
| 8 | Amount | float、0–100% | 100% |

公開後はインデックスと名前を維持する。[パラメーター互換性](../../docs/parameter-compatibility.ja.md)

## 原典との対応

原典は `Sabia_effects/plugins/Sa_xdog/` の `Sa_xdog.cpp`、`Sa_xdogMath.h` と共通ヘッダー `common/SaFilter.h`。登録名とパラメーター名は同原典に従う。実装は作業色空間の RGB をそのまま使うため、色管理による変換は AE 側の設定に依存する。ガウスの比 1.6 は原典と同じ固定値。

Amount 0 では入力の有限値と隠し色をそのまま保持する。処理時は NaN・無限大を除去し、演算途中のオーバーフローを避けるため極端な HDR 値を制限する。拡張領域では境界のフィルター応答を延長し、入力とのブレンドには透明黒を用いる。

## 検証（2026-11-26）

- プレビューテスト 15/15 パス（近傍トラックの 49 テストも継続パス）。
- 原典参照実装とのクロスチェック：5 スチル＋3 合成ケースで最大誤差 1 LSB、平均 0.000013 LSB。
- aexlo パリティ 8/8 ビット一致（色パラメータは aexlo の配列記法 `[r, g, b]` で指定）。
- check.sh 15/15 パス（8/16/32bit）。
- 実装は Codex（Sol 計画／Luna 実装）が担当し、最終ゲート（check・parity・レンダー）は ChatGPT の 5 時間上限到達のため Muse が引き継いで完了した。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、AMD EPYC 9V74（Linux、CPU 0・1 に固定）の 2 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。各パターンで BGRA8 と RGBA32F の計 7 入力を旧版とバイト比較。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 48.62 | 46.23 | 38.98 | **1.25×** |
| LineScale=0.3 | 44.00 | 43.22 | 35.58 | **1.24×** |
| LineScale=5 | 57.56 | 54.24 | 44.01 | **1.31×** |
| LineScale=20 | 96.84 | 91.13 | 69.14 | **1.40×** |
| Sharpness=0 | 49.84 | 47.83 | 38.88 | **1.28×** |
| Sharpness=100 | 45.86 | 44.50 | 36.45 | **1.26×** |
| Threshold=0 | 35.22 | 33.91 | 25.81 | **1.36×** |
| Threshold=150 | 51.54 | 49.62 | 40.63 | **1.27×** |
| Falloff=0 | 47.65 | 45.63 | 36.24 | **1.31×** |
| Falloff=200 | 52.99 | 49.54 | 40.21 | **1.32×** |
| PaperOpacity=0 | 47.58 | 44.86 | 37.93 | **1.25×** |
| PaperOpacity=50 | 69.44 | 68.25 | 49.18 | **1.41×** |
| Amount=0 | 21.64 | 20.54 | 9.03 | **2.40×** |
| Amount=50 | 52.11 | 52.45 | 40.34 | **1.29×** |
<!-- speed:end -->
