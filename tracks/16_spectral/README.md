# 16 Spectral

波長によるレンズ倍率の違いを使い、像高に応じた色収差を作るフィルター。
画面中心では色が揃い、中心から離れた輪郭ほど色の縁取りが広がる。
Chen、Hachisuka らの波長対応レンズ輸送マップを着想元にした Python 試作
`optical_daily_prototypes2.py` の `fx_spectral` に従い、分散を再現する。
[Precomputed Lens Transport Maps](https://arxiv.org/abs/2605.04017)

| 構成 | 内容 |
|---|---|
| プラグイン | `crates/spectral_plugin` → `Spectral.aex`（表示名 `Spectral`、カテゴリ `ONMK`、マッチネーム `ONMK Spectral`） |
| プレビュー | `crates/spectral_preview`（プラグインと同じ `effect.rs` をコンパイル） |
| 描画 | CPU SmartFX、8 / 16 / 32 bpc、ストレート RGBA |
| ビルドキー・パリティ名 | `spectral` |

## しくみ

1. sRGB の RGB をリニア値に変換する。
2. 430〜670 nm を 20 nm 刻みの 13 バンドに分ける。各バンドでは R・G・B をガウス感度の重みで足す。
   感度ピークは 605、535、460 nm、標準偏差は 55、48、42 nm。
3. コーシー式の分散項 `1/λ² − 1/550²` を 13 バンドの絶対値の最大で正規化して `d(λ)` とする。
   光軸からの距離を波長ごとの倍率 `1 + (Dispersion / 100) × d(λ)` で割って入力座標を求め、
   端をクランプして双線形補間で各バンドを再サンプルする。
4. RGB 感度行列 `R` に対する最小二乗解 `(RᵀR)⁻¹Rᵀ` でリニア RGB に再構成する。
   各バンドの感度が重なっていても、位置が揃う色は元の RGB に戻る。
5. 再構成で生じた負の光量を 0 に切り、sRGB へ戻す。通常の HDR 値は 1 を超えたまま保持する。

## パラメーターと試作との対応

| # | 名前 | 範囲 | 既定値 | 試作との対応 |
|---|---|---|---|---|
| 1 | Dispersion | 0〜20% | 1.6% | `strength = 0.016`。0 は RGB の色空間変換も省く恒等処理 |
| 2 | Center X | 0〜100% | 50% | 横方向の光軸。最初と最後の画素中心の間を指定し、50% で `(width − 1) / 2` |
| 3 | Center Y | 0〜100% | 50% | 縦方向の光軸。最初と最後の画素中心の間を指定し、50% で `(height − 1) / 2` |

波長、バンド数、ガウス感度、基準波長は試作と同じ固定値。公開後はパラメーターの順序・識別子・型を固定する。
[パラメーター互換性](../../docs/parameter-compatibility.ja.md)

## アルファ・部分レンダー

- 試作は RGB 画像を対象とする。プラグインの入出力はストレート RGBA で、出力アルファには出力位置の入力アルファを使う。
  各バンドの双線形補間は入力アルファで重み付けする。標本のカバレッジが 0 のときは移動前の色を使い、透明画素に隠れた色が輪郭へ混ざるのを防ぐ。
- RGB とアルファの NaN・無限大は 0 に置き換える。有限なアルファはそのまま出力し、補間用のカバレッジのみを 0〜1 に制限する。
  分散が有効なときは、極端な HDR 入力でのオーバーフローを避けるためリニア RGB の作業範囲を ±10³⁰ に制限する。
- Track 15 と同じ `ae_plugin_kit::ae` のヘルパーで、SmartPreRender はレイヤー全体をチェックアウトする。
  SmartRender ではフレーム全体を基準に光軸を定め、要求された矩形の出力を返す。
- 入力を sRGB 符号化として扱うため、リニア作業スペースの AE プロジェクトでも sRGB の変換を適用する。

## 試作画像との比較

既定設定で `spectral_looks/spectral_A.png` と `spectral_looks/spectral_B.png` を生成した。
試作の `fx_spectral_A.png` / `fx_spectral_B.png` に対し、RGB の差はどちらも最大 1 階調（8 bit）。
差があった画素は A が 343 / 767,520（0.045%）、B が 227 / 769,860（0.029%）。
Rust 版は座標と最小二乗の累積に f64 を使い、sRGB 変換とガウス感度の計算には、
ネイティブ版と `.aex` で演算結果を揃える `ae_detmath` を使う。

## 速度実測

この VM のリリースビルドを既定設定・原寸で各 5 回実行した中央値。プレビューは画像の読み書きを除いた描画時間を表示する。

| 画像 | 解像度 | ネイティブ描画時間 |
|---|---|---|
| animeA | 1170×656 | 約 1 秒 |
| animeB | 1170×658 | 564 ms |
| test01 / test02 | 1920×1080 | それぞれ約 1 秒 |

Wine 上の aexlo が `check.sh` で表示した 1920×1080 の時間は、8・16・32 bpc で約 2.7〜6.0 秒。

## 確認

```bash
cargo test --release --locked -p spectral_preview
cargo run --release --locked -p spectral_preview -- --set "Dispersion=8" --set "Center X=35"
scripts/cloud/build.sh spectral
scripts/cloud/check.sh dist/Spectral.aex --depths 8,16,32
python3 scripts/cloud/parity.py spectral
```

プレビューのテストは、既定値、無効化時の恒等性、像高によるフリンジの変化、アルファの保持、
部分レンダーと全体の一致、HDR と NaN、一様な RGB の最小二乗再構成を検証する。
実測では 11 テストと全 15 件の aexlo チェックが合格。8 bpc のパリティは 3 設定 × 2 画像すべてで画素が一致した。
After Effects 本体での動作は未確認。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、AMD EPYC 9V74（Linux、CPU 0・1 に固定）の 2 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。各パターンで BGRA8 と RGBA32F の計 7 入力を旧版とバイト比較。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 684.81 | 378.26 | 80.33 | **8.53×** |
| Dispersion=0 | 15.29 | 14.55 | 7.86 | **1.94×** |
| Dispersion=0.3 | 667.15 | 333.84 | 84.06 | **7.94×** |
| Dispersion=6 | 733.99 | 375.85 | 81.11 | **9.05×** |
| Dispersion=20 | 741.25 | 390.89 | 80.10 | **9.25×** |
| Center 0/0 | 724.96 | 340.19 | 79.43 | **9.13×** |
| Center 100/30 | 609.82 | 316.75 | 77.79 | **7.84×** |
<!-- speed:end -->
