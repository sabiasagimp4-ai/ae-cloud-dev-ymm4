# 04 Color Kuwahara

色ごとにサイズが違う Kuwahara フィルター（ペイント調の平滑化）。CPU の SmartFX、8 / 16 / 32 bpc、ストレートアルファ。

| | |
|---|---|
| プラグイン | `crates/color_kuwahara_plugin` → `ColorKuwahara.aex`（表示名 `Color Kuwahara`、カテゴリ `ONMK`、マッチネーム `ONMK ColorKuwahara`） |
| プレビュー | `crates/color_kuwahara_preview`（プラグインの `effect.rs` をそのまま取り込む） |
| 画像処理 | `crates/color_kuwahara_plugin/src/effect.rs`（AE に依存しない。ユニットテストもここ） |
| AE との受け渡し | `crates/color_kuwahara_plugin/src/lib.rs` |

## しくみ

1. **サイズを決める**: 各画素の色相で、6 色（赤・黄・緑・シアン・青・マゼンタ）のサイズの間を直線で補間する
   （例: オレンジは赤と黄の中間）。彩度の低い画素はグレーのサイズに近づく
   （色の濃さ = RGB の最大 − 最小 が「色のしきい値」以上で色相のサイズを 100 % 使う）。
   透明な画素はグレーのサイズ。決めたサイズの地図を「サイズのなめらかさ」の半径でぼかし、色ノイズでサイズが跳ねないようにする。
2. **Kuwahara**: 画素を角に持つ 4 つの正方形（一辺 サイズ+1）の平均と分散を出し、
   重み ((最小の分散 + ε) / (分散 + ε))^シャープさ で平均を混ぜる。分散は輝度とアルファの分散の和。
   シャープさ 0 は 4 つの平均、16 はほぼ一番平らな正方形だけ（古典的な Kuwahara）。
   サイズの端数は前後の整数サイズの結果を補間するので、サイズを動かしてもなめらかに変わる。
3. 正方形はレイヤーの内側だけで計算する（外側の色を作らない）。レイヤーは大きくならない。

**Window**（窓の形）で 2. の窓を選べる:
- **Square**: 上の 4 つの正方形（古典的な Kuwahara、積分画像でサイズによらず同じ速さ）。
- **Circle**: 半径 = サイズの円を、なめらかに重なる 8 つの扇形に分ける。丸い筆跡になる。
  半径を 1/16 px（16 px より上は 1/4 px）に丸めた窓を作り置きして使い回す。
- **Anisotropic**: 構造テンソルで輪郭の向きと強さ A を出し、輪郭に沿って長さ r(1+A)、直角に r/(1+A) の楕円を 8 つの扇形に分ける。
  筆跡が輪郭に沿って流れる。画素ごとにサイズも向きも違うので、窓は画素ごとにその場で作る。
- 扇形の重み付けは Square と同じ（((最小の分散 + ε) / (分散 + ε))^シャープさ）。円・楕円はサイズを動かしても連続的に変わるので補間しない。
  1 画素に満たない窓はその画素のまま。部品は Channel Kuwahara と共通（`ae_kuwahara::sector`）。

- サイズとサイズのなめらかさは**フル解像度の px**。AE が 1/2・1/4 画質で描かせるときは縮小率を掛けるので、どの画質でも同じ見た目になる。
- AE がレイヤーの一部だけを描かせるときは、最大の窓とサイズのなめらかさが届く分だけ広く入力をもらうので、範囲の端でも窓が切れない
  （余白つきの入力から範囲だけ描いた結果が、全体を描いた同じ画素とビット単位で一致することをユニットテストで確かめている）。

- 平均は乗算済みの空間で取り、最後に 1 回だけ戻す（透明な画素の隠れた色が混ざらない。`docs/alpha-contract.ja.md`）。
- 箱の和は積分画像（f64、複数スレッドで作る）から取るので、サイズによらず 1 画素の計算量は同じ（1920×1080 で 1 枚約 0.25 秒、4 コア、aexlo）。
- 使う演算は四則演算・平方根・整数乗だけ（`pow` などの libm を呼ばない）。Windows の `.aex` と Linux のプレビューがビット単位で一致し、スレッド数や AVX2 の有無にもよらない。

積分画像・4 つの正方形の重み付け・端数サイズの補間は `ae_kuwahara`、出力範囲と縮小率・AE との受け渡しは `ae_plugin_kit`（`geometry`、`image`、`ae`）の共通部品で、
[05 Channel Kuwahara](../05_channel_kuwahara/README.md) と共有している。

## パラメーター

インデックスは公開後に変えない（グループの開始・終了も 1 つずつ数える。変数名からディスク ID が作られるので名前も変えない）。

| # | 名前 | 種類 | 既定値 | 内容 |
|---|---|---|---|---|
| 1 | Size Scale | % 0〜400 | 100 | 全部のサイズに掛ける倍率 |
| 2 | Size per Color | グループ開始 | | |
| 3〜8 | Red / Yellow / Green / Cyan / Blue / Magenta | px 0〜200 | 6 | 色相ごとのサイズ |
| 9 | Gray (No Color) | px 0〜200 | 6 | 色の無い画素（グレー・黒・白・透明）のサイズ |
| 10 | （グループ終了） | | | |
| 11 | Color Threshold | % 0〜100 | 15 | この色の濃さで色相のサイズを 100 % 使う（0 = 少しでも色があれば色相のサイズ） |
| 12 | Size Smoothing | px 0〜32 | 2 | サイズの地図をぼかす半径（整数に丸める） |
| 13 | Sharpness | 0〜16 | 4 | 4 つの正方形の選び方の鋭さ |
| 14 | View | Result / Size Map | Result | Size Map: サイズの地図（設定できる最大のサイズが白） |
| 15 | Window | Square / Circle / Anisotropic | Square | 窓の形（v0.3 で最後に追加。既存のプロジェクトの値は変わらない） |

### 速さ（1920×1080、4 コア、ネイティブ）

| 窓 | 既定（全色 6 px） | Size Scale 400 % |
|---|---|---|
| Square | 約 0.25 秒 | 約 0.25 秒 |
| Circle | 約 0.6 秒 | 約 2 秒 |
| Anisotropic | 約 2 秒 | 約 4 秒 |

円・楕円は窓の中の全画素を読むのでサイズの 2 乗で重くなる（中心から各軸 16 歩を超える窓は間引いて読むので上限はある）。1/2 画質なら約 1/4。

## 確認

```bash
cargo test --release --locked -p color_kuwahara_preview                     # L1（effect.rs のテストも走る）
cargo run --release --locked -p color_kuwahara_preview -- --set Yellow=20 --set "View=Size Map"   # L2
scripts/cloud/build.sh kuwahara                                              # dist/ColorKuwahara.aex
scripts/cloud/check.sh dist/ColorKuwahara.aex --depths 8,16,32               # L3
python3 scripts/cloud/parity.py colorkuwahara                                # プレビューと .aex の一致
scripts/cloud/sweep.sh dist/ColorKuwahara.aex scripts/cloud/presets/colorkuwahara-sweep.toml --fuzz 40
cargo run --release --locked -p color_kuwahara_preview -- --downsample 2      # AE の 1/2 画質と同じ条件
```

ユニットテストは総当たりの参照実装との一致、段差が鈍らないこと、色ごとに効き方が変わること
（赤のサイズ 0 なら赤い画素は 1 ビットも変わらない）、白の縁に透明な赤が混ざらないこと、端数サイズの補間、
スレッド数によらず同じ結果、HDR・NaN でも有限、部分レンダーが全体の同じ画素と一致、
1/2 画質でサイズ 2 倍 = フル解像度（サイズの地図は 2 倍、描画はビット単位で同じ）、
Circle / Anisotropic がノイズをならし・平らな所を変えず・段差を鈍らせない、を確かめる。
aexlo は縮小率や部分レンダーを指定できないので、この 2 つはユニットテストとプレビューで確かめている。

## 制限

- Square では大きいサイズで四角い筆跡が見える（古典的な Kuwahara の性質。Circle / Anisotropic で避けられる）。
- Anisotropic は画素ごとに窓を作るので Circle より重い。大きい円・楕円は間引いて読むので、ごく細い線の扱いがわずかに変わることがある。
- 積分画像を全画面分持つ（1920×1080 で約 100 MB、4K で約 400 MB）。
- After Effects 本体ではまだ確認していない（L4）。

## YMM4 版

同じ `effect.rs` を C ABI 化した `crates/color_kuwahara_ffi`（`color_kuwahara_ffi.dll`）と
薄い C# プラグイン `ymm4/`（`ColorKuwaharaYmm4`）で YMM4 でも動く（Spectral / XDoG と同じ方式）。
パラメーターは AE 版と同じ 13 個と、YMM4 版だけの「縦横比」1 個で、f64 スロットは 14 個
（ポップアップ 2 つ＝View / Window は 1 始まりの値で渡す）。縦横比は −100〜100 %、
0 = 1:1、＋で横長、−で縦長。サイズは長い方の辺に効く。どの窓の形でも使える。

8 bit のフレームは、窓の形によらず GPU で計算する（`ae_kuwahara::frame_gpu`）。
Square は累積和なので、サイズを上げてもほとんど重くならない。

- 検証（この VM、2026-11-27）: FFI テスト 19/19 パス（うち FFI 固有 5 件）。
  パリティフィクスチャはパリティ TOML の全 12 ケース × test01/test02 ×
  タイト＋パディング付きストライドで `effect::render` とビット一致
  （比較は premultiplied 空間）。BGRA8 は Size Scale 0（このエフェクトの恒等
  パラメーター集合）でバイト往復が完全一致、float 経路とも一致。
  α=1/2 の premultiplied 往復もビット一致。C# は YMM4Lite 4.57.0.1 に対して
  警告 0 / エラー 0 でビルドでき、DLL 2 本の配置まで確認した。
- Color Threshold の既定スロットは 0.15f32 を f32 のまま 100 倍した
  15.000000953674316（きれいな 15.0 ではない）。f32 に戻すとちょうど 0.15 に
  なることをテストで固定済みで、C# 側のきれいな 15.0 も同じコア値に変換される。
- AE 版との仕様差: ダウンスケール係数（`ds`）が ABI に無いため、サイズと
  Size Smoothing は常時フル解像度（AE の ds=1 相当）で効く。窓はフレームの
  内側だけで計算される（AE のレイヤー端と同じ扱いがアイテムのフレーム端になる）。
- **未確認**: YMM4 本体での表示・動作確認はまだ（実機の YMM4 で確かめること）。
  特にポップアップ 2 つの表示名、Size Smoothing の F0 表示の効きは実機で初確認になる。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 140.95 | 40.27 | 19.19 | **7.35×** |
| Window=Circle | 386.71 | 159.62 | 110.14 | **3.51×** |
| Window=Anisotropic | 1314.92 | 571.20 | 366.95 | **3.58×** |
| View=SizeMap | 29.15 | 20.93 | 7.68 | **3.80×** |
| SizeScale=0 | 50.82 | 26.24 | 10.67 | **4.76×** |
| SizeScale=50 | 143.01 | 40.86 | 19.27 | **7.42×** |
| SizeScale=300 | 144.97 | 41.89 | 19.65 | **7.38×** |
| SizeScale=300,Window=Circle | 818.70 | 281.82 | 209.87 | **3.90×** |
| SizeScale=300,Window=Anisotropic | 2673.84 | 1150.95 | 793.57 | **3.37×** |
| ColorThreshold=0 | 142.92 | 51.92 | 28.28 | **5.05×** |
| ColorThreshold=100 | 143.29 | 40.33 | 19.84 | **7.22×** |
| SizeSmoothing=0 | 154.76 | 39.72 | 15.73 | **9.84×** |
| SizeSmoothing=32 | 145.50 | 41.14 | 20.10 | **7.24×** |
| Sharpness=0,Circle | 373.69 | 160.78 | 105.36 | **3.55×** |
| Sharpness=16,Circle | 396.75 | 167.91 | 108.99 | **3.64×** |
| Sharpness=16,Anisotropic | 1338.49 | 577.65 | 379.86 | **3.52×** |
| sizes 2..24 | 178.17 | 65.57 | 36.31 | **4.91×** |
| sizes 2..24,Circle | 1473.30 | 766.56 | 440.54 | **3.34×** |
| sizes 2..24,Anisotropic | 2733.79 | 1240.95 | 854.15 | **3.20×** |
| Aspect=50,Window=Square | 148.45 | 40.87 | 19.56 | **7.59×** |
| Aspect=50,Window=Circle | 222.03 | 108.94 | 74.07 | **3.00×** |
| Aspect=50,Window=Anisotropic | 725.10 | 341.16 | 222.96 | **3.25×** |
<!-- speed:end -->
