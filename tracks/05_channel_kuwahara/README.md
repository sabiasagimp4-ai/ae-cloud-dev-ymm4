# 05 Channel Kuwahara

色空間の3チャンネル（R・G・B / Y・Cb・Cr / L・a・b）をそれぞれ別のサイズで Kuwahara にかけて、合成し直すフィルター
（初期値 RGB、3 / 6 / 9 px、Square）。チャンネルごとに選ぶ窓が違うので、輪郭や筆跡が色ごとにずれて、色収差・版ずれのような縁取りになる。
YCbCr で明るさを小さく・色を大きくすると、輪郭はくっきりしたまま色だけが絵の具のように溶ける。
CPU の SmartFX、8 / 16 / 32 bpc、ストレートアルファ。

| | |
|---|---|
| プラグイン | `crates/channel_kuwahara_plugin` → `ChannelKuwahara.aex`（表示名 `Channel Kuwahara`、カテゴリ `ONMK`、マッチネーム `ONMK ChannelKuwahara`） |
| プレビュー | `crates/channel_kuwahara_preview`（プラグインの `effect.rs` をそのまま取り込む） |
| 画像処理 | `crates/channel_kuwahara_plugin/src/effect.rs`（ユニットテストもここ） |
| AE との受け渡し | `crates/channel_kuwahara_plugin/src/lib.rs` |

## 使い回している部品（Color Kuwahara と共通）

`ae_kuwahara`:

- `kuwahara`: 積分画像（複数スレッドで作る）、4 つの正方形の重み付け（`quadrants`、分散の求め方は呼び出し側が渡す）、端数サイズの補間
- `sector`: 円・楕円の窓（8 つの扇形、多項式の重み）、構造テンソルによる輪郭の向き、窓の作り置き（向きごと・半径ごと）

`ae_color`: RGB ⇄ YCbCr（BT.709）・Lab（リニア sRGB、D65、100 で割った値）の変換。libm を使わない

`ae_plugin_kit`:

- `geometry`: 出力範囲（`Region`）と AE の縮小率（`Downsample`）
- `simd::with_avx2`: AVX2 のある CPU では同じ計算を AVX2 でコンパイルした版で走らせる（結果はビット単位で同じ）
- `image`、`ae::pre_render_with_margin` / `ae::smart_render_region`（余白つきで入力をもらい、出力範囲だけ計算する）

## しくみ

各チャンネル c について（サイズ = チャンネルのサイズ × Size Scale × AE の縮小率）:

- 窓の中の領域ごとに平均と、**そのチャンネルだけ**の分散（乗算済みの値の分散 + アルファの分散）を出し、
  重み ((最小の分散 + ε) / (分散 + ε))^Sharpness で平均を混ぜる。
  - **Square**: 画素を角に持つ 4 つの正方形（一辺 サイズ+1）。積分画像から取るのでサイズによらず同じ速さ。端数サイズは前後の整数サイズを補間。
  - **Circle**: 半径 = サイズの円を 8 つの扇形に分ける（扇形どうしはなめらかに重なる多項式の重み、縁で 0）。丸い筆跡になる。サイズを動かしても連続的に変わる。
  - **Anisotropic**: 構造テンソル（Sobel 勾配を 2 px の箱で 2 回ならす）で輪郭の向きと強さ A を出し、
    輪郭に沿って長さ r(1+A)、直角に r/(1+A) の楕円を 8 つの扇形に分ける。筆跡が輪郭に沿って流れる。
    向きは 32 段階（半周）、A は 8 段階に丸めて、窓の重みを作り置きする。
- サイズ 0（または 1 画素に満たない円）のチャンネルはそのまま。
- 色空間: YCbCr は BT.709（フルレンジ）。Lab は値を線形 sRGB（D65）とみなす（線形化したプロジェクトなら正しい Lab、
  通常のプロジェクトでは Lab に近い空間）。L・a・b は 100 で割って使う。どちらも逆変換で戻す。
- 平均は乗算済みの空間で取り、1 回だけ割り戻す（透明な画素の隠れた色が混ざらない）。**アルファは入力のまま**（形は変わらない）。完全に透明な画素の色は 0。
- 3 チャンネルを 1 回の走査でまとめて計算する。Square は 7 値の積分画像を 1 つだけ作る。
- 四則演算・平方根・整数乗だけ（Lab の立方根はニュートン法、向きの角度は多項式）。プレビューと `.aex` はビット単位で一致し、
  スレッド数・AVX2 の有無にもよらない。

### プレビューの画質と部分レンダー

- サイズは**フル解像度の px**。AE が 1/2・1/4 画質で描かせるときは縮小率を掛けるので、どの画質でも同じ見た目になる。
- AE がレイヤーの一部だけを描かせるときは、窓が届く分（Anisotropic は構造テンソルの分も）だけ広く入力をもらうので、範囲の端でも窓が切れない。

### 速さ（1920×1080、4 コア、ネイティブ）

| 窓 | 既定 3/6/9 | Size Scale 400 % |
|---|---|---|
| Square | 約 0.15 秒 | 約 0.2 秒 |
| Circle | 約 1 秒 | 約 4 秒 |
| Anisotropic | 約 2 秒 | 約 3 秒 |

円・楕円は窓の中の全画素を読むので、サイズの 2 乗で重くなる。中心から各軸 16 歩を超える窓は間引いて読む（重さに上限がある）。
1/2 画質なら約 1/4 の時間（Anisotropic で約 0.2 秒）。

## パラメーター

| # | 名前 | 種類 | 既定値 |
|---|---|---|---|
| 1 | Color Space | RGB / YCbCr / Lab | RGB |
| 2 | Size 1 (R/Y/L) | px 0〜200 | 3 |
| 3 | Size 2 (G/Cb/a) | px 0〜200 | 6 |
| 4 | Size 3 (B/Cr/b) | px 0〜200 | 9 |
| 5 | Size Scale | % 0〜400 | 100 |
| 6 | Window | Square / Circle / Anisotropic | Square |
| 7 | Sharpness | 0〜16 | 4 |
| 8 | View | Result / Channel 1 / Channel 2 / Channel 3 | Result（そのチャンネルの結果をグレーで表示。Cb・Cr・a・b は 0 が中間のグレー） |

インデックスと変数名は公開後に変えない（`docs/parameter-compatibility.ja.md`）。

## 確認

```bash
cargo test --release --locked -p channel_kuwahara_preview
cargo run --release --locked -p channel_kuwahara_preview -- --set "Color Space=YCbCr" --set "Size 1 (R/Y/L)=2" --set Window=Anisotropic
cargo run --release --locked -p channel_kuwahara_preview -- --downsample 2     # AE の 1/2 画質と同じ条件
scripts/cloud/build.sh channel                                   # dist/ChannelKuwahara.aex
scripts/cloud/check.sh dist/ChannelKuwahara.aex --depths 8,16,32
python3 scripts/cloud/parity.py channelkuwahara
scripts/cloud/sweep.sh dist/ChannelKuwahara.aex scripts/cloud/presets/channelkuwahara-sweep.toml --fuzz 30
```

ユニットテスト:
- チャンネルごとに総当たりの参照実装と一致、チャンネルが独立、サイズ 0 のチャンネルは変わらない。
- 段差が鈍らない（3 つの窓 × 3 つの色空間）、白の縁に透明な赤が混ざらない、端数サイズの補間。
- **部分レンダー**: 余白つきの入力から範囲だけ描いた結果が、全体を描いた同じ画素とビット単位で一致（3 つの窓、端と中央）。
- **縮小率**: 1/2 画質でサイズ 4/6/10 = フル解像度でサイズ 2/3/5（Square・Circle でビット単位で一致）。
- 色空間の往復、YCbCr で Y のサイズ 0 なら明るさが変わらない、円・楕円がノイズをならして平らな所を変えない。
- スレッド数によらず同じ（3 つの窓 × 2 つの色空間）、HDR・NaN でも有限。

aexlo は縮小率や部分レンダーを指定できないので、この 2 つは L3 ではなくユニットテストとプレビュー（`--downsample`）で確かめている。

## 制限

- Lab は入力を線形とみなす（sRGB のガンマを外さない）。
- Anisotropic の向きは 32 段階に丸める（約 5.6°）。大きい円・楕円は間引いて読むので、ごく細い線の扱いがわずかに変わることがある。
- 縮小率が縦横で違うとき、Anisotropic の向きは縮小後の画素で測る。
- After Effects 本体ではまだ確認していない（L4）。

## YMM4 版

`crates/channel_kuwahara_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/channel_kuwahara_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。このエフェクトには色パラメーターが
無いので、AE パラメーター 8 個がそのまま 8 スロット、最後に YMM4 版だけの縦横比が付いて 9 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Color Space | ポップアップ（1 = RGB / 2 = YCbCr / 3 = Lab） | 1 |
| 1 | Size 1 (R/Y/L) | px（有効 0–200、スライダー 0–40） | 3 |
| 2 | Size 2 (G/Cb/a) | px | 6 |
| 3 | Size 3 (B/Cr/b) | px | 9 |
| 4 | Size Scale | %（有効 0–400、スライダー 0–200） | 100 |
| 5 | Window | ポップアップ（1 = Square / 2 = Circle / 3 = Anisotropic） | 1 |
| 6 | Sharpness | 整数 0–16 | 4 |
| 7 | View | ポップアップ（1 = Result / 2〜4 = Channel 1〜3） | 1 |
| 8 | 縦横比 | %（−100〜100、＋で横長、−で縦長。サイズは長い方の辺） | 0 |

8 bit のフレームは、窓の形と色空間によらず GPU で計算する（`ae_kuwahara::frame_gpu`）。
Square は累積和なので、サイズを上げてもほとんど重くならない。

検証（この VM で実施）：

- FFI テスト **19/19 通過**（FFI 固有 5 件 + コアのテスト 14 件）：パリティ
  フィクスチャ（test01・test02、パリティ TOML の全 13 ケース）で ABI 出力が
  `effect::render` とビット一致（タイト＋パディング付きストライド）。
  BGRA8 は恒等パラメーター集合（全サイズ 0。このエフェクトには Amount が無い）
  でバイト往復が完全一致、float 経路とも一致。α=1/2 の premultiplied 往復も
  ビット一致（比較対象はコア出力の premultiplied 化）。既定値補完
  （NULL・短い配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p channel_kuwahara_ffi` で `channel_kuwahara_ffi.dll` を
  生成（警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\ChannelKuwaharaYmm4\` に `ChannelKuwaharaYmm4.dll` と
  `channel_kuwahara_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特にポップアップ 3 つ（Color Space /
  Window / View）の表示名と Sharpness の丸めは実機で初確認になる。
- AE 版との差：サイズが AE のダウンスケール係数（`ds`）で拡縮されない
  （ABI に無いため常時フル解像度＝AE の ds=1 相当）。位置依存性は無い
  （窓は各画素中心・端はクランプ）ので、原点のずれによる見た目の差はない。
  Size Scale はコアが f32 の分数で保持し、境界では AE と同じく f32 で
  100 で割るため、既定値 100 は正確に 1.0 になる。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 97.46 | 34.12 | 14.56 | **6.69×** |
| RGB,Circle | 817.95 | 201.72 | 139.29 | **5.87×** |
| RGB,Anisotropic | 1053.78 | 379.40 | 235.22 | **4.48×** |
| YCbCr,Square | 113.87 | 35.29 | 14.31 | **7.96×** |
| YCbCr,Circle | 822.24 | 191.24 | 140.48 | **5.85×** |
| YCbCr,Anisotropic | 1046.01 | 375.66 | 235.72 | **4.44×** |
| Lab,Square | 181.33 | 49.83 | 34.02 | **5.33×** |
| Lab,Circle | 910.09 | 212.24 | 170.94 | **5.32×** |
| Lab,Anisotropic | 1120.46 | 393.95 | 254.21 | **4.41×** |
| View=Ch1 | 94.88 | 28.99 | 7.64 | **12.41×** |
| View=Ch2 | 96.31 | 29.32 | 7.83 | **12.30×** |
| View=Ch3 | 97.30 | 29.78 | 7.79 | **12.49×** |
| SizeScale=0 | 9.77 | 9.34 | 1.87 | **5.22×** |
| SizeScale=200 | 96.93 | 34.90 | 14.40 | **6.73×** |
| SizeScale=200,Circle | 1594.65 | 328.49 | 253.31 | **6.30×** |
| SizeScale=200,Anisotropic | 1704.15 | 575.02 | 360.29 | **4.73×** |
| Sharpness=0,Circle | 771.76 | 182.32 | 131.72 | **5.86×** |
| Sharpness=16,Circle | 805.36 | 193.45 | 140.07 | **5.75×** |
| Size=0/0/0 | 11.44 | 10.60 | 2.03 | **5.64×** |
| Size=40/40/40 | 99.53 | 36.79 | 15.48 | **6.43×** |
| Aspect=50,Window=Square | 140.46 | 39.47 | 18.38 | **7.64×** |
| Aspect=50,Window=Circle | 463.88 | 135.02 | 91.21 | **5.09×** |
| Aspect=50,Window=Anisotropic | 633.27 | 248.61 | 158.87 | **3.99×** |
<!-- speed:end -->
