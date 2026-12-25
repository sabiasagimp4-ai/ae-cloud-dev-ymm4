# 15 Anamorphic

アナモルフィックレンズの「ストリークとグローの半分」を再現するフィルター
（Masaki Kawase, "Subtle Anamorphic Lens Effects", SIGGRAPH 2015 Course
"Real-time Rendering of Physically Based Optical Effect in Theory and Practice"）。
シリンドリカルな前玉で水平方向だけ圧縮して撮るため、ボケは縦長の楕円になり、
明るい点は水平の青いストリークを引く。その見た目を、ハイライト抽出＋方向性ブラーの
加算合成で作る。CPU の SmartFX、8 / 16 / 32 bpc、ストレートアルファ。

| | |
|---|---|
| プラグイン | `crates/anamorphic_plugin` → `Anamorphic.aex`（表示名 `Anamorphic`、カテゴリ `ONMK`、マッチネーム `ONMK Anamorphic`） |
| プレビュー | `crates/anamorphic_preview`（プラグインの `effect.rs` をそのまま取り込む） |
| 画像処理 | `crates/anamorphic_plugin/src/effect.rs`（ユニットテストもここ） |
| AE との受け渡し | `crates/anamorphic_plugin/src/lib.rs` |

## 使い回している部品

`ae_plugin_kit`:

- `image`、`geometry`（`Region`）、`parallel::for_each_row_chunk`（ブラーを行並列）
- `ae::pre_render_with_margin` / `ae::smart_render_region`（レイヤー全体をもらって範囲を切り出す）

`ae_detmath`:

- sRGB のべき（2.4 / 1/2.4）とガウス重みの `exp`（libm を使わない決定的な実装。
  プラットフォームの libm の末尾ビット差でプレビューと `.aex` が食い違うのを防ぐ）

それ以外の演算は f32 の `+`・`−`・`*`・`/` だけ（累積の順序も固定）。

## しくみ

Python の試作（`optical_daily_prototypes2.py` の `fx_anamorphic`）のパイプラインをそのまま、
パラメーター化したもの。既定値は試作の定数そのままで、既定の見た目は試作と一致する。

1. **リニア化**: 入力を sRGB からリニアへ（sRGB EOTF）。HDR（> 1.0）も単調なべきでそのまま通る。
2. **ブライトパス**: リニア輝度（Rec. 709）に対する smoothstep マスク
   （`Threshold` で開き始め、`Threshold + 0.44` で全開。試作の 0.74 → 1.18）を色に掛ける。
3. **ストリーク**: ブライトパスを水平 1D ガウスでぼかす。長い方（σ = `Streak Length`）＋
   短い方（σ = `Streak Length × 16/55`、重み 0.5）の和に、固定の青ティント
   （0.55, 0.75, 1.35）を掛けて `Streak Intensity` 倍で加算する。
4. **ボケグロー**: ブライトパスを縦長ガウス（σ_y = 7 固定、σ_x = `7 × Bokeh Aspect`）で
   ぼかし、`Bokeh Intensity` 倍で加算する。
5. **戻し**: 合計を sRGB へ符号化して返す（負の光は 0 に切る。上限は切らない）。

### 試作との対応と差異

| 試作の定数 | 本実装 |
|---|---|
| ブライトパス lo = 0.74 / hi = 1.18 | パラメーター `Threshold`（既定 0.74）＋ ニー幅 0.44 固定 |
| ストリーク σ = 55（長い方） | パラメーター `Streak Length`（既定 55） |
| ストリーク σ = 16、重み 0.5 | `Streak Length × 16/55`、重み 0.5（固定） |
| ストリークのゲイン 0.55 | パラメーター `Streak Intensity`（既定 0.55） |
| ティント (0.55, 0.75, 1.35) | 固定（パラメーター化していない） |
| ボケ σ = (7.0, 1.8) | σ_y = 7 固定、σ_x = `7 × Bokeh Aspect`（既定の Aspect = 1.8/7 ≈ 0.257） |
| ボケのゲイン 0.45 | パラメーター `Bokeh Intensity`（既定 0.45） |

差異（見た目の裾だけに効くもの）:

- ガウスカーネルの打ち切りは**リポジトリの慣例（3σ + 1、Track 10 と同じ）**で、
  試作の scipy（4σ）より短い。正規化し直すので差は裾の 0.3% 未満。
- ブラーの端処理は**端クランプ**（Track 10 と同じ）。試作の scipy は reflect（鏡像）だったので、
  画面端の明部のストリークの裾だけがわずかに違う。試作との実測差は
  A で平均 0.0002 / 最大 0.11（右端の明部）、B で平均 0.0000013 / 最大 0.004。
- 試作は RGB のみの処理でアルファを持たない。本実装はアルファをそのまま通す（下記）。

### アルファ・HDR

- 色はストレートのまま処理し、**アルファは変更しない**（先に有限化し、0〜1 に切るだけ）。
  ブライトパスのマスクは色の輝度だけで決まる（試作どおり。透明画素の色も寄与する）。
- 値は先に有限化する（NaN は 0）。色は切らないので、HDR のハイライトは有限のまま
  ストリークを引く（1e9 の入力でも発散しないことをテストで確認）。

### プレビューの画質と部分レンダー

- ストリークはフレームの端まで届くので、SmartPreRender で**レイヤー全体**をもらい、
  全体を処理してから要求範囲を切り出す（部分レンダーは全体レンダーの同じ画素と
  ビット単位で一致）。
- σ は**描画画素そのまま**（AE の縮小率で割り引かない）。1/2 画質ではレイヤーが
  半分の寸法になるので、同じ長さでも相対的には 2 倍長く効く。

### 速さ（ネイティブ、この VM で実測）

既定設定で 1170×656 が約 0.8 秒、1920×1080 が約 5.8 秒（2026-11-27 の一斉計測）。コストはストリークの
カーネル長（`Streak Length` に比例）と画素数で決まる。aexlo（Wine）経由の
1920×1080 は 1 枚 5〜7 秒だった（check.sh の実測、Wine のオーバーヘッド込み）。

## パラメーター

| # | 名前 | 種類 | 既定値 |
|---|---|---|---|
| 1 | Threshold | 0〜2（ブライトパスが開き始めるリニア輝度。全開は +0.44） | 0.74 |
| 2 | Streak Intensity | 0〜10（ストリークの加算ゲイン） | 0.55 |
| 3 | Streak Length | 0〜500（長いストリークの σ、画素） | 55 |
| 4 | Bokeh Intensity | 0〜10（ボケグローの加算ゲイン） | 0.45 |
| 5 | Bokeh Aspect | 0〜1（ボケの横 σ の縦 σ に対する比。0 で縦線、1 で円） | 0.257（= 1.8/7） |

インデックスと変数名は公開後に変えない（`docs/parameter-compatibility.ja.md`）。

## YMM4 版

`crates/anamorphic_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/anamorphic_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色・ポイントのパラメーターは
無いので展開はなく、AE パラメーター 5 個に対してスロットも 5 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Threshold | そのまま（有効 0〜2） | 0.74 |
| 1 | Streak Intensity | そのまま（有効 0〜10） | 0.55 |
| 2 | Streak Length | 画素 σ（有効 0〜500） | 55 |
| 3 | Bokeh Intensity | そのまま（有効 0〜10） | 0.45 |
| 4 | Bokeh Aspect | 比（有効 0〜1） | 0.25714287（= 1.8/7、f32 を広げた値） |

検証（この VM で実施）：

- FFI テスト **16/16 通過**（うち FFI 固有 5 件、コアのテスト 11 件を
  取り込み）：パリティフィクスチャ（test01・test02、パリティ TOML の
  4 ケース＝default / off / streak_off / strong）で ABI 出力が
  `effect::render` とビット一致（原寸、タイト＋パディング付きストライド）。
  BGRA8 は両ゲイン 0（恒等）でバイト往復が完全一致、float 経路とも一致。
  α=1/2 の premultiplied 往復もビット一致（コアは α を素通しするが、
  比較対象はコア出力の premultiplied 化）。既定値補完（NULL・短い配列・
  余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p anamorphic_ffi` で `anamorphic_ffi.dll` を生成
  （警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\AnamorphicYmm4\` に `AnamorphicYmm4.dll` と
  `anamorphic_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特に Bokeh Aspect の小さい値での縦線化と、
  アイテムがフレーム全体でない場合のストリークの届き方は実機で初確認になる。
- AE 版との差：ストリークはフレーム端まで届くため、YMM4 ではアイテムの
  フレームが母集団になる（AE はレイヤー全体が母集団）。同じ画素同士なら
  出力はビット一致する。σ は AE でも `ds` で拡縮されないため倍率の差は
  無く、既定値も f32 をそのまま広げたもの同士で一致する（Bokeh Aspect は
  f32 の 1.8/7 を広げた値でピン留め済み）。premultiplied 経由では α=0 の
  画素の隠れた色は復元できず、その画素はストリークを引かない。

## 確認

```bash
cargo test --release --locked -p anamorphic_preview
cargo run --release --locked -p anamorphic_preview -- --set "Streak Intensity=0"
cargo run --release --locked -p anamorphic_preview -- --set "Threshold=0.4" --set "Streak Intensity=1.5"
scripts/cloud/build.sh anamorphic                                # dist/Anamorphic.aex
scripts/cloud/check.sh dist/Anamorphic.aex --depths 8,16,32
python3 scripts/cloud/parity.py anamorphic
```

ユニットテスト:
- 既定値が試作の定数と一致する（閾値 0.74、ゲイン 0.55 / 0.45、σ 55、Aspect = 1.8/7）。
- 両ゲイン 0 で入力と画素単位で一致する（sRGB 往復もしない）。
- 閾値未満の平らな絵には何も足されず、sRGB 往復の誤差の範囲で戻る。
- ストリークは水平方向にだけ伸びる（点光源の行の外は正確に黒のまま、行内では青が一番強い）。
- ボケグローは縦に長い（縦 5 画素先が横 5 画素先より 10 倍以上明るい）。Aspect = 1 では円形になる。
- アルファは一切変わらない。部分レンダー = 全体レンダーの切り出し、スレッド数によらず同じ、
  HDR・NaN でも有限値で、HDR の画素は自身もグローで増える。

## 制限

- 入力を sRGB 符号化として扱い内部でリニア化する。AE の作業スペースがリニア（32 bpc）の
  プロジェクトでは二重に変換される形になる（試作の見た目を正としたための選択）。
- ボケの σ_y（7）とストリークの短い方の比率（16/55）、ティントは固定で、
  解像度にも連動しない。大きなフレームでは相対的に細くなる。
- Kawase の元レシピにある多段のダウンスンプルパスや楕円絞りのギャザーは入れていない
  （試作の簡略版が正）。
- After Effects 本体ではまだ確認していない（L4）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、AMD EPYC 9V74（Linux、CPU 0・1 に固定）の 2 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。各パターンで BGRA8 と RGBA32F の計 7 入力を旧版とバイト比較。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 271.81 | 243.45 | 150.44 | **1.81×** |
| Threshold=0 | 779.96 | 737.10 | 649.83 | **1.20×** |
| Threshold=2 | 257.68 | 213.78 | 137.02 | **1.88×** |
| StreakIntensity=0 | 258.74 | 207.70 | 118.76 | **2.18×** |
| StreakIntensity=3 | 292.81 | 232.96 | 144.92 | **2.02×** |
| StreakLength=0 | 264.83 | 197.07 | 126.72 | **2.09×** |
| StreakLength=10 | 238.55 | 200.30 | 132.35 | **1.80×** |
| StreakLength=200 | 333.89 | 282.91 | 195.07 | **1.71×** |
| BokehIntensity=0 | 215.37 | 159.71 | 84.59 | **2.55×** |
| BokehIntensity=3 | 292.58 | 238.11 | 145.99 | **2.00×** |
| BokehAspect=0 | 291.47 | 230.92 | 146.03 | **2.00×** |
| BokehAspect=1 | 262.45 | 231.95 | 145.33 | **1.81×** |
<!-- speed:end -->
