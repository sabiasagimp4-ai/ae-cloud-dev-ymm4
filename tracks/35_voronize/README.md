# Track 35 — Voronize

Voronoi セルモザイク。自作プラグイン Sa_voronize（C++ AE、v1.1.0）の
Rust 移植。各セルはサイト（母点）の位置でサンプルした色で塗られ、
サイト配置はジッタ付き一様グリッド、または密度マップ（輝度／彩度／
色相／エッジ）に従う適応散布の2通り。密度マップはレイヤー自身からも
Map Layer で指定した参照レイヤーからも読める。輪郭線は二等分線への
真の距離で描き、完成フレーム全体に Corner Smooth（loilo-inc/smooth の
スコープ移植、Apache-2.0）を後段で掛けて階段を消す。

## 仕様

| 項目 | 内容 |
|---|---|
| 表示名 / カテゴリ | Voronize / ONMK |
| マッチ名 | `ONMK Voronize` |
| 入力 | レイヤー全体（SmartFX、全体マージン）＋ Map Layer（任意） |
| ビット深度 | 8 / 16 / 32 bpc |
| アルファ | Image はサイトサンプルのアルファ。診断表示（Borders / Distance / Seeds）はアルファ 1 を書く |

## パラメータ（原典の登録順、全 25 個）

グループトピックと Map Histogram のカスタム UI パラメータは省略した
（リポジトリのフラットリスト規約、および調査インデックスの決定）。
Crop to Source Bounds は全体レイヤーレンダリングモデルでは no-op
（原典では出力バッファのトリミングのみ）。

| # | 名前 | 型 | 範囲 | 既定値 |
|---|---|---|---|---|
| 1 | Cell Size | float | 1–2000（スライダ 1–120） | 24 |
| 2 | Independent Width/Height | checkbox | — | off |
| 3 | Cell Width | float | 1–2000（スライダ 1–120） | 24 |
| 4 | Cell Height | float | 1–2000（スライダ 1–120） | 24 |
| 5 | Jitter | % | 0–100 | 100 |
| 6 | Seed | int | 0–10000 | 1 |
| 7 | Sample Mode | popup | Center / Approx Average | Center |
| 8 | Density Mode | popup | Uniform / Luminance / Saturation / Hue / Edge Detect | Uniform |
| 9 | Map Layer | layer | — | なし（＝レイヤー自身） |
| 10 | Invert Map | checkbox | — | off |
| 11 | Map Black Point | % | 0–100 | 0 |
| 12 | Map White Point | % | 0–100 | 100 |
| 13 | Map Gamma | float | 0.10–9.99 | 1 |
| 14 | Density Strength | % | 0–100 | 100 |
| 15 | Min Density | % | 0–100 | 10 |
| 16 | Edge Detect Gain | float | 0–200（スライダ 0–40） | 10 |
| 17 | Show Outline | checkbox | — | on |
| 18 | Edge Width | float | 0–400（スライダ 0–8） | 0 |
| 19 | Edge Color | color | — | 黒 |
| 20 | Edge Opacity | % | 0–100 | 100 |
| 21 | Hard Edge | checkbox | — | off |
| 22 | Output Mode | popup | Image / Borders / Distance / Seeds | Image |
| 23 | Amount | % | 0–100 | 100 |
| 24 | Corner Smooth | % | 0–100 | 50 |
| 25 | Crop to Source Bounds | checkbox | — | off |

## パイプライン

1. **グリッド** — レイヤー中心にアンカーした格子。サイト位置はハッシュ
   （Wang hash 系 `sa_hash`）から決定的に生成し、保存しない。Jitter は
   セル内の ±0.5 セルまでに制限され、固定近傍探索の正確さが保たれる。
2. **密度解析** — ブロック（4×セル）中心の単一サンプルからモード別の
   生密度を出し、フレーム全体の min/max へ自動ストレッチ → Levels
   （黒点／白点／ガンマ）→ 任意で反転。ブロック値のバイリニア補間が
   サブセル中心の生存確率 `pow(a, 0.65)` 曲線を駆動する。
3. **散布** — ブロックを 4×4 サブセルに分け、確率で間引く。1つも
   残らなかったブロックは最高確率のサブセルをフォールバックとして
   必ず1つ置く（＝最低1サイト／ブロック）。
4. **セル決定** — 一様／散布ともリング探索＋保守的早期終了で、25候補の
   全探索（真の二等分線距離）とビット一致する最近傍・境界距離を求める。
   Independent W/H が on のときは正規化空間で最近傍を決めるメトリック
   経路に切り替わる（密度ストレッチは ROI 非依存のため 0..1 固定）。
5. **色** — サイト位置のソース色（Center）か、アルファ重み付き 9 タップ
   平均（Approx Average）。サイトがレイヤー外なら透明（zero-outside、
   原典どおり）。輪郭は両隣セルのアルファ最大値でマスクされる。
6. **後段** — Corner Smooth が完成フレーム全体（ストレート色空間）で
   階段状の境界を三角形面積比でブレンドする。

## Map Layer とキットのレイヤーチェックアウト

このトラックに合わせて `ae_plugin_kit` に汎用のレイヤーチェックアウト
ペアを追加した（`crates/ae_plugin_kit/src/ae.rs`）:

- `pre_render_with_margin_and_layer(in_data, extra, margin, layer_param_index, data)`
  — 通常の入力チェックアウトに加え、指定したレイヤーパラメータを
  チェックアウト ID `LAYER_CHECKOUT_ID`（=1）で、入力と同じ拡張リクエスト
  （現在時刻）でチェックアウトする。レイヤーが未設定・空・取得失敗でも
  プリレンダーは失敗させず、結果矩形にも触れない。
- `smart_render_region_with_layer(extra, filter)` — フィルタに
  `(input, region, Option<&Image> layer, layer_origin, data)` を渡す。
  レイヤーが無い場合は `None`（＝呼び出し側がレイヤー自身への
  フォールバックを決める）。

次の移植（coolblur の深度レイヤー等）は、レイヤーパラメータの AE
パラメータインデックスを渡すだけで再利用できる。プレビューは
`--map PNG` で同じ経路を exercize する。aexlo はレイヤーパラメータを
設定できないため、パリティフィクスチャは自己マップ経路のみを対象とし、
レイヤー経路はプレビューの単体テストと `--map` レンダーで担保する。

## 移植ノート

- 忠実度の方針はリポジトリ標準：原典とのビット一致ではなく、参照実装
  ＋性質テスト＋見た目。ただしプレビュー ⇔ .aex はビット一致が必須
  ゲート（pow は `ae_detmath` 経由）。
- 原典の癖はそのまま再現：中心アンカー格子のはみ出しセルがレイヤー外
  サイトで透明になること、メトリック経路で密度ストレッチを固定する
  こと、フォールバックは「候補ゼロのときだけ」なこと。
- 原典の PreRender マージン式（一様: `ceil(max_axis*1.5)+2`、密度:
  `ceil(max_axis*4*3.5)+3`）は移植済みで単体テストで固定しているが、
  キットの全体レイヤーモデルではチェックアウトには使わない
  （Corner Smooth が完成フレームを必要とするため）。
- レガシー（非 Smart）Render コマンドにはレイヤーチェックアウトが
  無いため、マップはレイヤー自身にフォールバックする（原典の
  未設定時挙動と同じ）。SmartFX 経路が通常経路。

## YMM4 版

`crates/voronize_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/voronize_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。Map Layer（#9）はレイヤー
参照なのでスロットを持たず、Edge Color が 3 スロットに展開されるため、
AE パラメーター 25 個に対してスロットは 26 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Cell Size | px | 24 |
| 1 | Independent Width/Height | 0/1 | 0 |
| 2 | Cell Width | px | 24 |
| 3 | Cell Height | px | 24 |
| 4 | Jitter | % | 100 |
| 5 | Seed | 整数 | 1 |
| 6 | Sample Mode | popup（1=Center / 2=Approx Average） | 1 |
| 7 | Density Mode | popup（1=Uniform / 2=Luminance / 3=Saturation / 4=Hue / 5=Edge Detect） | 1 |
| 8 | Invert Map | 0/1 | 0 |
| 9 | Map Black Point | % | 0 |
| 10 | Map White Point | % | 100 |
| 11 | Map Gamma | — | 1 |
| 12 | Density Strength | % | 100 |
| 13 | Min Density | % | 10 |
| 14 | Edge Detect Gain | — | 10 |
| 15 | Show Outline | 0/1 | 1 |
| 16 | Edge Width | px | 0 |
| 17–19 | Edge Color | R, G, B（0〜1） | 0, 0, 0 |
| 20 | Edge Opacity | % | 100 |
| 21 | Hard Edge | 0/1 | 0 |
| 22 | Output Mode | popup（1=Image / 2=Borders / 3=Distance / 4=Seeds） | 1 |
| 23 | Amount | % | 100 |
| 24 | Corner Smooth | % | 50 |
| 25 | Crop to Source Bounds | 0/1 | 0 |

検証（2026-11-27、この VM で実施）：

- FFI テスト **24/24 通過**（うち FFI 固有 5 件、残りはコアのテスト）：
  パリティフィクスチャ（test01/test02、パリティ TOML と同じ 19 ケース＝
  全て自己マップ経路）で ABI 出力が `effect::render` とビット一致
  （タイト＋パディング付きストライド）。比較は premultiplied 空間
  （Voronize の出力 α はサンプル画素由来で、セルごとに変わりうるため）。
  BGRA8 は Amount 0 でバイト往復が完全一致、float 経路とも一致。
  α=1/2 の premultiplied 往復もビット一致。既定値補完（NULL・短い
  配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p voronize_ffi` で `voronize_ffi.dll`（264,192 B）
  を生成（警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\VoronizeYmm4\` に `VoronizeYmm4.dll` と `voronize_ffi.dll`
  を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。
- AE 版との差：**Map Layer は無い**（密度マップは常にフレーム自身＝
  AE 版で未設定にしたときの挙動。レガシー Render 経路も同じ
  フォールバック）。Cell Size 等のダウンスケール倍率（`ds`）は無し
  （常時フル解像度＝AE の `ds = 1` 相当）。格子はフレーム中心アンカーで
  母集団はアイテムのフレーム全体（AE 版はレイヤー全体が母集団なので、
  アイテムがレイヤーの一部だけを占める場合は位相と密度の効きが
  変わり得る）。Seed は ABI では f64 で受けて 0 方向へ切り捨ててから
  クランプする（AE 境界は整数スライダー）。Crop to Source Bounds は
  コアが読まない no-op で、スロットは順序の忠実さのためだけに存在する。
  % 既定値は AE 登録式（f32 の割合 × 100.0）で組み立てるため、
  Min Density の既定はちょうど 10 になる（Track 67 型の f32 widening
  ズレは起きない）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 110.05 | 16.28 | 8.59 | **12.82×** |
| Density=Uniform,Sample=ApproxAverage | 120.97 | 16.82 | 8.73 | **13.85×** |
| Density=Luminance,Sample=Center | 123.19 | 15.29 | 8.05 | **15.30×** |
| Density=Luminance,Sample=ApproxAverage | 139.83 | 15.58 | 8.23 | **17.00×** |
| Density=Saturation,Sample=Center | 131.29 | 15.62 | 8.47 | **15.50×** |
| Density=Saturation,Sample=ApproxAverage | 141.32 | 15.37 | 8.11 | **17.42×** |
| Density=Hue,Sample=Center | 123.42 | 15.58 | 8.17 | **15.10×** |
| Density=Hue,Sample=ApproxAverage | 136.15 | 15.42 | 8.31 | **16.38×** |
| Density=EdgeDetect,Sample=Center | 129.35 | 15.86 | 8.72 | **14.83×** |
| Density=EdgeDetect,Sample=ApproxAverage | 141.71 | 16.05 | 8.65 | **16.38×** |
| Output=Borders | 108.40 | 18.85 | 9.66 | **11.22×** |
| Output=Distance | 103.44 | 23.68 | 11.15 | **9.28×** |
| Output=Seeds | 104.72 | 17.00 | 8.29 | **12.63×** |
| CellSize=4 | 145.93 | 31.38 | 21.03 | **6.94×** |
| CellSize=120 | 99.37 | 13.05 | 7.02 | **14.16×** |
| Independent 60x12 | 132.50 | 16.02 | 8.26 | **16.03×** |
| Jitter=0 | 93.01 | 13.53 | 5.47 | **17.01×** |
| InvertMap,Density=Luminance | 126.25 | 15.50 | 8.34 | **15.13×** |
| EdgeWidth=2 | 105.86 | 18.78 | 10.50 | **10.09×** |
| EdgeWidth=8 | 104.87 | 22.29 | 12.87 | **8.15×** |
| EdgeWidth=2,HardEdge | 116.45 | 21.59 | 13.19 | **8.83×** |
| EdgeWidth=2,ShowOutline=0 | 105.09 | 15.89 | 8.37 | **12.56×** |
| EdgeWidth=2,CornerSmooth=0 | 73.06 | 16.22 | 7.56 | **9.66×** |
| EdgeWidth=2,CornerSmooth=100 | 105.19 | 18.31 | 10.64 | **9.88×** |
| Amount=0 | 102.99 | 17.17 | 9.68 | **10.64×** |
| Amount=50 | 106.41 | 18.65 | 10.78 | **9.87×** |
| CropToSource=1 | 100.31 | 15.51 | 8.20 | **12.24×** |
<!-- speed:end -->
