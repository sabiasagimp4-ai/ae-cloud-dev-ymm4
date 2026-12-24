# sketchlines_ffi — SketchLines の C ABI（AE 以外のホスト向け）

`sketchlines_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが
使うのと同一ファイル）を、小さく安定した C ABI で包んだ cdylib。
最初の消費者は `tracks/30_sketchlines/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` /
Track 62 の `contour_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_sketchlines_param_count(void);
int32_t  onmk_sketchlines_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_sketchlines_param_count` — パラメーターの **f64 スロット数（5）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_sketchlines_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
このエフェクトには色・ポップアップ・ポイントのパラメーターが無いため、
展開は無く AE パラメーター 5 個 = f64 スロット 5 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Density | 0〜10 | 1 |
| 1 | Max Length | 0〜10 | 1 |
| 2 | Pen Width | 0〜20 px | 2 |
| 3 | Directionality | 0〜100（%） | 100 |
| 4 | Mix | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（プラグインの `settings()` / プレビューの `parse_settings`）と
  同じ：f64 のまま有効範囲へクランプしてから f32 へ狭める。クランプをすり抜けた
  非有限値（NaN）はコア側の `Settings::sanitized` が既定値へ落とす。
- **ダウンスケール係数 `ds` の喪失は無い**（他のトラックと違い、失うものが
  無いという積極的な主張として書く）：AE 境界でもパラメーターは無倍率で
  読まれる（Pen Width は描画画素そのもの）。半解像度の作業フィールドは
  エフェクト内部の間引き（渡されたフレームの 1/2）で、ホストの `ds` とは
  無関係に AE でも YMM4 でも同じに働く。

## 位置（レイアウトの母集団）について

線のレイアウトは**フレーム全体に依存**する（暗さフィールドはフレームを
各軸 1/2 に間引いたもので、貪欲な被覆はその全体で決まる）。
この ABI はフルフレーム専用で原点パラメーターを持たないため、母集団は
**渡されたフレームそのもの**になる。AE 側ではレイヤー全体が母集団で、
部分描画は全体を描いて切り出す。YMM4 ではアイテムのフレームが母集団に
なるため、アイテムがレイヤーの一部だけを切り出した状態では AE の
レイアウトと一致しない。ホストはアイテムの全体フレームを渡すこと。

## アルファと隠れた色について

コアは入力アルファを素通しし（有限化と 0..1 クリップのみ）、色の出力は
straight な色だけから決まる。したがって premultiplied の往復は
α>0 の画素では正確に一致する。

ただし暗さフィールドは straight な色を**アルファで重み付けせずに**読む
（輝度は透明画素の色でも効く）ため、AE では完全透明画素の「隠れた色」が
フィールドに影響する。この ABI では premultiplied から隠れた色は
復元できず 0（= 最大の暗さ）として読まれるので、**完全透明画素の
近傍では線の配置が AE と変わり得る**。不透明な素材では一切起きない。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。float 形式では HDR 値を切り捨てない。

## メモリ契約

- ストライドはバイト単位。タイトな行サイズ以上であること（余分はパディングとして読み飛ばす）。
  float 形式では 4 の倍数であること。
- バッファの必要サイズは `stride * (height - 1) + width * bytes_per_pixel`。
- `in_ptr == out_ptr`（インプレース）可。入力は全量を読み切ってから出力する。
- float 形式のポインタは 4 バイト境界に整列していること
  （Direct2D の Map が返す Pitch はこの条件を満たす）。
- 幅・高さは 1〜32768。

## ステータスコード

| 値 | 意味 |
|---|---|
| 0 | 成功 |
| -1 | in/out のいずれかが NULL |
| -2 | 幅・高さが範囲外 |
| -3 | 未知の形式 |
| -4 | ストライド不足（または float で 4 の倍数でない） |
| -100 | コアが panic した（出力バッファの内容は不定） |

## スレッド安全性

ラッパーは無状態で、コアは (画像, パラメーター) の純粋関数。どのスレッドからでも、
同時に複数呼んでもよい。panic は境界で捕捉し、C ABI の外へは出さない。

## ビルドと検証

```sh
cargo test --release -p sketchlines_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sketchlines_ffi
# → target/x86_64-pc-windows-msvc/release/sketchlines_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
ケース群＝default / low_density / long_lines / fine_pen_no_direction /
half_mix）で ABI 出力がコアの `effect::render` とビット単位で一致すること、
BGRA8 の往復（Mix 0 の恒等・float 経路との一致）、α=1/2 での premultiplied
往復（出力 α は入力の素通しのため、比較対象はコア出力の premultiplied 化）、
既定値補完（NULL・短い配列・余分な値）とエラーコードを検証する。
