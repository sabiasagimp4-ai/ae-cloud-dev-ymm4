# color_kuwahara_ffi — Color Kuwahara の C ABI（AE 以外のホスト向け）

`color_kuwahara_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが
使うのと同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/04_color_kuwahara/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_color_kuwahara_param_count(void);
int32_t  onmk_color_kuwahara_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_color_kuwahara_param_count` — パラメーターの **f64 スロット数（14）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_color_kuwahara_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
このエフェクトに色パラメーターは無い（色相ごとのサイズは通常のスライダー）ため、
AE パラメーター 13 個 = f64 スロット 13 個（展開は無い）と、AE 版に無い
縦横比 1 個（末尾、%、-100〜100、既定 0 = 1:1、＋で横長、−で縦長）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Size Scale | 0〜400（%） | 100 |
| 1 | Red | 0〜200（px） | 6 |
| 2 | Yellow | 0〜200（px） | 6 |
| 3 | Green | 0〜200（px） | 6 |
| 4 | Cyan | 0〜200（px） | 6 |
| 5 | Blue | 0〜200（px） | 6 |
| 6 | Magenta | 0〜200（px） | 6 |
| 7 | Gray (No Color) | 0〜200（px） | 6 |
| 8 | Color Threshold | 0〜100（%） | 15（下記注） |
| 9 | Size Smoothing | 0〜32（px） | 2 |
| 10 | Sharpness | 0〜16（整数） | 4 |
| 11 | View | 1=Result / 2=Size Map | 1 |
| 12 | Window | 1=Square / 2=Circle / 3=Anisotropic | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- Color Threshold の既定スロットは、コアの既定値 0.15f32 を f32 のまま 100 倍して
  広げた **15.000000953674316** で、きれいな 15.0 ではない（Track 80 physarum2 の
  Population と同型）。`settings_from` で f32 に戻すとちょうど 0.15f32 になることを
  テストで固定してある。ホストが AE と同じきれいな 15.0 を渡しても変換結果は
  同じコア値になるので、描画は一致する。
- Sharpness は AE では整数スライダーだが ABI は f64 のみのため、小数側は
  0 方向へ切り捨ててから有効範囲にクランプする（整数はそのまま通る）。
- ポップアップ（View / Window）は AE と同じ 1 始まりの値で渡し、コア自身の
  `from_popup` で写像する（未知の値は先頭の項目に落ちる、AE と同じ）。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  サイズと Size Smoothing は AE では `ds` で拡縮されるが、ホストはフルフレームを
  渡すため無倍率（AE のフル解像度描画 = `ds = 1` 相当）で効く。
- 窓はレイヤー（= フレーム）の内側だけで計算され、外側の色は作られない。
  そのため部分チェックアウトの概念は無く、FFI の出力は `effect::render` の
  全体描画とビット単位で一致する。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは平均を乗算済み空間で取り、隠れた色が可視画素へ混ざらない設計なので
見た目には影響しない）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p color_kuwahara_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p color_kuwahara_ffi
# → target/x86_64-pc-windows-msvc/release/color_kuwahara_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
12 ケース＝default / per_color / scale_threshold / sharpness0_nosmooth /
sharpness16_smooth8 / big_fractional / size_map / all_zero / circle /
circle_per_hue_fractional / anisotropic / anisotropic_large）で ABI 出力が
コアの `effect::render` とビット単位で一致すること（比較は premultiplied 空間：
コアは出力 α をブレンド結果から決めるため）、BGRA8 の往復（Size Scale 0 の
恒等・float 経路との一致）、α=1/2 での premultiplied 往復、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
