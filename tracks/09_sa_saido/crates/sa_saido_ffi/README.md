# sa_saido_ffi — Sa_saido の C ABI（AE 以外のホスト向け）

`sa_saido_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/09_sa_saido/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` /
Track 48 の `toon_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_sa_saido_param_count(void);
int32_t  onmk_sa_saido_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_sa_saido_param_count` — パラメーターの **f64 スロット数（3）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_sa_saido_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポイントのパラメーターは無いので展開はなく、AE パラメーター 3 個 =
f64 スロット 3 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | 色空間 | ポップアップ 1〜25 | 2（CIELAB） |
| 1 | 彩度 | 0〜400（%、スライダー上限 200） | 100 |
| 2 | 入力のガンマ | ポップアップ 1〜5 | 1（sRGB） |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`sa_saido_plugin` の `settings`）と同一：ポップアップは
  コア自身の `space_from_popup` / `transfer_from_popup` を通り（範囲外は
  既定値へフォールバック、AE と同じ）、彩度は f32 に落として 100 で割る。
  スロットは f64 で届くため、ポップアップ値は 0 方向への切り捨てで整数化する
  （整数値はそのまま通る）。
- 彩度の範囲クランプと非有限値の扱いはコアの `render` 内部で行われる
  （0〜400 %、NaN は 100 %）。このコアには独立した `Settings::sanitized` は無い。
- 既定値スロットは `Settings::default()` から導出する（色空間・ガンマは
  コアの `SPACES` / `TRANSFERS` 表を引き戻して 1 始まりの値にし、彩度は
  f32 分率に 100 を掛け戻す）。100 % ↔ 分率 1.0 はどちらも f32 で正確なので、
  既定値の化け（Track 67 型）はここでは起きない。
- AE 境界のダウンスケール係数（`ds`）はこの ABI には無いが、saido の
  パラメーターはどれも `ds` で拡縮されない（画素ごとの処理でサイズ系の
  パラメーターが無い）ため、見た目への影響はない。

色空間の並び（スロット 0、1 始まり）：1 YIQ / 2 CIELAB / 3 HSV / 4 RGB /
5 CIE XYZ / 6 HSL / 7 HSI / 8 HWB / 9 YUV (BT.601) / 10 YDbDr /
11 YCbCr (BT.601) / 12 YCbCr (BT.709) / 13 YCbCr (BT.2020) / 14 YCoCg /
15 CIE xyY / 16 CIE LCh(ab) / 17 CIELUV / 18 CIE LCh(uv) / 19 Oklab /
20 Oklch / 21 LMS / 22 ICtCp / 23 Jzazbz / 24 Linear RGB / 25 CMY。

入力のガンマの並び（スロット 2、1 始まり）：1 sRGB / 2 Linear /
3 Rec.709 / 4 Gamma 2.2 / 5 Gamma 2.4。

## 位置について

saido は画素ごとのエフェクトで近傍を読まない。格子や位相のような
位置依存性はないため、この ABI のフルフレーム出力は AE のフルフレーム
レンダーとビット単位で一致する。AE 側の部分レンダーも同じ結果になることが
コアのテストで固定されている。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため
0 になる（コアは straight 色で計算し α は入力のまま写すので、α=0 の画素の
色はどのみち見えない）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p sa_saido_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sa_saido_ffi
# → target/x86_64-pc-windows-msvc/release/sa_saido_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
12 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること、
BGRA8 の往復（彩度 100 % の恒等・float 経路との一致）、α=1/2 での
premultiplied 往復（saido は出力 α を入力からそのまま写すため、
比較対象はコア出力の premultiplied 化）、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
