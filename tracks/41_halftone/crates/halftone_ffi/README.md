# halftone_ffi — Sa_halftone の C ABI（AE 以外のホスト向け）

`halftone_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/41_halftone/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_halftone_param_count(void);
int32_t  onmk_halftone_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_halftone_param_count` — パラメーターの **f64 スロット数（12）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_halftone_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
ポップアップは AE の 1 始まりの値をそのまま入れ、色パラメーターは
R, G, B の 3 スロットに展開する（AE パラメーターは 8 個、f64 スロットは 12 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Shape（ポップアップ） | 1=Dot / 2=Line / 3=Cross / 4=Square | 1 |
| 1 | Cell Size | 1〜1000 px（スライダー 1〜40） | 8 |
| 2 | Screen Angle | 度（制限なし） | 45 |
| 3 | Edge Softness | 0〜50 px（スライダー 0〜4） | 1 |
| 4 | Channel（ポップアップ） | 1=Luminance / 2=RGB | 1 |
| 5〜7 | Ink Color (R, G, B) | 各 0〜1 | (0, 0, 0) |
| 8〜10 | Paper Color (R, G, B) | 各 0〜1 | (1, 1, 1) |
| 11 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
  未知のポップアップ値も AE 境界と同じ（Shape は Dot、Channel は Luminance として扱う）。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  ホストはフルフレームを渡すため Cell Size と Edge Softness は無倍率
  （AE の `ds = 1` 相当）で効く。AE の半解像度プレビューとはセルの
  裁ち方が変わらないよう意図された `ds` 拡縮は、YMM4 では常時フル解像度
  なので不要、という位置づけ。

## 位置（スクリーンの固定）について

ハーフトーンのスクリーンは**レイヤー座標に固定**される位置依存エフェクト。
この ABI はフルフレーム専用で原点パラメーターを持たないため、スクリーンは
**渡されたフレームの左上を原点**として固定される（コアの `render` の挙動そのまま）。
AE 側の `render_region_at` のような「大きなレイヤーの一部を切り出しても
模様がずれない」保証は、この ABI 経由では切り出し側では再現できない。
ホストはアイテムの全体フレームを渡すこと。YMM4 プロセッサはアイテムの
バウンディングボックス全体を 1 フレームとして渡すため、通常の使い方では
アイテム左上がスクリーンの原点になる。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、premultiplied）に合わせた。コア内部は straight RGBA
f32 で、この層が相互変換する。注意点：

- premultiplied からは完全透明画素の隠れ色は復元できない（α=0 → 色 0）。
  ハーフトーンは α を一切変えず、色は unpremultiply して読む原典の規則
  （α ≤ 1e-6 は黒として読む）に従うため、隠れ色が結果に漏れることはない。
- ストライドはバイト単位で、行のパディングは読み飛ばす。float 形式の
  ストライドは 4 の倍数でなければならない。
- 入力と出力に同じバッファを渡してよい（インプレース可。全量デコードして
  から書き出す）。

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
cargo test --release -p halftone_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p halftone_ffi
# → target/x86_64-pc-windows-msvc/release/halftone_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
11 ケース＋色スロットを試す 1 ケース）で ABI 出力がコアの `effect::render` と
ビット単位で一致すること、スクリーンがフレーム原点に固定されること
（大きいフレームとその左上切り出しの一致）、BGRA8 の往復（恒等・float 経路との
一致）、α=1/2 での premultiplied 往復（ハーフトーンは α を変えないため、
比較対象はコア出力の premultiplied 化）、既定値補完（NULL・短い配列・
余分な値）とエラーコードを検証する。
