# toon_ffi — Sa_toon 2 の C ABI（AE 以外のホスト向け）

`toon_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/48_toon/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` /
Track 62 の `contour_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_toon_param_count(void);
int32_t  onmk_toon_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_toon_param_count` — パラメーターの **f64 スロット数（9）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_toon_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色パラメーターは R, G, B の 3 スロットに展開する（AE パラメーターは 7 個、
f64 スロットは 9 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Levels | 2〜32（スライダー 2〜12） | 4 |
| 1 | Band Softness | 0〜100（%） | 15 |
| 2 | Saturation | 0〜300（%、スライダー上限 200） | 120 |
| 3 | Edge Threshold | 0〜100（%） | 25 |
| 4 | Edge Softness | 0〜100（%） | 15 |
| 5〜7 | Ink Color (R, G, B) | 各 0〜1 | (0, 0, 0) |
| 8 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- このトラックのコアは % パラメーターを f64 の % 値のまま保持する
  （AE 境界でも無倍率で渡る）ため、スロットは % のまま運ぶ。
  分率（0〜1）への換算はコア内部で行われる。他トラックのような
  「f32 分率の % 化」で生じる既定値の化けはここでは起きない。
- Levels は AE では整数スライダー。ABI では f64 で受け、0 方向へ切り捨てて
  整数化する（整数値はそのまま通る）。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無いが、
  toon のパラメーターはどれも `ds` で拡縮されない（Sobel の 1 px ハローは
  解像度に依らない）ため、見た目への影響はない。

## 位置について

toon は画素ごとのエフェクトで、近傍は Sobel の 1 px ハローだけであり、
コア自身が端をクランプして読む。格子や位相のような位置依存性はないため、
この ABI のフルフレーム出力は AE のフルフレームレンダーとビット単位で一致する。
AE 側の部分レンダー（`render_rect_at` + 1 px ハローのチェックアウト）も
同じ結果になることがコアのテストで固定されている。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは α の無い画素の輝度を 0 として読むので、隠れた色は原典でも効かない）。
float 形式では HDR 値を切り捨てない。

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
cargo test --release -p toon_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p toon_ffi
# → target/x86_64-pc-windows-msvc/release/toon_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01〜test04、パリティ TOML と同じ
ケース群＝default / Amount 0 / 2 段ハードポスタリゼーション /
強エッジ＋カスタムインク色）で ABI 出力がコアの `effect::render` と
ビット単位で一致すること、BGRA8 の往復（恒等・float 経路との一致）、
α=1/2 での premultiplied 往復（toon は出力 α を入力 α から決めるため、
比較対象はコア出力の premultiplied 化）、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
