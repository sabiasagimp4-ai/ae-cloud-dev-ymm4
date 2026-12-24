# paint_ffi — Sa_paint の C ABI（AE 以外のホスト向け）

`paint_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/84_paint/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_paint_param_count(void);
int32_t  onmk_paint_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_paint_param_count` — パラメーターの **f64 スロット数（7）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_paint_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色パラメーターは無いため、AE パラメーター 7 個がそのまま 7 スロットになる：

| スロット | 名前 | 範囲（有効） | 既定値 |
|---|---|---|---|
| 0 | Stroke Scale | 0.05〜16（スライダー 0.05〜4） | 1 |
| 1 | Detail | 0.1〜10（スライダー 0.1〜4） | 1 |
| 2 | Mix | 0〜100（%） | 100 |
| 3 | Relief | 0〜10（スライダー 0〜3） | 1 |
| 4 | Swirl | 0〜4（スライダー 0〜3） | 1 |
| 5 | Seed | −100000〜100000（スライダー 0〜999） | 0 |
| 6 | Mode | ポップアップ（1=Painterly / 2=Paint Texture / 3=Moments / 4=Artistic Vision / 5=Impressionism / 6=Pointillism / 7=Van Gogh / 8=Composition） | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値は全て f32 で正確に表せる（1.0 / 100 / 0）ため、Track 67 型の
  f32 既定値ワイドニングは発生しない。内部既定スロットは `Settings::default()`
  から導き、変換して戻すと `Settings::default()` と完全一致することを
  テストで固定している。
- 変換は AE 境界（`paint_plugin` の `settings()`）の鏡写し：Mix は f32 で
  100 で割り、Seed は整数へ切り捨て、Mode は `Mode::from_popup` で写像し、
  残りは f32 のまま渡す。範囲クランプと非有限値の既定値フォールバックは
  コア側（`Settings::sanitized`、`render` が適用）で行われ、AE 境界と同一。
- **時間・状態のスロットは無い**：全モードのストローク配置は Seed から
  決まる決定論的な SplitMix64 列で、同じ画像 + 同じパラメーターは常に
  同じ絵になるため、glitchchroma のようなフレーム番号スロットは不要。
- **ダウンスケール係数（`ds`）はこのエフェクトには存在しない**：コアは
  受け取ったバッファの寸法から画素スケールを導く（プロトタイプの
  `max(width, height)/1000` 倍）ため、YMM4 のフレームは同じ寸法の AE
  フレームと全く同じ絵になる。AE 側の部分チェックアウト（レイヤー全体を
  描いて切り取る）に対しても、FFI はフルフレームを渡すので結果は一致する。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは内部で premultiplied 化して処理し入力 α を保存する設計なので、隠れた色は
どの出力画素にも寄与しない）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p paint_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p paint_ffi
# → target/x86_64-pc-windows-msvc/release/paint_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
全 10 ケース = 全 8 モードの既定値 + Painterly の Stroke Scale 2 + Van Gogh の
Swirl 2）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間。コアは入力 α を保存するので不透明フィクスチャでは
straight と同一）、BGRA8 の往復（Mix 0 の恒等・float 経路との一致）、
α=1/2 での premultiplied 往復、既定値補完（NULL・短い配列・余分な値）と
エラーコードを検証する。

**フィクスチャの縮小について**：パリティ画像は 1920×1080 で、8 モードの
1 レンダーは 1〜50 秒（Van Gogh のテンソル平滑化が ≈50 秒）かかる。
全ケースをフルサイズで 3 回（コア + FFI タイト + FFI パディング）回すと
検証が現実的でなくなるため、フィクスチャは fieldline の前例に倣い
4×4 ボックス平均で **480×270 に縮小**したものを使う。ラッパーの仕事は
（画像, パラメーター）をコアへ無変換で渡すことであり、これは寸法に
依存しない。両辺が同一ピクセルに同一コードを走らせる。1080p の
AE ↔ プレビュー パリティ自体は `scripts/cloud/parity.py` で 20/20
ビット一致が固定済み。
