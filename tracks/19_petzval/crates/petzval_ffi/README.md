# petzval_ffi — Petzval の C ABI（AE 以外のホスト向け）

`petzval_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/19_petzval/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_petzval_param_count(void);
int32_t  onmk_petzval_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_petzval_param_count` — パラメーターの **f64 スロット数（4）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_petzval_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
全パラメーターがスカラースライダーなので、色やポイントへの展開は無く
AE パラメーター 4 個 = f64 スロット 4 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Swirl | 0〜200（%） | 100 |
| 1 | Blur | 0〜200（%） | 100 |
| 2 | Center X | −1000〜2000（フレーム幅に対する %） | 50 |
| 3 | Center Y | −1000〜2000（フレーム高さに対する %） | 50 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値はコアの `Settings::default()` から組み立てる。コアは全パラメーターを
  f32 のパーセントとして保持し、AE 境界もそのまま渡すため、スロットは f32
  既定値を f64 へ広げたものになり、AE プラグインが登録するスライダー既定値
  （`set_default(d.swirl as f64)` 等）と一致する。既定値 100 / 100 / 50 / 50 は
  いずれも f32 で正確に表せるため、Track 67 型の f32 ワイデニングのずれは
  起きない（`default_slots() == DEFAULTS` の assert で固定）。
  パーセントと分数の変換はこの層には存在しない。
- Center X / Y は AE 版でもポイントではなく独立した % スライダーであり、
  有効範囲はフレーム外（−1000〜2000 %）まで届く。ABI も同じ % をそのまま
  運ぶため、swirl のような画素座標への変換や中心の具体化は不要で、
  フレーム外中心も AE 版どおり指定できる。% の基準は幅・高さそれぞれで、
  コアが `(寸法−1) × % / 100` で画素位置へ直す。
- 範囲外・非有限の値は、AE 境界（プラグインの `settings()`）と同じ
  「f64 で有効範囲にクランプして f32 へ狭める」変換を通し、最終的には
  コア側の `Settings::sanitized` が処理する。
- **ダウンスケール係数 `ds` の違いは存在しない**：コアの σ はレンダー画素
  単位で、`Settings` に `ds` フィールド自体が無い（AE プラグインは常に
  レイヤー全体をフル解像度で要求する）。したがって ABI に `ds` が無くても
  効きは変わらず、YMM4 のフル解像度処理は AE のフル解像度レンダーと一致する
  （AE の低解像度プレビューは入力画像自体が縮小される分だけ絵が違う）。
- 像面湾曲ブラーの重み（最遠コーナーで正規化した半径）と極座標スワールは
  フレーム全体に依存する。AE 版はレイヤー全体を要求して部分レンダーを
  全体からの切り出しにしているが、この ABI はフルフレーム専用で部分描画の
  概念が無い。フルフレームでは FFI 出力は `effect::render` とビット単位で
  一致する（後述の比較空間についての注意を除く）。なお YMM4 では「全体」＝
  アイテムフレームであり、アイテムがフレーム全体でない場合、極座標の母集団と
  中心の基準は AE のレイヤー基準とは異なる。

## ピクセル形式と比較空間

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる。
ただしこのコアは色にアルファを掛けてからフィルタする（アルファ重み付き処理）
ため、AE 境界でも隠れた色は重み α=0 でしか効かず、失われても出力は変わらない
（Swirl = Blur = 0 の恒等経路でも premultiplied 形式では同一になる）。
コアの出力 α は入力 α（サニタイズ済み）そのもので、色はフィルタ後の
premultiplied 色をフィルタ後の α で割って straight に戻したもの。
float 形式では HDR 値を切り捨てない。

出力は premultiplied 形式なので、コアの straight 出力とのビット比較は
premultiplied 空間で行う。テストはコア出力を premultiplied 化したものと
ABI 出力を比較し、全パリティケースでビット一致を確認している。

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
cargo test --release -p petzval_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p petzval_ffi
# → target/x86_64-pc-windows-msvc/release/petzval_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
4 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（premultiplied 空間での比較、タイト＋パディング付きストライド）、
BGRA8 の往復（恒等パラメーター＝Swirl 0 かつ Blur 0 でのバイト完全一致・
float 経路との一致）、α=1/2 での premultiplied 往復（比較対象はコア出力の
premultiplied 化）、既定値補完（NULL・短い配列・余分な値、NULL はコア既定の
直接レンダーとも比較）とエラーコードを検証する。
