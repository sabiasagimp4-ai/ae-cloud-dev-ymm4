# aohue_ffi — AoHue の C ABI（AE 以外のホスト向け）

`aohue_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/32_aohue/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_aohue_param_count(void);
int32_t  onmk_aohue_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_aohue_param_count` — パラメーターの **f64 スロット数（7）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_aohue_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
AoHue には色・ポイントパラメーターが無いので、AE パラメーター 7 個が
そのまま f64 スロット 7 個になる。ポップアップは 1 始まりの値、
チェックボックスは 0/1 で渡す：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Amount | 0〜1000（%） | 100 |
| 1 | Radius | 0〜512（px） | 24 |
| 2 | Contrast | 0.1〜10 | 1 |
| 3 | Output Mode | 1=Composite / 2=Lines / 3=Lines Inverted | 1 |
| 4 | Invert Lines | 0 / 1 | 0 |
| 5 | Line Threshold | 0〜100（%） | 50 |
| 6 | RGB Encoding | 1=sRGB / 2=Linear sRGB | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`aohue_plugin::settings()`）の鏡写し：Amount と Line Threshold は
  % → 分率（/100 して f64 でクランプ後に f32 化）、ポップアップはコア自身の
  `from_popup` を通し、RGB Encoding は値 2 のときだけ Linear。範囲外・非有限の
  値の最終処理はコア側の `Settings::sanitized` が AE 境界と同じ規則で行う。
- 既定値はすべて f32 / f64 両方で正確な値（100 / 24 / 1 / 1 / 0 / 50 / 1）なので、
  Track 67 型の f32 ワイドニング（AE ホストが f32 既定値を広げて渡す問題）は
  このトラックには存在しない。テストで `default_slots() == DEFAULTS` と
  `settings_from(NULL) == Settings::default()` を固定している。
- AE 境界にダウンスケール係数（`ds`）は存在しない（Radius は描画画素単位で、
  原作・AE 版とも拡縮しない）。したがって ABI に `ds` が無いことで失うものは
  無い。ただし母集団は違う：AE はレイヤー全体を描いて切り出すが、この ABI では
  渡されたフレーム全体が母集団になる（線検出も cavity ブラーもフレーム全体で
  決まるため、アイテムがフレームの一部だけを占める場合は端の効きが変わり得る）。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。

**アルファと隠れた色について（このトラック固有の事情）**：コアは入力アルファを
「有効平面」として使う。線検出の円盤平均も cavity のボックスブラーも
有効度（= アルファ）で重み付けされるため、α=0 画素の隠れた色は重み 0 で
マスクに一切寄与しない。合成段でも α=0 画素はそのまま通る。したがって
premultiplied から隠れた色が復元できなくても（α=0 → 色 0）、Composite の
出力は premultiplied 形では AE と一致する（α=0 の出力は色によらず 0）。
`Lines` / `Lines Inverted` のデバッグ表示ではマスク値そのものが RGB に出るが、
マスクは有効重み付きの場から決まるため、これも隠れた色には依存しない。
α>0 の画素は straight 色を正確に復元できる（float 形式）。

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
cargo test --release -p aohue_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p aohue_ffi
# → target/x86_64-pc-windows-msvc/release/aohue_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
6 ケース＝default / amount0 / strong / lines / lines_inverted_invert / linear）で
ABI 出力がコアの `effect::render` とビット単位で一致すること、BGRA8 の往復
（恒等は Amount = 0 の Composite＝コアがサニタイズ済み入力をそのまま返す経路、
および float 経路との一致）、α=1/2 での premultiplied 往復（比較対象はコア出力の
premultiplied 化）、既定値補完（NULL・短い配列・余分な値）とエラーコードを検証する。
