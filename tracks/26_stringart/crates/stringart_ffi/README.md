# stringart_ffi — StringArt の C ABI（AE 以外のホスト向け）

`stringart_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/26_stringart/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_stringart_param_count(void);
int32_t  onmk_stringart_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_stringart_param_count` — パラメーターの **f64 スロット数（8）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_stringart_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポイントパラメーターは無い（Center X / Y は独立した % スライダー）ため、
AE パラメーター 8 個がそのまま 8 スロットになる：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Lines | 0〜20000（整数、スライダー 0〜6000） | 2400 |
| 1 | Pins | 24〜360（整数） | 180 |
| 2 | Opacity | 0〜1（スライダー 0〜0.5） | 0.145 |
| 3 | Mix | 0〜100（%） | 0 |
| 4 | Center X | −1000〜2000（%、スライダー 0〜100） | 50 |
| 5 | Center Y | −1000〜2000（%、スライダー 0〜100） | 50 |
| 6 | Radius | 1〜400（%、スライダー 1〜200） | 100 |
| 7 | Mode | ポップアップ（1 = Full Frame / 2 = Circle） | 1 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`stringart_plugin::settings()`）と同一：整数スライダーは
  0 方向へ切り捨てて有効範囲にクランプ、浮動小数スライダーは f64 で有効範囲に
  クランプしてから f32 へ狭める。範囲外・非有限の値の最終処理はコアの
  `Settings::sanitized` が AE 境界と同じ規則で行う。
- 既定値は `Settings::default()` から組み立てる。Opacity の既定は AE ホストが
  未操作スライダーとして返す f32 拡大値（f32 の 0.145 を f64 化した
  0.14499999582767487）で、f64 の 0.145 とは末尾が違う。テストで固定している。
- **ダウンスケール係数 `ds` の差は無い**：AE 境界でも内部解像度（Circle は
  512×512、Full Frame は長辺 640）は固定で、半径・中心はフレーム寸法に対する
  % 指定のため、ホストの縮小率で拡縮されるパラメーターが存在しない。
- **全体依存**：糸の配置はフレーム全体から決まる（Full Frame はフレーム周縁の
  ピン、Circle は Center / Radius の % で置かれる外接正方形）。AE 版はレイヤー
  全体をもらって描くため、この ABI のフルフレーム出力は AE のフルフレーム
  レンダーとビット単位で一致する。YMM4 ではアイテムのフレームが母集団になる
  （アイテムがフレーム全体でない場合、AE のレイヤー基準の結果とは配置が変わる）。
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
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。出力 α は入力 α の素通し（コアが有限化と 0..1 クリップだけを行う）。

注意：コアは目標の暗さを **α を無視して straight 色から**作るため、
α=0 の画素の隠れた色も AE 版では糸の配置に効く。premultiplied からは
隠れた色は復元できない（0 になる）ので、完全透明な画素の近くでは
YMM4 版の配置が AE 版と変わり得る。α>0 の画素は正確に復元される。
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
cargo test --release -p stringart_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stringart_ffi
# → target/x86_64-pc-windows-msvc/release/stringart_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
6 ケース＝default / default_circle / off_circle / strong_circle /
half_mix_circle / fullframe_strong）で ABI 出力がコアの `effect::render` と
ビット単位で一致すること、BGRA8 の往復（恒等＝Mix 100・float 経路との一致）、
α=1/2 での premultiplied 往復（StringArt は出力 α が入力 α の素通しのため、
比較対象はコア出力の premultiplied 化）、既定値補完（NULL・短い配列・
余分な値）とエラーコードを検証する。コアの計算量は固定の内部解像度で
決まるため、フィクスチャはフルサイズのまま使える。
