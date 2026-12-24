# attractor_ffi — Sa_attractor の C ABI（AE 以外のホスト向け）

`attractor_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/67_attractor/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_attractor_param_count(void);
int32_t  onmk_attractor_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_attractor_param_count` — パラメーターの **f64 スロット数（15）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_attractor_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
ポップアップは 1 始まりの値、ポイントパラメーター（Center）は X, Y の
2 スロットに展開する（AE パラメーターは 14 個、f64 スロットは 15 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Attractor | ポップアップ 1〜4（De Jong / Clifford / Svensson / Fractal Dream） | 1 |
| 1 | A | −10〜10（スライダー ±4） | −2 |
| 2 | B | −10〜10（スライダー ±4） | −2 |
| 3 | C | −10〜10（スライダー ±4） | **−1.2000000476837158**（下記） |
| 4 | D | −10〜10（スライダー ±4） | 2 |
| 5 | Center X | フレーム画素座標 | フレーム幅 / 2 |
| 6 | Center Y | フレーム画素座標 | フレーム高さ / 2 |
| 7 | Scale | 4〜20000 px/unit（コア側の床は 1） | 300 |
| 8 | Rotate Flow | 度 | 0 |
| 9 | Steps | 0〜200（整数、0 は変化なし。f64 は 0 方向へ切り捨て） | 24 |
| 10 | Step Size | 0〜16 px | 2 |
| 11 | Modulate By | ポップアップ 1〜5（None / Brightness / Darkness / Saturation / Alpha） | 1 |
| 12 | Modulation | 0〜100（%） | 100 |
| 13 | Output | ポップアップ 1〜4（Warped / Streaks / Flow Field / Displacement Map） | 1 |
| 14 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- **既定値は AE ホストが未操作のエフェクトへ実際に渡す値**である。AE の
  float スライダ既定値は `PF_FloatSliderDef` の `dephault`（f32）を経由して
  f64 に広がって届くため、f32 で正確に表せない既定値はビットが変わる。
  Attractor の既定値でこれに当たるのは C = −1.2 だけで、実際に届くのは
  −1.2000000476837158。スロット既定値はコアの `Settings::default()` に
  この広げ（プレビュー側の `host_default` と同じ規則）を適用して作るので、
  NULL パラメーターの実行は「AE で未操作のまま」のレンダーとビット単位で
  一致する（テストで、ホスト既定に直したコア設定の直接レンダーと比較して
  確認済み）。明示的に渡した値は f64 のまま正確に使われる（AE でも
  明示設定値は f64 で保存される）。
- Center の既定値はコア側の `Settings::default()` の `None`（＝画像中央）に
  対応する。ABI は常に明示的な画素座標を持つため、既定値は処理中フレームの
  中央 `(幅/2, 高さ/2)` として具体化される。コアは `None` を同じ点へ
  解決するので、レンダーはビット単位で一致する。
- Center はフレーム左上を原点とする画素座標で、AE 版のレイヤー座標と
  フルフレーム描画では一致する。フレーム外の座標も指定できる（AE 版同様）。
  非有限の中心はコア側の `sanitized` が画像中央へ落とす（AE 境界と同じ）。
- A..D は読み取り時にクランプしない（プラグイン側も同じ。ホストの有効範囲が
  担う）。非有限値は `Settings::sanitized` が既定値へ戻す。その他の範囲外の
  値も `sanitized` が AE 境界と同じ規則で処理する。
- AE 境界にある解像度ダウンスケール係数（`ds`、両軸の平均）はこの ABI には
  無い。AE 版は Scale と Step Size を `ds` 倍するが、ホストはフルフレームを
  渡すため無倍率（AE の `ds = 1` 相当）で効く。AE のプレビュー（低解像度で
  `ds > 1`）とは場の大きさの効きが違うが、AE のフル解像度レンダーとは
  一致する。Steps は個数なので AE でも拡縮されない。
- フローはフレーム全体の歩行で、この ABI はフルフレーム専用なので AE 版
  SmartRender の部分チェックアウト（レイヤー座標と到達余白）は存在しない。
  フルフレームでは FFI 出力は `effect::render` とビット単位で一致する
  （後述の比較空間についての注意を除く）。

## ピクセル形式と比較空間

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため
0 になる。コアはゲインを straight 色から測り、サンプリングは自身が構築する
premultiplied 平面の上で行うため、隠れた色が可視画素へ混ざることはない。
float 形式では HDR 値を切り捨てない。

出力は premultiplied 形式なので、コアの straight 出力とのビット比較は
premultiplied 空間で行う。Attractor の Warped / Streaks は歩行がフレーム端の
外側（透明）をサンプルするため、不透明入力でも出力 α が 1 未満になる画素が
ある（生成系の Flow Field / Displacement Map は α=1 を書く）。straight の
ままでは α<1 の画素が当然に食い違うので、テストはコア出力を premultiplied
化したものと ABI 出力を比較し、全パリティケースでビット一致を確認している。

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
cargo test --release -p attractor_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p attractor_ffi
# → target/x86_64-pc-windows-msvc/release/attractor_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
13 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（premultiplied 空間での比較、タイト＋パディング付きストライド）、
BGRA8 の往復（恒等パラメーター＝Amount 0 でのバイト完全一致・float 経路との
一致）、α=1/2 での premultiplied 往復（Attractor は出力 α を自分で計算する
ため、比較対象はコア出力の premultiplied 化）、既定値補完（NULL・短い配列・
余分な値。NULL はホスト既定＝C を f32 経由に広げたコア設定の直接レンダー
とも比較し、スロット既定値の C が −1.2 ではなく −1.2000000476837158 で
あることも固定する）とエラーコードを検証する。コア自体のテスト
（原典 `test_math.cpp` の移植を含む）もこのクレートのテストに編入されて
一緒に走る。
