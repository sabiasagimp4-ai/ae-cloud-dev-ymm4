# fieldline_ffi — Sa_fieldline の C ABI（AE 以外のホスト向け）

`fieldline_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/76_fieldline/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

なお Sa_fieldline は元々著者自身の YMM4 エフェクト（C# + HLSL）であり、
Track 76 で AE へ移植されたものが、この ABI で YMM4 へ戻る往復になる。
コアの数式は AE 移植側（`effect.rs`）が正本で、原典バイナリとのビット一致は
本トラックの基準ではない（大域統計の代替についてはトラック README 参照）。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_fieldline_param_count(void);
int32_t  onmk_fieldline_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_fieldline_param_count` — パラメーターの **f64 スロット数（24）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_fieldline_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
Sa_fieldline のパラメーターは全てスライダー（色・ポップアップ・ポイントは
無い）なので、AE パラメーター 24 個 = f64 スロット 24 個：

| スロット | 名前 | 範囲（有効） | 既定値 |
|---|---|---|---|
| 0 | Strength | 0〜1000（%、スライダー 0〜200） | 60 |
| 1 | Radius | 1〜4000 px（スライダー 8〜600） | 150 |
| 2 | Flow Length | 0〜4000 px（スライダー 0〜600） | 140 |
| 3 | Curvature | 0〜2000（%、スライダー 0〜500） | 100 |
| 4 | Swirl | −100〜100（%） | 0 |
| 5 | Attract | −100〜100（%） | 0 |
| 6 | Edge Threshold | 0〜100（%） | 10 |
| 7 | Smoothness | 0〜100（%） | 40 |
| 8 | Detail Scale | 0〜100（%） | 50 |
| 9 | Stretch | 0〜100（%） | 0 |
| 10 | Stretch Gate | 0〜100（%） | 35 |
| 11 | Stretch Width | 0〜256 px（スライダー 0〜64） | 0 |
| 12 | Stretch Pick | 0〜128 px（スライダー 0〜32） | 4 |
| 13 | Stretch Swirl | −100〜100（%） | 0 |
| 14 | Stretch Decay | 0〜100（%） | 60 |
| 15 | Stretch Jitter | 0〜100（%） | 0 |
| 16 | Line Draw | 0〜100（%） | 0 |
| 17 | Line Grain | 0.1〜64 px（スライダー 0.3〜8） | **1.399999976158142**（下記） |
| 18 | Line Density | 0〜1000（%、スライダー 0〜300） | 100 |
| 19 | Glow | 0〜400（%、スライダー 0〜100） | 0 |
| 20 | Shade | −400〜400（%、スライダー −100〜100） | 0 |
| 21 | Chroma | 0〜100（%） | 0 |
| 22 | Preserve Original | 0〜100（%） | 0 |
| 23 | Steps | 8〜512（整数。f64 は 0 方向へ切り捨て） | 192 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- **既定値は AE ホストが未操作のエフェクトへ実際に渡す値**である。AE の
  float スライダ既定値は `PF_FloatSliderDef` の `dephault`（f32）を経由して
  f64 に広がって届くため、f32 で正確に表せない既定値はビットが変わる。
  Fieldline の既定値でこれに当たるのは Line Grain = 1.4 だけで、実際に届くのは
  1.399999976158142。スロット既定値はコアの `Settings::default()` に
  この広げ（プレビュー側の `host_default` と同じ規則）を適用して作るので、
  NULL パラメーターの実行は「AE で未操作のまま」のレンダーとビット単位で
  一致する（テストで、ホスト既定に直したコア設定の直接レンダーと比較して
  確認済み）。明示的に渡した値は f64 のまま正確に使われる（AE でも
  明示設定値は f64 で保存される）。Steps は整数スライダなので広げは無い。
- 変換は AE 境界（プラグインの `settings()`、フル解像度）と同じ：% は /100、
  画素長はそのまま。範囲のクランプと非有限値の扱いはコアの
  `Settings::sanitized`（原典プロセッサの読み取り時クランプ）が担う
  （Strength は原典どおり読み取り時クランプなし）。
- AE 境界にある解像度ダウンスケール係数（`ds`、両軸の平均）はこの ABI には
  無い。AE 版は Radius / Flow Length / Stretch Width / Stretch Pick /
  Line Grain を `ds` 倍するが、ホストはフルフレームを渡すため無倍率
  （AE の `ds = 1` 相当）で効く。AE のプレビュー（低解像度で `ds > 1`）とは
  長さの効きが違うが、AE のフル解像度レンダーとは一致する。Steps は
  個数なので AE でも拡縮されない。
- 方向場はフレーム全体の統計（大域 RMS 3 つと大域平均）から決まる。
  AE 版はそのためレイヤー全体をチェックアウトし、部分描画は全体レンダの
  切り取りとして返す。この ABI はフルフレーム専用なので、出力は
  `effect::render`（全体レンダ）とビット単位で一致する。逆に言えば、
  入力フレームが変われば場も変わる：AE でレイヤーの一部だけが見えている
  場合と、YMM4 でアイテムフレームだけを渡す場合では、統計の母集団が
  違えば結果も違う（これは仕様であり、隠さない）。

## ピクセル形式と比較空間

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため
0 になる。コア自身も入口で premultiplied f64 へデコードしてから処理し、
歩行のサンプルは全てその premultiplied 平面の上で行われるため、隠れた色が
可視画素へ混ざることはない。float 形式では HDR 値を切り捨てない。

出力は premultiplied 形式なので、コアの straight 出力とのビット比較は
premultiplied 空間で行う。Fieldline は出力 α を自分で計算する部類で、
移流が元 α を再サンプルし、ストレッチ合成が α を 1 へ引き寄せるため、
入力が不透明でも出力 α が 1 未満になりうる（ストレッチ適用部など）。
テストはコア出力を premultiplied 化したものと ABI 出力を比較し、
カバーした全ケースでビット一致を確認している。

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
cargo test --release -p fieldline_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p fieldline_ffi
# → target/x86_64-pc-windows-msvc/release/fieldline_ffi.dll
```

テストは **26/26 通過**（FFI 固有 5 件 + `effect.rs` のコアテスト 21 件が
編入されて一緒に走る。実行時間は 2026-11-28 line_glow ラウンド後で約 8 秒、
それ以前は約 476 秒＝共有 1.5 CPU の VM）。
FFI 固有テストの内訳：

- **パリティフィクスチャ比較**：パリティ TOML（`scripts/cloud/parity/
  fieldline.toml`）の全 11 ケースで、ABI 出力がコアの `effect::render` と
  ビット一致（premultiplied 空間での比較）。コアのレンダが高コスト
  （このサイズ選定時点で 1080p 既定値 ~56 秒、line_glow ~600 秒。
  2026-11-28 line_glow ラウンド後は各 ~3.6 秒・~27 秒の CPU 時間）なため、フィクスチャは
  パリティ画像 test01・test02 を 4×4 ボックス平均で **480×270 に縮小**
  して使う（ラッパーの受け渡しは画像サイズに依存しないため、両側が
  同一画素・同一コードを走るこの比較でビット一致の検証として成立する。
  1080p の AE ↔ プレビュー パリティ自体は parity.py で 22/22 確認済み）。
  カバレッジは正確に書くと：test01（縮小）で全 11 ケース × タイト＋
  パディング付きストライド、test02（縮小）で代表 3 ケース
  （default / strong_flow / line_glow）× タイトストライド。
  未編集スロットはホスト既定値（Line Grain の f32 広げを含む）で、
  パリティ TOML のプレビュー側と同じ条件。
- **BGRA8 往復**：恒等パラメーター集合（Strength 0 + 残り既定値。
  全機能オフでレンダはポストのクランプのみに帰着する）でバイト完全一致、
  および既定値とストレッチ有効ケースでの float 経路との一致。
- **α=1/2 の premultiplied 往復**：コア出力の premultiplied 化とビット一致
  （Fieldline は出力 α を自分で計算するため入力とは比較しない）。
- **既定値補完**：NULL・短い配列・余分な値。NULL はホスト既定
  （Line Grain を f32 経由に広げたコア設定）の直接レンダーとも比較し、
  スロット既定値の Line Grain が 1.4 ではなく 1.399999976158142 で
  あることも固定する。エラーコード 4 種も確認。
