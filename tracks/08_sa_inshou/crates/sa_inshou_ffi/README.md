# sa_inshou_ffi — Sa_inshou の C ABI（AE 以外のホスト向け）

`sa_inshou_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/08_sa_inshou/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_sa_inshou_param_count(void);
int32_t  onmk_sa_inshou_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_sa_inshou_param_count` — パラメーターの **f64 スロット数（16）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_sa_inshou_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポップアップの無いエフェクトなので展開は無く、AE パラメーター 15 個が
そのまま 15 スロットになり、末尾に AE パラメーターではない **フレーム番号の
追加スロット** が 1 つ付く（合計 16 スロット）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | 筆の大きさ (Size) | 2〜200 px（スライダー 2〜60） | 10 |
| 1 | 筆の長さ (Length) | 1〜6 倍 | 2.5 |
| 2 | 密度 (Density) | 0〜100（%） | 100 |
| 3 | 細部 (Detail) | 0〜100（%） | 50 |
| 4 | 輪郭に沿う (Follow) | 0〜100（%） | 80 |
| 5 | 角度 (Angle) | 度（AE の角度ダイヤル） | 30 |
| 6 | 角度のばらつき (Jitter) | 0〜90 度 | 15 |
| 7 | 色の分割 (Split) | 0〜100（%） | 35 |
| 8 | 明るさのばらつき (Lightness) | 0〜100（%） | 10 |
| 9 | シード (Seed) | −100000〜100000（整数） | 1 |
| 10 | 時間でシードを変える (Animate) | 0 / 1（チェックボックス） | 0 |
| 11 | 保持フレーム数 (Hold) | 1〜1000（整数） | 1 |
| 12 | ミックス (Mix) | 0〜100（%） | 100 |
| 13 | 色の平坦化 (Flatten) | 0〜100（%） | 80 |
| 14 | 筆の質感 (Texture) | 0〜100（%） | 50 |
| 15 | **フレーム番号（追加スロット）** | 整数 | 0 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`sa_inshou_plugin` の `settings()`）と同一：% は f32 で 100 で割り、
  整数スライダーは 0 方向へ切り捨て、チェックボックスは「0 以外でオン」。
  範囲外・非有限の値はコア側のプラン（サニタイズ）が AE 境界と同じ規則で処理する。
- **角度は AE の 16.16 固定小数点グリッドに丸める**。AE は角度パラメーターを
  16.16 固定小数点で保持するため、プラグインが読み取る値は 1/65536 度刻みに
  量子化されている（ネイティブプレビューの `parse_settings` も同じ丸めをする）。
  この層でも同じ丸めをして、スロット値が AE と同じコア値に落ちるようにする。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  ホストはフルフレームを渡すため筆の形状は無倍率（AE の `ds = 1` 相当）で効く。
- 筆の格子はレイヤーの (0, 0) に固定される。ABI はフレーム全体を渡すため、
  YMM4 では格子がアイテムのフレーム左上に固定される（AE でレイヤーを
  トリミングした状態とは位相が一致しない場合がある）。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## 時間スロット（フレーム番号）

コアの時間依存は「時間でシードを変える」だけ：オンのとき、フレーム番号を
保持フレーム数で割った商（`frame.div_euclid(hold)`）からシードを作り直し、
筆の配置が切り替わる。AE プラグインはフレーム番号を
`current_time / time_step`（床関数）から得る。ABI ではスロット 15 に
ホストが現在のアイテムフレームを渡す（`glitchchroma_ffi` / `filmkake_ffi`
の追加スロットと同じ方式）。過去フレームは読まない（AE 版も各フレームを
そのフレームだけで描く）。Animate がオフならフレーム番号は無視される。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | `ONMK_FORMAT_BGRA8_PREMULT` | B,G,R,A の 4 バイト/画素 | premultiplied |
| 1 | `ONMK_FORMAT_RGBA32F_PREMULT` | R,G,B,A の f32 4 成分/画素 | premultiplied |

Direct2D が YMM4 プロセッサへ渡す形式（`B8G8R8A8_UNorm` /
`R32G32B32A32_Float`、ともに premultiplied）に合わせた。コアは straight α の
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは隠れた色が可視画素へ混ざらない設計なので見た目には影響しない）。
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

ラッパーは無状態で、コアは (画像, パラメーター, フレーム) の純粋関数。
どのスレッドからでも、同時に複数呼んでもよい。panic は境界で捕捉し、
C ABI の外へは出さない。

## ビルドと検証

```sh
cargo test --release -p sa_inshou_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sa_inshou_ffi
# → target/x86_64-pc-windows-msvc/release/sa_inshou_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
10 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（premultiplied 空間での比較）、フレームスロットによる Animate の再シード
（保持フレーム数 3 でフレーム 0 と 2 が一致・3 で切り替わる・オフでは無効）、
BGRA8 の往復（恒等セットは Mix = 0、float 経路との一致）、α=1/2 での
premultiplied 往復、既定値補完（NULL・短い配列・余分な値）とエラーコードを
検証する。
