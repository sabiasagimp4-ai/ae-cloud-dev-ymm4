# subdiv_ffi — Sa_subdiv の C ABI（AE 以外のホスト向け）

`subdiv_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/66_subdiv/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_subdiv_param_count(void);
int32_t  onmk_subdiv_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_subdiv_param_count` — パラメーターの **f64 スロット数（11）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_subdiv_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色（Border Color）は R, G, B の 3 スロットに展開するので、
AE パラメーター 9 個 = f64 スロット 11 個：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Detail From | ポップアップ（1=Luminance / 2=Saturation / 3=Alpha） | 1 |
| 1 | Threshold | 0〜100 %（スライダー 0〜40） | 16 |
| 2 | Min Cell | 1〜512 px（スライダー 1〜32、ルートは 512 で頭打ち） | 6 |
| 3 | Depth | 0〜8（スライダー 0〜6、0 は均一グリッド） | 4 |
| 4 | Output | ポップアップ（1=Flat / 2=Outlined / 3=Wireframe / 4=Source With Grid） | 2 |
| 5 | Border Width | 0〜32 px（スライダー 0〜4） | 1 |
| 6–8 | Border Color (R, G, B) | 各 0〜1 | (0, 0, 0) |
| 9 | Gap | 0〜64 px（スライダー 0〜8） | 0 |
| 10 | Amount | 0〜100（%） | 100 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- Threshold は表示 % から内部の標準偏差への換算（0..1 にクランプしてから
  ×0.5）を AE 境界と同じ順序で行う。コアは f64 通しなので、既定値 16 % は
  AE 版自身の式（0.08 / 0.5 × 100）で正確に 16 になる（f32 経由の拡幅は無い）。
- Min Cell / Depth は AE 境界では整数スライダー。この ABI では f64 で受け、
  0 方向へ切り捨ててからクランプする（整数で渡せば AE と同一になる）。
  Min Cell のクランプ範囲はスライダーの 1〜512 ではなく、ダウンスケール後の
  床（1）〜512 で、AE 境界・コアの `Settings::sanitized` と同じ。
- 範囲外・非有限の値はコア側の `Settings::sanitized` が AE 境界と同じ規則で処理する。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  AE 版では Min Cell・Border Width・Gap が `ds` 倍されるが、ホストは
  フルフレームを渡すため無倍率（AE の `ds = 1` 相当）で効く。Depth は
  個数なので AE でも拡縮されない。AE のプレビュー（低解像度で `ds > 1`）とは
  セルの細かさや枠の太さの効きが違うが、AE のフル解像度レンダーとは一致する。
- **格子の位相**: AE 版はルート格子（Min Cell × 2^Depth の固定グリッド）を
  レイヤー座標に固定し、部分チェックアウトでもフル描画と一致させる。
  この ABI はフレーム全体専用で、格子は渡されたフレームの左上を原点とする。
  YMM4 ではアイテムのフレーム左上が原点になるため、模様はアイテムに付いて
  動く（AE でレイヤーをトリミングした状態とは位相が一致しない場合がある）。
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
sRGB 符号化 f32 で動くため、変換（premultiplied ⇄ straight、8 bit の BGR 入替）は
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる。
Subdiv は詳細チャンネルを straight 色から読み、色の平均は premultiplied で取る
（どちらもコアがこの層の渡す straight 画像から導く）ため、透明画素の隠れた色は
premultiplied の重み（0）としてしか効かず、可視画素へ混ざることはない。
出力 α はエフェクト自身が計算する（リーフの平均 α × Gap・枠の形状カバレッジを
Amount で原画と合成）ため、Gap > 0 や Wireframe では不透明な入力でも
出力 α が 1 未満になる。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p subdiv_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p subdiv_ffi
# → target/x86_64-pc-windows-msvc/release/subdiv_ffi.dll
```

テストはパリティフィクスチャ（testdata/test01・test02、パリティ TOML と同じ
12 ケース）で ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間）、BGRA8 の往復（Amount 0 = 恒等パラメーターでの
バイト完全一致・float 経路との一致。後者は Wireframe の α<1 ケースでも確認）、
α=1/2 での premultiplied 往復（Subdiv の出力 α はエフェクト自身が計算するため、
比較対象は入力ではなくコア出力の premultiplied 化）、既定値補完
（NULL・短い配列・余分な値）とエラーコードを検証する。
