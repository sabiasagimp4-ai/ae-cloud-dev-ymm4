# cohdiffusion_ffi — CohDiffusion の C ABI（AE 以外のホスト向け）

`cohdiffusion_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/82_coherence_diffusion/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_cohdiffusion_param_count(void);
int32_t  onmk_cohdiffusion_gpu_status(void);
int32_t  onmk_cohdiffusion_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_cohdiffusion_param_count` — パラメーターの **f64 スロット数（7）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_cohdiffusion_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色・ポップアップは無いので、AE パラメーター 7 個 = f64 スロット 7 個：

| スロット | 名前 | 範囲（有効） | 既定値 |
|---|---|---|---|
| 0 | Iterations | 0〜1000 | 250 |
| 1 | Time Step | 0〜0.25 | 0.15（注1） |
| 2 | Coherence | 0〜0.01 | 0.001（注1） |
| 3 | Min Diffusion | 0〜0.1 | 0.001（注1） |
| 4 | Gradient Sigma | 0.1〜10（px） | 1 |
| 5 | Integration Scale | 0〜20（px） | 4 |
| 6 | Mix | 0〜100（%） | 100 |

- 注1：NULL / 不足時の既定値補完に使う内部既定スロットは、AE ホストが未操作の
  フロートスライダーへ渡す値そのもの（`PF_FloatSliderDef` の `dephault` は f32 の
  ため、f64 へ戻すと桁が広がる。Track 67 の知見）：Time Step は
  `0.15000000596046448`、Coherence / Min Diffusion は `0.0010000000474974513`。
  テスト（`defaults_match_the_ae_host`）がこの往復をピン留めしている。
  ホストがきれいな小数（0.15 等）を渡した場合は正確な f64 として扱われ、
  結果の差は 8 bit の 1 段をはるかに下回る。
- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 境界（`cohdiffusion_plugin` の `settings()`）の鏡写し：Iterations と
  Time Step は本数と率なので有効範囲にクランプするだけで解像度スケールしない。
  Mix は 100 で割って 0〜1 にクランプ。Gradient Sigma / Integration Scale は
  プラグインと共有の `Settings::scaled` を通す。コア側でも再サニタイズされる
  （非有限値は既定値に落ちる）。
- **時間・状態のスロットは無い**：拡散はフレーム状態を持たず、構造テンソルは
  入力フレームから作って全イテレーションで固定する。同じ画像 + 同じ
  パラメーターは常に同じ結果になる。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  ホストはフルフレームを渡すため、2 つの画素スケールは係数 1（AE のフル
  解像度相当）で効く。AE のプレビュー（ds>1）とは σ・ρ の効きが違うが、
  これは仕様である。
- **アンカー・位相の差は無い**：拡散は全画面・位置非依存の演算（コアの
  `render_region_at` も原点を無視する）なので、FFI の全フレーム出力は AE の
  全フレーム出力とビット単位で一致する。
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
この層が担う。α=0 の画素の隠れた色は premultiplied からは復元できないため 0 になる
（コアは拡散自体をプリマルチプライ空間で回すため、隠れた色が可視画素へ混ざる
ことはない）。float 形式では HDR 値を切り捨てない。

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
cargo test --release -p cohdiffusion_ffi            # ネイティブ検証（下記）
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p cohdiffusion_ffi
# → target/x86_64-pc-windows-msvc/release/cohdiffusion_ffi.dll
```

テストは ABI 出力がコアの `effect::render` とビット単位で一致すること
（比較は premultiplied 空間：コアは α チャンネル自身も拡散・混合するため
出力 α はコアが決める。不透明フィクスチャでは出力 α = 1 で両者は一致する）、
BGRA8 の往復（Iterations 0 の恒等・float 経路との一致）、α=1/2 での
premultiplied 往復、既定値補完（NULL・短い配列・余分な値）、エラーコード、
そして未操作既定値のピン留め（f32 で広がった既定値が AE ホストの
設定と一致すること）を検証する。

フィクスチャのサイズについて：パリティ画像は 1920×1080 で、既定
（250 イテレーション）の 1 描画がこの VM では約 64 秒かかる。全ケースを
実寸で回すと FFI + コアの二重描画でテストが現実的でなくなるため、
フィクスチャテストはパリティ画像を 4×4 ボックス平均で **480×270 に縮小**
して使う（fieldline_ffi の前例）。ラッパーの仕事は (画像, パラメーター) を
そのままコアへ渡すことで、サイズに依存しない。ケースは既定（test01・test02、
タイト + パディング付きストライド）と、振り切った 1 ケース（Iterations 500 /
Time Step 0.25 / Coherence 0.0001 / Min Diffusion 0.01、test01・タイト）。
1080p の AE ↔ プレビューのパリティ自体は `scripts/cloud/parity.py
cohdiffusion` で **26/26 bit-identical** が既に確定している。

## GPU モード

閾値を超えるフレームは、wgpu コンピュートによる GPU 実装
（`src/gpu.rs`）で描画されることがある。GPU 実装はこの FFI
クレートの中だけにあり、AE プラグイン（`cohdiffusion_plugin`）は
一切リンクしない — AE 側のパリティ（preview ↔ .aex のビット一致）
には影響しない。CPU コアが引き続き正であり、GPU 結果はビット
一致ではない（下記の許容範囲で受け入れる）。

- **式のグラフは CPU と同一**（輝度→σ 平滑→勾配→外積→ρ 平滑→
  拡散テンソル→premultiply→CED ステップ×N→アンプリマルチプライ
  ＋Mix）。違うのは精度だけ：全段 f32、超越関数は GPU 組み込み。
- **発動条件**（全て満たすときだけ）：画素数が **480×270 超**
  （転送・起動オーバーヘッドが勝つ小フレームは CPU。フィクスチャ
  サイズ 480×270 はちょうど閾値で CPU に残るため、ビット一致の
  FFI テストはどの機械でも決定的）、Iterations > 0 かつ Mix > 0
  （恒等ケースは CPU が正確かつ無料）、環境変数
  **`ONMK_COHDIFFUSION_NO_GPU`** が未設定、遅延初期化で
  ディスクリート／統合等の **非 CPU アダプタ**が得られた。
  ソフトウェアアダプタ（llvmpipe 等、デバイス種別 Cpu）は
  エンジンの初期化こそするが自動振り分けでは使わない
  （CPU 経路より遅いため。許容テストはエンジンを直接駆動する）。
- **失敗は全て CPU に落ちる**：アダプタ無し・初期化失敗は
  セッション全体を CPU に固定。デバイスロスト・捕捉されない
  GPU エラーはそのフレームを CPU で再計算し、以後も CPU。
  デバイス上限を超える巨大フレームはそのフレームだけ CPU。
  ホストに GPU の失敗が見えることはなく、ステータスコードの
  契約（panic → −100 は CPU 経路のもの）も不変。
- **状態照会**（追加エクスポート、ABI 版は 1 のまま。既存ホストは
  呼ばない）：`onmk_cohdiffusion_gpu_status()` → 0 = CPU のみ
  （アダプタ無し／初期化失敗／デバイスロスト）、1 = GPU 可用
  （ハードウェアアダプタ、閾値超で発動）、2 = GPU 可用
  （ソフトウェアアダプタ、自動振り分けは CPU のまま）、
  3 = `ONMK_COHDIFFUSION_NO_GPU` で無効化。呼び出しは初回
  レンダーと同じ遅延初期化を行う。
- **バックエンドは Vulkan のみ**：wgpu-hal 30 の DX12 バックエンドは
  このワークスペースの依存グラフではコンパイルできない
  （`windows` クレートの 0.58 系と 0.62 系が gpu-allocator の
  d3d12 型で衝突）。対象 GPU は全て Vulkan ドライバを持つため
  Vulkan 限定でビルドする（`wgpu` は default-features 無効 +
  `vulkan` / `wgsl`）。DLL は 220,160 B → **5,255,680 B**。
- **許容範囲と実測**：受け入れ基準はユーザーの決定（2026-11-28）
  で「CPU リファレンス比 max |Δ| ≤ フルスケールの 1 %、RMSE を
  報告」。フィクスチャ（480×270、llvmpipe）での実測は
  既定（test01）max |Δ| **0.0018 LSB**（フルスケールの 6.9e-6）・
  RMSE 1.1e-6、既定（test02）max 0.0018 LSB・RMSE 6.3e-7、
  振り切り（500 iter / 0.25 / 1e-4 / 0.01）max **0.0012 LSB**・
  RMSE 3.5e-7。検証済みプロトタイプの 1080p 実測も max
  0.0018 LSB / RMSE 7.4e-7 で、8 bit 出力は全画素一致だった。
  テスト `gpu::tests::gpu_matches_cpu_within_one_percent_on_fixtures`
  がこの比較を固定する（アダプタの無い環境ではクリーンにスキップ）。
- **未検証**：実機（RTX 3060）での速度とアダプタ認識、実機 GPU
  でのフィクスチャ再測、YMM4 本体での表示。llvmpipe の実行時間は
  速度の根拠に使っていない（評価時の机上推定は 1080p 既定で
  約 80〜120 ms）。
