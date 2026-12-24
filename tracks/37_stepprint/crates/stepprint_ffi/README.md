# stepprint_ffi — StepPrint の C ABI（AE 以外のホスト向け）

`stepprint_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/37_stepprint/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` を踏襲するが、本トラックには
**意図的な ABI 追加**がある（下記「窓エントリ」）。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## なぜ拡張が要るか

StepPrint は時間方向のエフェクトで、出力フレームは「保持された基準コマ＋
Shutter Frames 枚分の過去フレーム」の窓の合成である。コアの入口は
`render_window(settings, frames, frame, workers)` という純粋関数なので、
ABI はステートレスのまま保てる。ただし入力が 1 フレームでは足りない。
そこで標準の単一フレーム入口に加えて、窓を丸ごと渡す拡張入口を 1 つ追加した。
どちらの入口も状態を持たない（同じ入力 → 同じ出力、任意スレッドから同時呼び出し可）。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_stepprint_param_count(void);
int32_t  onmk_stepprint_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
int32_t  onmk_stepprint_process_window(
    const uint8_t* base_ptr, int32_t base_stride,
    const uint8_t* const* past_ptrs, const int32_t* past_strides,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_stepprint_param_count` — パラメーターの **f64 スロット数（16）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_stepprint_process` — 単一フレーム入口（下記）。
- `onmk_stepprint_process_window` — 窓入口（下記）。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べ、
末尾にタイムラインのフレーム番号のスロットを 1 つ追加する
（Track 47 glitchchroma の前例。色・ポイントは無いので展開は無く、
AE パラメーター 15 個 → f64 スロット 16 個）：

| スロット | 名前 | 範囲 | 既定値 |
|---|---|---|---|
| 0 | Hold Frames（整数） | 1〜240（AE スライダーは 1〜24） | 3 |
| 1 | Shutter Frames（整数） | 1〜48（AE スライダーは 1〜24） | 3 |
| 2 | Method（ポップアップ） | 1=Average / 2=Blend Modes / 3=Absolute Difference | 1 |
| 3 | Blend Mode（ポップアップ） | 1〜15（AE 版の順序） | 2 (Add) |
| 4 | Stack Order（ポップアップ） | 1=Past on Top / 2=Base on Top | 1 |
| 5 | Decay | 0〜100（%） | 0 |
| 6 | Phase Offset（整数） | 0〜239（AE スライダーは 0〜23） | 0 |
| 7 | Jitter | 0〜100（%） | 0 |
| 8 | Seed（整数） | 0〜9999（スライダー 0〜999） | 0 |
| 9 | Threshold | 0〜100（%） | 0 |
| 10 | Threshold Target（ポップアップ） | 1=Bright / 2=Dark | 1 |
| 11 | Threshold Softness | 0〜100（%） | 10 |
| 12 | Shake Position | 0〜10000 px（スライダー 0〜100） | 0 |
| 13 | Shake Rotation | 0〜360 | 0 |
| 14 | Shake Zoom | 0〜90（%、スライダー 0〜20） | 0 |
| 15 | **Frame（追加スロット）** | タイムラインのフレーム番号 | 0 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 変換は AE 版 `settings()` の写し：整数スライダーは 0 方向へ切り捨ててから
  有効範囲へクランプ、% スライダーは f64 で 100 で割ってから f32 化、
  ポップアップはコア自身の `from_popup` を通す。Shake 系は AE 版どおり無クランプ。
  コアには `sanitized` が無く、Hold / Shutter の最終クランプはコアのアクセサ側でも行われる。
- フレームスロットは単一フレーム入口では「基準コマ判定」とシェイクのハッシュに、
  窓入口ではシェイクのハッシュに使われる（窓の選択自体は呼び出し側の仕事）。
- AE 境界にある解像度ダウンスケール係数（`ds`）はこの ABI には無い。
  StepPrint のパラメーターは元々どれも解像度スケールされないので、失うものはない。
- スキーマはホスト側（C# のプロパティ宣言）に写像する。理由：YMM4 のパラメーター
  編集 UI はコンパイル時に実プロパティと属性が要るため、実行時スキーマからは生成できない。
  版・個数の照合が DLL とプラグインの食い違いを検出する安全弁。

## 単一フレーム入口（レガシー経路の再現）

`onmk_stepprint_process` は AE 版の **レガシー Render 経路**をそのまま再現する：

- フレームスロットのフレームが現在の設定で基準コマそのものである場合
  （`base_frame(settings, frame) == frame`）、入力を単一フレームの窓として合成する。
  単一レイヤーでも Threshold マスクの自己合成・Motion の自己差分・シェイクは効く。
- そうでない場合、入力は**無変換で出力へコピー**される（素通し）。
  これは原典のシークミス時の振る舞いで、AE 版レガシー経路も同じである。
- 既定値（フレーム 0）は基準コマなので、パラメーター無しで呼ぶと
  単一フレーム合成（既定設定では恒等）になる。

本格的に窓合成したいホストは窓入口を使うこと。単一フレーム入口は
ABI の均一性と、窓を供給できないホスト向けのフォールバックである。

## 窓入口（本トラックの ABI 追加）

```c
int32_t onmk_stepprint_process_window(base, base_stride, past_ptrs, past_strides, out, ...);
```

- `base_ptr` は窓の最若フレーム（age 0 = 基準コマ）。必須（NULL はエラー -1）。
- `past_ptrs` / `past_strides` は age 1〜23 の並行配列（23 要素）。
  ポインタが NULL の age は「ホストが供給できなかったフレーム」として読み飛ばす
  （AE の多時刻チェックアウト失敗時と同じ意味論。年齢ごとの重みは詰めずに保持される）。
  `past_ptrs` 自体が NULL なら過去フレーム無しとして扱う。
  `past_ptrs` が非 NULL で `past_strides` が NULL の場合はエラー -1。
- **窓の選択は呼び出し側の仕事**である。AE 版は PreRender でコアの
  `window_frames(settings, frame)`（= 基準コマから Shutter 枚分を若い順に、
  負のフレームは落とす）を計算してその時刻列をチェックアウトする。
  ホストも同じ関数（またはその移植）で選択し、選んだフレームを age 順に渡すこと。
- 現在の Shutter Frames より大きい age のエントリは無視される
  （AE のチェックアウト列がそもそも Shutter 本しか無いことの再現）。
- 全フレームは同じ width / height / format を共有する。出力は基準コマの寸法。
  出力バッファは基準コマのバッファと同一でもよい（全入力をデコードしてから書く）。
- 返り値・形式・ストライド規則は単一フレーム入口と共通。

## ピクセル形式

| 値 | 形式 | バイト順 | α |
|---|---|---|---|
| 0 | BGRA8 | B, G, R, A（各 1 バイト） | premultiplied |
| 1 | RGBA32F | R, G, B, A（各 f32） | premultiplied |

- ストライドはバイト単位で、行バイト数以上ならよい（余分は読み飛ばす）。
  float 形式では 4 の倍数であること。入力と出力は同一バッファ可（インプレース可）。
- コアは straight α で計算する。デコードで premultiplied → straight 化し、
  結果を premultiplied に戻して書く。不透明（α=1）では両方向とも無損失。
- α=0 の画素の隠れた色は premultiplied から復元できない（色 0 として扱う）。
  StepPrint のコアは premultiplied 空間で合成するため隠れ色は合成結果に
  影響しないが、Threshold マスクだけは straight 色の輝度を見るため、
  α=0 画素は AE 版（隠れ色が見える）とはマスクが変わりうる。α>0 の画素は正確に復元される。
- コアはシェイクでフレーム外を透明としてサンプルするため、不透明入力でも
  出力 α が 1 未満になることがある（端の半透明）。比較・合成は premultiplied で行うこと。

## ステータスコード

| 値 | 意味 |
|---|---|
| 0 | 成功 |
| -1 | 必須ポインタが NULL（窓入口で基準コマが無い場合を含む） |
| -2 | width / height が範囲外（1〜32768） |
| -3 | format が未知 |
| -4 | ストライド不足（または float 形式で 4 の倍数でない） |
| -100 | コアが panic した（出力は不定） |

## ビルドとテスト

```sh
cargo test --release -p stepprint_ffi
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stepprint_ffi
# → target/x86_64-pc-windows-msvc/release/stepprint_ffi.dll
```

テストは次をビット一致で固定する：

- パリティ TOML の全 7 ケース × test01/test02 × タイト/パディング付きストライドを
  時刻 0 の単一フレーム入口で実行し、コアの `render_window` と比較
  （aexlo に時刻制御が無いため .aex は常に時刻 0 で、窓は単一フレームになる —
  パリティ TOML のカバレッジ制限と同じ範囲）。
- 窓入口：合成シーケンス（24×16）に対し、AE グルーと同じ選択（コアの
  `window_frames`）で窓を組み、全窓あり／途中欠け／Shutter=1／3 方式／
  Base on Top／Decay の重み打ち切り／Threshold／位相・ジッター付きグリッド／
  シェイク（フレームスロット依存）を `render_window` と比較。
  Shutter を超える age を渡しても無視されることも固定。
- BGRA8 の恒等往復（既定値・フレーム 0）、BGRA8 と float 経路の一致（不透明入力）、
  α=1/2 の premultiplied 往復、基準コマでないフレームの素通し（バイト単位で無変換）、
  既定値の充填規則（NULL・短い配列・余分な値）とエラーコード 4 種、
  窓入口のエラー（基準コマ NULL・ストライド配列欠落・過去フレームのストライド不足）。
