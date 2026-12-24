# anaflare_ffi — Sa_anaflare の C ABI（AE 以外のホスト向け）

`anaflare_plugin` の `effect.rs`（AE プラグインとネイティブプレビューが使うのと
同一ファイル）を、小さく安定した C ABI で包んだ cdylib。最初の消費者は
`tracks/87_anaflare/ymm4/` の YMM4 映像エフェクトプラグイン。
形は Track 16 の `spectral_ffi` / Track 49 の `xdog_ffi` / Track 38 の
`sikiiti_ffi` をそのまま踏襲している。

.aex を他ホストで動かす方式（aexlo + ワーカープロセス）とは違い、エフェクトの
実体がプロセス内で直接動く。ホスト固有の事情（Direct2D の premultiplied 形式等）
はこの層の変換で吸収し、`effect.rs` 本体には一切手を入れない。

## 関数

```c
uint32_t onmk_abi_version(void);
size_t   onmk_anaflare_param_count(void);
int32_t  onmk_anaflare_process(
    const uint8_t* in_ptr,  int32_t in_stride,
    uint8_t*       out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double* params, size_t params_len);
```

- `onmk_abi_version` — ABI バージョン（現在 1）。破壊的変更で上げる。
- `onmk_anaflare_param_count` — パラメーターの **f64 スロット数（7）**。
  ホストは起動時に版と個数を照合し、不一致ならその DLL を使わないこと。
- `onmk_anaflare_process` — 1 フレーム処理。戻り値は下記のステータスコード。

`onmk_abi_version` は DLL ごとに 1 つで、形式・ステータスの定数は全エフェクト共通。

## パラメーター

`params` は f64 配列で、**AE 版プラグインのパラメーター順**に並べる。
色パラメーターは無いため、AE パラメーター 7 個がそのまま 7 スロットになる：

| スロット | 名前 | 範囲（有効） | 既定値 |
|---|---|---|---|
| 0 | Threshold | 0〜100（%） | 55 |
| 1 | Intensity | 0〜1000（%、スライダー 0〜300） | 100 |
| 2 | Streak Length | 0〜200（%、スライダー 0〜100） | 55 |
| 3 | Streak Intensity | 0〜1000（%、スライダー 0〜200） | 100 |
| 4 | Ghost Intensity | 0〜1000（%、スライダー 0〜200） | 100 |
| 5 | Squeeze | 100〜300（%） | 180 |
| 6 | Sources | 0〜32（整数へ切り捨て、スライダー 0〜8） | 5 |

- `params == NULL`、または `params_len` がスロット数未満の場合、不足分は既定値になる。
  多く渡した分は無視する。
- 既定値は AE プラグインがスライダー既定値として登録する値そのもの
  （パーセントは整数）。コア既定値 0.55 / 1.8 は f32 で正確に表せないため、
  `Settings::default()` からの導出では f32 ワイドニングを整数パーセントへ
  スナップする（`pct_default`、Track 67 の教訓）。スナップ後の値を変換して
  戻すと `Settings::default()` と完全一致することをテストで固定している。
- 変換は AE 境界（`anaflare_plugin` の `settings()`）の鏡写し：パーセントは
  100 で割り、Sources は整数へ切り捨てる。範囲クランプと非有限値の
  既定値フォールバックはコア側（`Settings::sanitized`、`render` が適用）で
  行われ、AE 境界と同一。
- **時間・状態のスロットは無い**：検出も描画も入力フレームだけから決まる
  決定論的な処理で、同じ画像 + 同じパラメーターは常に同じ絵になる。
- **ダウンスケール係数（`ds`）はこのエフェクトには存在しない**：コアは
  受け取ったバッファの寸法から画素スケールを導く（検出の最小距離・
  ストリーク長・base_r は全てバッファ寸法比）。YMM4 は常時フル解像度で
  渡すため、AE のプレビュー倍率のような換算は不要。

## 画素形式

| format | 意味 |
|---|---|
| 0 | BGRA8、premultiplied alpha、4 バイト/画素（Direct2D の `B8G8R8A8_UNorm` premultiplied） |
| 1 | RGBA32F、premultiplied alpha、16 バイト/画素（`R32G32B32A32_Float`） |

- ストライドはバイト単位で、行の実データより大きくてよい（パディングは読み飛ばす）。
  float 形式では 4 の倍数でなければならない。
- 入力と出力に同じバッファを渡してよい（インプレース可）。
- コアは straight alpha で処理する。この層で premultiplied ⇔ straight を
  変換する。アルファ 1 では変換は厳密に恒等。アルファ 0 の画素の隠れた色は
  premultiplied 形式では運べないため 0 になる（コアは色を輝度とブライトパス
  経由でしか読まず、アルファ自体は素通しするため、影響は「完全に透明な
  画素の色味」だけに限られる。リポジトリのアルファ契約として許容済み）。
- コア出力はクランプしない（加算フレアで 1.0 を超えうる）。float 形式では
  HDR のまま返る。8 ビット形式では [0, 1] にクランプして量子化する
  （リポジトリ共通の `to_u8` 丸め）。

## ステータスコード

| 値 | 意味 |
|---|---|
| 0 | 成功 |
| −1 | in/out ポインタが NULL |
| −2 | 幅・高さが範囲外（1〜32768） |
| −3 | 未知の format |
| −4 | ストライド不足、または float 形式で 4 の倍数でない |
| −100 | 内部でパニックした（出力バッファの内容は不定） |

## スレッド安全性

ラッパーは無状態で、呼び出しはリエントラント。YMM4 向けには
`onmk_anaflare_process` の入口でワーカ上限の上書き（プロセス全体）を
設定する：YMM4 は 1 フレームずつ描くため AE の MFR と違い全コアを
使ってよい。出力はワーカー数によらずビット単位で同一なので、
これは速度だけを変える。

## テスト

`cargo test --release -p anaflare_ffi`：

- パリティフィクスチャ（`scripts/cloud/parity/anaflare.toml` と同じ
  画像・パラメーター集合）で ABI 出力 = コア `effect::render` を
  ビット単位で照合（タイト/パディング付きストライド両方）。
- BGRA8：Intensity 0（恒等パラメーター集合）でのバイト往復の厳密一致、
  および不透明入力での 8 ビット経路 = float 経路の一致。
- RGBA32F：アルファ 1/2（2 の冪なので除算・乗算が厳密）での
  premultiplied 往復の厳密一致。
- 既定値・短い配列・余分な値・エラーパス。
