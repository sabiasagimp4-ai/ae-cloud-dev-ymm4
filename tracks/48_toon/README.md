# 48 Toon

Sabia_effects の `Sa_toon`（`Sa_toonMath.h`、`Sa_toon.cpp`、`common/SaFilter.h`）の Rust 移植。輝度を段階化してセル調に整え、入力の輝度勾配をもとにインク線を重ねる。CPU SmartFX、8/16/32 bpc、ストレートアルファ処理に対応する。

| 項目 | 対応 |
|---|---|
| プラグイン | `toon_plugin` → `dist/Sa_toon.aex` |
| AE 表示名・カテゴリ | Sa_toon 2・Sabiasagi |
| AE マッチ名 | `Sabiasagi Sa_toon2` |
| プレビュー | `toon_preview` |
| 画像処理 | [effect.rs](crates/toon_plugin/src/effect.rs) |
| AE との受け渡し | [lib.rs](crates/toon_plugin/src/lib.rs) |

## しくみ

1. ストレート RGB から Rec.709 輝度を求める。Levels の最近傍バンドへ量子化し、Band Softness の幅で三次の smoothstep を適用する。
2. 元の輝度とバンド化した輝度の比で RGB をスケールし、輝度を基準として Saturation を適用する。
3. 入力輝度に端クランプの 3×3 Sobel をかける。勾配の大きさを Edge Threshold × 8 と幅 Edge Softness × 8 + 0.0001 で滑らかに閾値処理し、Ink Color へ補間する。Edge Threshold 100% でインクを無効にする。
4. Amount で入力と合成する。Amount 0% では元の色とアルファを返す。

Sobel の差分と勾配強度は [ae_plugin_kit::sobel](../../crates/ae_plugin_kit/src/sobel.rs) を使用する。キットの行分割、AE の画素入出力とレイヤー座標の機能も使用する。バンド化と Sobel の計算は固定順序の四則演算、floor、平方根で構成する。

## 原典との差異・アルファ・部分レンダー

原典の名前とパラメーターを採用した。Band Softness 100% は原典コード通りバンド間全体に smoothstep を適用する。Sobel はバンド化前の輝度にかかるため、強いテクスチャにも線が入る。

原典は AE の乗算済み RGBA をストレートに戻して処理し、固定したアルファで再乗算して Amount を適用する。この移植はキットの境界で変換する。内部では固定アルファの乗算済み RGB を補間し、ストレートへ戻す。Amount 0% では有限の RGB をそのまま保持する。それ以外では極端な HDR 入力に上限を設け、NaN・無限大を有限化する。アルファは有限化と 0〜1 の範囲への制限を行う。

部分レンダーは要求範囲に 1 px の入力ハローを付け、絶対レイヤー座標で処理する。Sobel の外周クランプはレイヤーの実境界に適用する。半径は描画画素単位で固定する。

## 速度

共有 Linux VM でデフォルト設定を 9 回測った中央値。ネイティブはプレビューのレンダー時間、Windows は Wine 上の aexlo CPU Smart Render の実測値。

| 解像度 | ネイティブ | Windows AEX |
|---:|---:|---:|
| 1170×656 | 392 ms | 894 ms |
| 1920×1080 | 約 1 s | 2,284 ms |

## パラメーター

| # | 名前 | 種類・範囲 | 既定値 |
|---:|---|---|---:|
| 1 | Levels | 整数 2–32（表示 2–12） | 4 |
| 2 | Band Softness | 0–100% | 15% |
| 3 | Saturation | 0–300%（表示 0–200%） | 120% |
| 4 | Edge Threshold | 0–100% | 25% |
| 5 | Edge Softness | 0–100% | 15% |
| 6 | Ink Color | RGB | 黒 |
| 7 | Amount | 0–100% | 100% |

インデックスと名前は公開後に変えない。 [パラメーター互換性](../../docs/parameter-compatibility.ja.md)

## 確認

```sh
cargo test --release --locked -p toon_preview
scripts/cloud/build.sh toon
scripts/cloud/check.sh dist/Sa_toon.aex --depths 8,16,32
python3 scripts/cloud/parity.py toon
```

プレビューテストは Amount 0% の恒等性、アルファ、HDR と異常値の有限化、ワーカー数不変、部分レンダーと全体の切り出しの一致を確認する。

Toon のプレビューは 7 件、AEX チェックは 8・16・32 bpc で 15 件が合格。Windows AEX とネイティブプレビューの比較は Toon が 16/16、共通 Sobel を採用した ThinFilm が 8/8 で最大差 0。C++ ソースを独立に転記した NumPy 参照実装との比較は 10 ケースで最大 1 LSB、平均 0.000004 LSB（RGBA8）。

## 制限

輝度は作業空間の符号値から計算する。作業空間を別の色空間へ変換する処理は含まない。After Effects 本体での動作確認（L4）は未実施。

## YMM4 版

`crates/toon_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/toon_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色（Ink Color）は
R, G, B の 3 スロットに展開するので、AE パラメーター 7 個に対して
スロットは 9 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Levels | 整数 2–32（スライダー 2–12） | 4 |
| 1 | Band Softness | % | 15 |
| 2 | Saturation | %（有効 0–300、スライダー上限 200） | 120 |
| 3 | Edge Threshold | % | 25 |
| 4 | Edge Softness | % | 15 |
| 5–7 | Ink Color (R, G, B) | 各 0–1 | (0, 0, 0) |
| 8 | Amount | % | 100 |

検証（この VM で実施）：

- FFI テスト **12/12 通過**（うち FFI 固有 5 件）：パリティフィクスチャ
  （test01〜test04、パリティ TOML の 4 ケース＝default / Amount 0 /
  2 段ハードポスタリゼーション / 強エッジ＋カスタムインク色）で
  ABI 出力が `effect::render` とビット一致（タイト＋パディング付き
  ストライド）。BGRA8 は Amount 0 でバイト往復が完全一致、float 経路とも
  一致。α=1/2 の premultiplied 往復もビット一致（比較対象はコア出力の
  premultiplied 化）。既定値補完（NULL・短い配列・余分な値）と
  エラーコード 4 種も確認。
- `cargo xwin build -p toon_ffi` で `toon_ffi.dll` を生成（警告なし、
  エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\ToonYmm4\` に `ToonYmm4.dll` と `toon_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。
- AE 版との差：実質なし。toon のパラメーターはどれもダウンスケール
  係数（`ds`）で拡縮されず、位置依存性もない（Sobel の 1 px ハローは
  コア側で端クランプ）ため、YMM4 のフルフレーム出力は AE の
  フルフレームレンダーとビット単位で一致する。コアの % パラメーターは
  f64 の % 値のまま保持されるため、スロットも % のまま運ぶ
  （分率への換算はコア内部）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 46.53 | 48.11 | 1.83 | **25.39×** |
| Levels=2 | 43.38 | 45.78 | 1.86 | **23.30×** |
| Levels=12 | 44.79 | 45.60 | 1.84 | **24.35×** |
| BandSoftness=0 | 42.42 | 42.71 | 1.65 | **25.75×** |
| BandSoftness=100 | 41.69 | 43.28 | 1.68 | **24.76×** |
| Saturation=0 | 45.46 | 45.98 | 1.75 | **26.03×** |
| Saturation=200 | 45.90 | 48.69 | 1.91 | **24.08×** |
| EdgeThreshold=0 | 47.04 | 47.62 | 2.05 | **22.96×** |
| EdgeThreshold=100 | 43.68 | 44.53 | 1.65 | **26.40×** |
| EdgeSoftness=0 | 47.23 | 48.89 | 1.76 | **26.78×** |
| EdgeSoftness=100 | 47.81 | 48.95 | 1.82 | **26.32×** |
| Amount=0 | 13.10 | 13.46 | 0.48 | **27.28×** |
| Amount=50 | 49.76 | 51.88 | 2.00 | **24.92×** |
<!-- speed:end -->
