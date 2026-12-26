# 09 Sa_saido

**彩度だけを変える**エフェクト。どの色空間で彩度を変えるかを 25 種類から選べる。
CPU の SmartFX、8 / 16 / 32 bpc、ストレートアルファ。色空間の変換は共通クレート `crates/ae_color` が受け持つ。

| | |
|---|---|
| プラグイン | `crates/sa_saido_plugin` → `Sa_saido.aex`（表示名 `Sa_saido`、カテゴリ `ONMK`、マッチネーム `ONMK Sa_saido`） |
| プレビュー | `crates/sa_saido_preview`（プラグインの `effect.rs` をそのまま取り込む） |
| 画像処理 | `src/effect.rs`（画素ごとの処理、ユニットテスト）。変換と彩度の規則は `ae_color::Space` |
| AE との受け渡し | `src/lib.rs` |

## パラメーター

| # | 名前 | 種類 | 既定値 | 内容 |
|---|---|---|---|---|
| 1 | 色空間 | ポップアップ（25 種類） | CIELAB | 彩度を変える色空間（下の表） |
| 2 | 彩度 | % 0〜400（スライダー 0〜200） | 100 | 100 % でそのまま、0 % でその色空間の灰色、100 % より上で鮮やかに |
| 3 | 入力のガンマ | sRGB / Linear / Rec.709 / Gamma 2.2 / Gamma 2.4 | sRGB | レイヤーの RGB のエンコード。リニア化したプロジェクトでは Linear |

インデックスと変数名、ポップアップの順番は公開後に変えない（`docs/parameter-compatibility.ja.md`）。追加は末尾だけ。
パラメーター名は日本語（Sa_inshou と同じ。aexlo では `#1`〜`#3` で指定する）。

## 色空間と「彩度」の意味

色空間ごとに、色を変えても**動かさないもの**が違うので、同じ % でも見え方が変わる。

| # | 色空間 | 彩度の変え方 | 動かさないもの |
|---|---|---|---|
| 1 | YIQ | I・Q を倍 | 輝度 Y（BT.601 の重み） |
| 2 | CIELAB | a*・b* を倍 | 明度 L* |
| 3 | HSV | S を倍（1 で頭打ち） | 色相・明度 V |
| 4 | RGB | R・G・B の平均から遠ざける / 近づける | R・G・B の平均 |
| 5 | CIE XYZ | 同じ Y の白（D65）から遠ざける | 輝度 Y |
| 6 | HSL | S を倍（1 で頭打ち） | 色相・L |
| 7 | HSI | S を倍（1 で頭打ち） | 色相・I（平均） |
| 8 | HWB | 1 − W − B を倍（W ≥ 0 で頭打ち） | 色相・B |
| 9〜13 | YUV (BT.601)・YDbDr・YCbCr (BT.601 / 709 / 2020) | 色差 2 つを倍 | 輝度 Y |
| 14 | YCoCg | Co・Cg を倍 | Y |
| 15 | CIE xyY | 色度 xy を白色点から遠ざける（スペクトル軌跡の 700・520・380 nm の三角形で頭打ち） | 輝度 Y |
| 16・18 | CIE LCh(ab)・LCh(uv) | C* を倍 | L*・色相 |
| 17 | CIELUV | u*・v* を倍 | L* |
| 19・20 | Oklab・Oklch | a・b（C）を倍 | L |
| 21 | LMS（Hunt-Pointer-Estevez） | 同じ L+M+S の白から遠ざける | L+M+S |
| 22 | ICtCp（BT.2100 PQ） | Ct・Cp を倍 | I |
| 23 | Jzazbz | az・bz を倍 | Jz |
| 24 | Linear RGB | リニアの R・G・B の平均から遠ざける | リニアの平均 |
| 25 | CMY | C・M・Y の平均から遠ざける（RGB と同じ結果） | 平均 |

- YIQ・YUV・YCbCr・HSV・HSL・RGB などの**映像・色相系**は、定義どおりエンコードされた値（R'G'B'）のまま計算する。
- XYZ・Lab・Luv・Oklab・ICtCp・Jzazbz・LMS・Linear RGB などの**CIE・知覚系**は、「入力のガンマ」でリニアに戻してから計算し、戻す。
  なので「入力のガンマ」はこれらの色空間でだけ結果を変える。
- RGB の原色は sRGB / BT.709（D65）とみなす。ICtCp と Jzazbz では RGB の 1.0 を 203 cd/m²（BT.2408 の基準白）とする。
- 0 % の灰色は色空間ごとの無彩色。Oklab は 0.2 %、ICtCp・Jzazbz は 2 % ほど D65 の灰色からずれる（その色空間の中立軸の定義による）。
- 彩度を大きく上げると sRGB の色域の外に出る（マイナスや 1 を超える値）。32 bpc ではそのまま残り、8 / 16 bpc では書き出しで切り詰められる。
  xyY で青紫を強く上げたときの段差はこれ。
- アルファはそのままコピーする。100 % では入力をそのまま返す（ビット単位で同じ）。

## 確認

```bash
cargo test --release --locked -p sa_saido_preview -p ae_color -p ae_detmath
cargo run --release --locked -p sa_saido_preview -- --set "色空間=YIQ" --set "彩度=150"
cargo run --release --locked -p sa_saido_preview -- --compare 180    # 25 色空間を並べた spaces-<名前>.png
scripts/cloud/build.sh saido                                         # dist/Sa_saido.aex
scripts/cloud/check.sh dist/Sa_saido.aex --depths 8,16,32
python3 scripts/cloud/parity.py saido
```

ユニットテスト（期待値は仕様から決めたもの）:
- `ae_color`: 25 色空間 × 5 ガンマで往復が元に戻る（範囲外の値も）。sRGB の赤の CIELAB・LCh・CIELUV・Oklab が公表値と一致、白が L* 100・a* b* 0、
  xyY の白が D65（0.3127, 0.3290）。彩度 1 で元のまま、0 で灰色、上げると R・G・B の幅が広がり、その色空間の明るさの成分は動かない。
  HSV・HSL・HSI・HWB は飽和を超えない。xyY は三角形の外に出ない。
- `ae_detmath`: ln・exp・pow・atan2・sin/cos（精密版）が libm と数 ulp 以内。
- `effect.rs`: ポップアップの順番とラベル、100 % で入力のまま、0 % で無彩色・アルファ保持、上げ下げで色の幅が増減、
  色空間ごとに結果が違う、ガンマは CIE・知覚系でだけ効く、部分描画 = 全体の同じ画素、スレッド数でビット単位で同じ、NaN・HDR で有限。

## 速さ

1920×1080、4 コア（クラウドの開発環境）、彩度 150 % で 1 枚あたり:

| 色空間 | 8 bpc の写真 | 色がほぼ全部違う画像（ノイズ） |
|---|---|---|
| YIQ・YUV・YCbCr・YCoCg・RGB・CMY | 15〜30 ms | 15〜25 ms |
| HSV・HSL・HWB | 30〜40 ms | 35〜40 ms |
| HSI | 23 ms | 75 ms |
| CIELAB・CIELUV・XYZ・xyY・Oklab・LMS・Linear RGB | 28〜45 ms | 100〜160 ms |
| LCh(ab)・LCh(uv)・Oklch | 43〜47 ms | 205〜217 ms |
| ICtCp・Jzazbz | 95 ms | 405〜440 ms |

速くするためにしていること（どれも結果のビットは変えない）:
- **ガンマを外した値のキャッシュ**（`ae_color::DecodeCache`）: 8 bpc の値はチャンネルごとに 256 通りしかないので、sRGB などの pow がほぼ表引きになる。
- **色ごとの結果のキャッシュ**: 同じ RGB の画素は 1 回だけ計算する（重い色空間だけ）。写真は同じ色が多いので効く。
- **ln・exp を表引き + 短い多項式に**（`ae_detmath`、表はコンパイル時に計算）: pow が 33 ns → 21 ns。

キャッシュは画素の値だけで引く直接マップなので、どの順番・どのスレッド分けでも、キャッシュなしと同じビットになる（テストで確認）。
pow・cbrt・atan2 は OS によって結果が変わらないよう自前の実装なので、色がほぼ全部違う 32 bpc の素材では標準ライブラリより遅い。

## YMM4 版

`crates/sa_saido_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/sa_saido_ffi/README.md`）。

パラメーターは AE 順の f64 スロットで渡す。色・ポイントのパラメーターは
無いので展開はなく、AE パラメーター 3 個に対してスロットも 3 個：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | 色空間 | ポップアップ 1〜25 | 2（CIELAB） |
| 1 | 彩度 | %（有効 0〜400、スライダー上限 200） | 100 |
| 2 | 入力のガンマ | ポップアップ 1〜5 | 1（sRGB） |

検証（この VM で実施）：

- FFI テスト **16/16 通過**（うち FFI 固有 5 件、コアのテスト 11 件を
  取り込み）：パリティフィクスチャ（test01・test02、パリティ TOML の
  12 ケース）で ABI 出力が `effect::render` とビット一致
  （タイト＋パディング付きストライド）。BGRA8 は彩度 100 %（恒等）で
  バイト往復が完全一致、float 経路とも一致。α=1/2 の premultiplied
  往復もビット一致（比較対象はコア出力の premultiplied 化）。
  既定値補完（NULL・短い配列・余分な値）とエラーコード 4 種も確認。
- `cargo xwin build -p sa_saido_ffi` で `sa_saido_ffi.dll` を生成
  （警告なし、エクスポート 3 関数を確認）。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `user\plugin\SaidoYmm4\` に `SaidoYmm4.dll` と `sa_saido_ffi.dll` を配置済み。
- **YMM4 本体での表示・動作確認は未実施**（実機の Windows で要確認、
  リポジトリ全トラック共通）。特にポップアップ 2 つ（色空間 25 種 /
  入力のガンマ）の表示名と既定値の効きは実機で初確認になる。
- AE 版との差：実質なし。saido は画素ごとの処理で近傍を読まず、
  パラメーターはどれもダウンスケール係数（`ds`）で拡縮されないため、
  YMM4 のフルフレーム出力は AE のフルフレームレンダーとビット単位で
  一致する。彩度の既定値 100 % は分率 1.0 と f32 で相互に正確なので、
  既定値の f32 化けも起きない。ポップアップは AE の 1 始まりの値を
  そのまま運び、範囲外はコア側が既定値へ落とす（AE と同じ）。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 9.32 | 0.29 | 0.43 | **21.86×** |
| Sat=150,Space=YIQ | 14.62 | 8.28 | 1.39 | **10.51×** |
| Sat=150,Space=CIELAB | 38.59 | 8.28 | 3.59 | **10.75×** |
| Sat=150,Space=HSV | 27.23 | 12.12 | 2.99 | **9.12×** |
| Sat=150,Space=RGB | 12.75 | 8.49 | 1.31 | **9.77×** |
| Sat=150,Space=XYZ | 29.34 | 6.05 | 2.41 | **12.17×** |
| Sat=150,Space=HSL | 27.14 | 12.51 | 3.10 | **8.76×** |
| Sat=150,Space=HSI | 24.88 | 6.47 | 3.42 | **7.27×** |
| Sat=150,Space=HWB | 28.42 | 12.53 | 3.06 | **9.28×** |
| Sat=150,Space=YUV | 17.64 | 8.04 | 1.39 | **12.67×** |
| Sat=150,Space=YDbDr | 11.82 | 8.20 | 1.39 | **8.50×** |
| Sat=150,Space=YCbCr601 | 15.07 | 8.19 | 1.47 | **10.29×** |
| Sat=150,Space=YCbCr709 | 17.28 | 8.16 | 1.37 | **12.62×** |
| Sat=150,Space=YCbCr2020 | 19.53 | 8.09 | 1.51 | **12.90×** |
| Sat=150,Space=YCoCg | 13.60 | 8.08 | 1.26 | **10.79×** |
| Sat=150,Space=xyY | 30.91 | 6.90 | 2.65 | **11.69×** |
| Sat=150,Space=LCh(ab) | 46.68 | 10.90 | 5.32 | **8.78×** |
| Sat=150,Space=CIELUV | 37.78 | 7.75 | 3.01 | **12.56×** |
| Sat=150,Space=LCh(uv) | 49.57 | 10.94 | 5.17 | **9.58×** |
| Sat=150,Space=Oklab | 35.39 | 7.50 | 3.26 | **10.86×** |
| Sat=150,Space=Oklch | 49.76 | 11.90 | 5.59 | **8.90×** |
| Sat=150,Space=LMS | 27.64 | 6.18 | 2.30 | **12.00×** |
| Sat=150,Space=ICtCp | 94.98 | 22.69 | 11.23 | **8.46×** |
| Sat=150,Space=Jzazbz | 104.95 | 24.03 | 11.94 | **8.79×** |
| Sat=150,Space=LinearRGB | 27.40 | 5.89 | 2.28 | **12.03×** |
| Sat=150,Space=CMY | 11.32 | 8.59 | 1.32 | **8.61×** |
| Sat=150,Gamma=Linear | 22.18 | 5.01 | 2.72 | **8.16×** |
| Sat=150,Gamma=Rec709 | 36.14 | 8.00 | 3.45 | **10.48×** |
| Sat=150,Gamma=Gamma2.2 | 36.49 | 7.69 | 3.42 | **10.67×** |
| Sat=150,Gamma=Gamma2.4 | 36.07 | 7.56 | 3.45 | **10.46×** |
| Saturation=0 | 36.87 | 8.20 | 3.47 | **10.63×** |
| Saturation=400 | 37.15 | 8.10 | 3.48 | **10.69×** |
<!-- speed:end -->
