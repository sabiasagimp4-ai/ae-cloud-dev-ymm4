# Track 88 — Sa_hatching（2Dハッチング）

承認済みのラウンド9 Python プロトタイプ（`paper_effects_round9.py` の
`hatch`）の移植。画像のトーンに応じて、構造に沿った細線を6段階の密度で重ねる。
Ink は白紙に黒の線を描き、Colour Print は RGB の3版を乗算する。
AE では CPU SmartFX の 8 / 16 / 32 bpc に対応する。

| 項目 | 値 |
| --- | --- |
| 表示名 | `Sa_hatching` |
| カテゴリ | `ONMK` |
| マッチ名 | `ONMK Sa_hatching` |
| 成果物 | `dist/Sa_hatching.aex` |
| パラメータ | 4（下表） |
| 入力チェックアウト | レイヤー全体（`1 << 20` px マージン） |

| # | パラメータ | 型 | 既定値 | 備考 |
| --- | --- | --- | --- | --- |
| 1 | Scale | float | 1.0 | 0.25〜8。シード間隔と追跡ステップの倍率 |
| 2 | Misregistration | float | 0.0 | 0〜8 px。Colour Print の水平版ずれを整数ピクセルに丸める |
| 3 | Seed | int | 0 | −100000〜100000。ストロークを配置する乱数列のずらし |
| 4 | Mode | popup | 1 = Ink | 2 = Colour Print。公開時の末尾に配置 |

スライダーの既定値は f32 で正確に表せる。
公開後のパラメータの並び・型・名前は[互換性方針](../../docs/parameter-compatibility.ja.md)に従う。

## モードと出典

| Mode | 処理 |
| --- | --- |
| 1 — Ink | Rec.709 輝度の接線場に沿って白紙に黒インクを描く |
| 2 — Colour Print | RGB 各チャンネルの接線場で白紙に純色インクを描き、3版を乗算する |

Praun, Hoppe, Webb & Finkelstein, “Real-Time Hatching,” SIGGRAPH 2001,
pp. 581–586. [DOI 10.1145/383259.383328](https://doi.org/10.1145/383259.383328) /
[著者の論文ページ](https://hhoppe.com/proj/hatching/)。
原論文は、トーン別に事前生成したハッチングテクスチャ（Tonal Art Maps）を
3D 曲面に貼り、曲率方向に線を沿わせる。本実装は2D静止画への適応で、
画像自身のトーンと構造テンソルからフレームごとに線を生成する。

## しくみ

1. トーンを σ=1.5 の Gaussian で平滑化する。内部は中央差分、端は片側差分で勾配を求める。
   構造テンソルの成分を ρ=4.0 の Gaussian で平滑化し、主方向から 90° 回した接線場を作る。
   Gaussian の端処理は SciPy の `reflect`（端の画素を繰り返す鏡映）に合わせる。
2. トーンしきい値 0.82 / 0.66 / 0.50 / 0.36 / 0.22 / 0.10 に対して、13 / 12 / 11 / 10 / 9 / 8 px
   間隔のグリッドにシードを置く。グリッド原点は間隔の半分、ジッターは ±間隔の1/3。
   トーンがしきい値未満の点を使い、最淡レベルだけ勾配ノルムが 0.015 を超える点に絞る。
3. シードから双方向に 1.6 px ずつ、片側最大7ステップを追跡する。奇数番目のレベル
   （0 始まり）は接線を 60° 回して交差線を描く。候補点の座標・トーン・方向の
   条件で追跡を打ち切り、各ポリラインをアンチエイリアスなしの 1 px 線で描く。
4. Colour Print は R 版を左、B 版を右に Misregistration の丸め値だけ移動する。
   G 版は固定する。空いた領域は白で埋め、3版を乗算する。

Scale はシード間隔と追跡ステップに適用する。平滑化の幅は描画画素で固定する。
AE・プレビュー・YMM4 は同じ描画コアを使う。部分レンダーは全体を処理してから切り出す。
アルファはストレートで扱い、入力の有限な 0〜1 の値を保持する。

## プロトタイプからの相違

- NumPy の PCG64（初期値 9）を SplitMix64 に置換した。乱数列はフレームごとに
  `9 + Seed` から始まる。レベル・チャンネルの順序と、各レベルの x 座標列→y 座標列の
  消費順を固定した。ホストをまたいで結果を再現でき、作例と比べると個々の線の位置が異なる。
- 1 px 線は Pillow と同様に座標の小数部を切り捨て、Bresenham 法で近似する。
  Gaussian の係数生成は共有キットを使う。トーンや補間の中間値は主に f32 で扱うため、
  Python の f64 演算と丸めが異なることがある。
- Scale・Seed の操作、および Colour Print の版ずれを追加した。Scale=1 では元の
  間隔とステップ幅を使用し、Misregistration=0 では全版を原位置で重ねる。

## 検証

```sh
cargo test -p hatching_preview
AE_LLVM_RC=/usr/bin/llvm-rc-18 scripts/cloud/build.sh hatching
scripts/cloud/check.sh dist/Sa_hatching.aex --depths 8,16,32
python3 scripts/cloud/parity.py hatching
```

プレビューの単体テストは5件、FFI のリリーステストは9件、Track 84 の
回帰テストは21件が通過した。Windows 向けのクロスビルドとマッチ名検査に成功し、
aexlo の 8 / 16 / 32 bpc チェックは15件すべて通過した。

test01 と test02（1920×1080）で Ink 既定値、Colour Print 既定値、
Colour Print の Misregistration=3、Ink の Scale=2 を比較した。
プレビューと `.aex` は8件すべて完全一致し、最大差・平均差・差分画素数はすべて0だった。

承認済みの作例 A・B（幅 768 px）を両モードで目視比較した。明部の余白、
暗部の交差線、RGB 版の重なりは同じ傾向を示した。白以外の画素率の差は
4 比較で最大 0.21 パーセントポイントだった。

```sh
out="$HOME/workspace/track88_outputs"
mkdir -p "$out/ink" "$out/colour"
cargo run --release --locked -q -p hatching_preview -- \
  testdata/test01_1920x1080.png --out "$out/ink" --no-sheet --set "Mode=1"
cargo run --release --locked -q -p hatching_preview -- \
  testdata/test01_1920x1080.png --out "$out/colour" --no-sheet --set "Mode=2"
mv "$out/ink/test01_1920x1080-out.png" "$out/88_hatching_ink.png"
mv "$out/colour/test01_1920x1080-out.png" "$out/88_hatching_colour_print.png"
```

## 性能（1920×1080、プレビュー実測）

`test01_1920x1080.png` をリリースビルドのプレビューで3回ずつ処理した。
実行時間は PNG の読み込み・書き出し込みの中央値。コンパイル時間は含めていない。
検証環境は AMD EPYC 9D25（4論理 CPU）。

| Mode | 実行時間の中央値 | 3回の範囲 |
| --- | ---: | ---: |
| 1 — Ink | 0.745 秒 | 0.733〜0.782 秒 |
| 2 — Colour Print | 1.922 秒 | 1.887〜2.102 秒 |

## YMM4

Track 84 と同じ構成で、`crates/hatching_ffi` のステートレス C ABI と
`ymm4/` の C# レイヤーを使用する。アセンブリ・配置フォルダ名は `SaHatchingYmm4`。
4つの f64 スロットは AE と同じ Scale、Misregistration、Seed、Mode の順。
ローカル NuGet ソースと YMM4 参照 DLL を指定して復元に成功した。
Windows x64 の Rust DLL をクロスビルドし、.NET 10 で Release ビルドを確認した
（警告0件・エラー0件）。詳しい手順は [FFI の README](crates/hatching_ffi/README.md) を参照。

## 未確認

After Effects 本体と YMM4 本体での表示・動作は未検証。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 153.63 | 30.58 | 14.56 | **10.55×** |
| Mode=ColourPrint | 415.57 | 67.97 | 40.44 | **10.28×** |
| Scale=0.25 | 324.97 | 65.02 | 26.00 | **12.50×** |
| Scale=4 | 131.59 | 25.13 | 8.31 | **15.83×** |
| Misregistration=8 | 148.21 | 28.66 | 14.28 | **10.38×** |
| ColourPrint,Misregistration=8 | 408.87 | 63.92 | 40.87 | **10.00×** |
| ColourPrint,Scale=4 | 363.50 | 49.49 | 23.74 | **15.31×** |
<!-- speed:end -->
