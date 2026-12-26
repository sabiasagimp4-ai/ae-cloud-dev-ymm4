# Rust → Blood → Rust

各エフェクトの重い計算（ホットカーネル）を [Blood](https://github.com/anomalyco/blood) v0.0.22 で書き直して設計を詰め、その設計を Rust に戻した記録です。配布する DLL は Rust だけでできていて、ビルドに Blood は要りません。

- `shared/`: 複数のエフェクトが使うカーネル（BGRA8 変換、`pow`、sRGB 変換）
- `effects/NN_名前/`: エフェクトごとのカーネル（`*.blood`）と、旧 Rust にそれを差し込む `hybrid.patch`
- 速度の表: [docs/speed.md](../docs/speed.md)
- Blood 版のビルド: `tools/effectbench/build_blood.sh NN 作業フォルダ`
- 比較: `tools/effectbench/bench.py --old 旧 --blood 作業フォルダ/lib --new 新 --only NN`（`--verify` で出力の完全一致を確認）

## 守っていること

- 出力は書き直し前と **1 バイトも変わらない**（8bpc と 32bit float の両方、全パラメータパターン）。IEEE 754 の演算の種類と順序を変えず、FMA も使わない
- 配布版は AVX2 があれば使い、無ければ同じ結果のスカラー版で動く
