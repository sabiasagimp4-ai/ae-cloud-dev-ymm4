# ae-cloud-dev-ymm4

ゆっくりMovieMaker4（YMM4）向け映像エフェクトプラグイン集です。
描画の実体は Rust で書かれたエフェクトコアで、C# プラグインが
ネイティブ DLL（C ABI）をプロセス内で直接呼びます。

収録プラグインは 44 本です。各プラグインの詳細は
`tracks/<トラック>/ymm4/README.md` を参照してください。

## 適用例

同じ写真（1920×1080）に全 44 エフェクトを適用した例です。
パラメータは原則として既定値で、既定値では変化が見えないものは
効果が見える程度に調整しています。

![元画像](docs/images/original.jpg)

![適用例 1](docs/images/effects-1.jpg)

![適用例 2](docs/images/effects-2.jpg)

## 入手方法

ビルド済みパッケージは
[Releases](https://github.com/sabiasagimp4-ai/ae-cloud-dev-ymm4/releases)
からダウンロードできます（`YMM4_effects_v1.2.1.zip`）。
zip 内の各 `.ymme` を YMM4 のプラグインフォルダへ入れてください。

## 対応環境

- YukkuriMovieMaker4（YMM4）v4.57 系で動作確認しています
  （プラグインは `net10.0-windows10.0.19041.0` 対象）。
- Windows x64。

## プラグイン一覧

| プラグイン | ソース |
|---|---|
| Color Kuwahara | [`tracks/04_color_kuwahara`](tracks/04_color_kuwahara/) |
| Channel Kuwahara | [`tracks/05_channel_kuwahara`](tracks/05_channel_kuwahara/) |
| Vector Warp | [`tracks/06_vector_warp`](tracks/06_vector_warp/) |
| Sa_svdrank | [`tracks/07_sa_svdrank`](tracks/07_sa_svdrank/) |
| Sa_inshou | [`tracks/08_sa_inshou`](tracks/08_sa_inshou/) |
| Sa_saido | [`tracks/09_sa_saido`](tracks/09_sa_saido/) |
| Line Integral Convolution | [`tracks/12_lic`](tracks/12_lic/) |
| L0 Gradient Minimization | [`tracks/13_l0_gradient`](tracks/13_l0_gradient/) |
| Anamorphic | [`tracks/15_anamorphic`](tracks/15_anamorphic/) |
| Spectral | [`tracks/16_spectral`](tracks/16_spectral/) |
| Astigmatism | [`tracks/17_astigmatism`](tracks/17_astigmatism/) |
| Petzval | [`tracks/19_petzval`](tracks/19_petzval/) |
| StringArt | [`tracks/26_stringart`](tracks/26_stringart/) |
| Abstraction | [`tracks/27_abstraction`](tracks/27_abstraction/) |
| PowerBlur | [`tracks/28_powerblur`](tracks/28_powerblur/) |
| Stippling | [`tracks/29_stippling`](tracks/29_stippling/) |
| SketchLines | [`tracks/30_sketchlines`](tracks/30_sketchlines/) |
| CentroidBlur | [`tracks/31_centroidblur`](tracks/31_centroidblur/) |
| AoHue | [`tracks/32_aohue`](tracks/32_aohue/) |
| Sa_crosschroma | [`tracks/33_crosschroma`](tracks/33_crosschroma/) |
| Sa_displacedge | [`tracks/34_displaceedge`](tracks/34_displaceedge/) |
| Sa_voronize | [`tracks/35_voronize`](tracks/35_voronize/) |
| CoolBlur | [`tracks/36_coolblur`](tracks/36_coolblur/) |
| Sa_stepprint | [`tracks/37_stepprint`](tracks/37_stepprint/) |
| Sikiiti | [`tracks/38_sikiiti`](tracks/38_sikiiti/) |
| Sa_dither | [`tracks/40_dither`](tracks/40_dither/) |
| Sa_halftone | [`tracks/41_halftone`](tracks/41_halftone/) |
| Sa_stitch | [`tracks/43_stitch`](tracks/43_stitch/) |
| Sa_weave | [`tracks/44_weave`](tracks/44_weave/) |
| Sa_hexpixel | [`tracks/45_hexpixel`](tracks/45_hexpixel/) |
| Sa_toon 2 | [`tracks/48_toon`](tracks/48_toon/) |
| Sa_xdog | [`tracks/49_xdog`](tracks/49_xdog/) |
| Sa_repeat | [`tracks/65_repeat`](tracks/65_repeat/) |
| Sa_subdiv | [`tracks/66_subdiv`](tracks/66_subdiv/) |
| Sa_attractor | [`tracks/67_attractor`](tracks/67_attractor/) |
| Sa_trimesh | [`tracks/75_trimesh`](tracks/75_trimesh/) |
| Sa_fieldline | [`tracks/76_fieldline`](tracks/76_fieldline/) |
| CohDiffusion | [`tracks/82_coherence_diffusion`](tracks/82_coherence_diffusion/) |
| Sa_paint | [`tracks/84_paint`](tracks/84_paint/) |
| Sa_csinvert | [`tracks/85_csinvert`](tracks/85_csinvert/) |
| Fastsharp | [`tracks/86_fastsharp`](tracks/86_fastsharp/) |
| Anaflare | [`tracks/87_anaflare`](tracks/87_anaflare/) |
| SaHatchingYmm4 | [`tracks/88_hatching`](tracks/88_hatching/) |
| Sa_grain | [`tracks/90_grain`](tracks/90_grain/) |

## ビルド方法

必要なもの: Rust（stable）、.NET SDK 10、YMM4 本体
（参照用 DLL の取得元として）。

1. ネイティブ DLL をビルドします（Windows 上、または
   cargo-xwin でのクロスビルド）。

   ```
   cargo build --release -p color_kuwahara_ffi
   ```

   全プラグイン分は各 `tracks/<トラック>/crates/*_ffi` クレートを
   同様にビルドしてください。成果物は
   `target/x86_64-pc-windows-msvc/release/` に出ます。

2. C# プラグインをビルドします。`YMM4DirPath` に YMM4 の
   インストール先（末尾の `\` を含む）を指定します。

   ```
   dotnet build tracks/04_color_kuwahara/ymm4/ColorKuwaharaYmm4.csproj -c Release -p:YMM4DirPath="C:\path\to\YukkuriMovieMaker_v4_Lite\"
   ```

   ビルド後、`user/plugin/<プラグイン名>/` へ自動コピーされます
   （`-p:SkipYmm4Copy=true` で無効化できます）。

## 構成

- `tracks/<トラック>/ymm4/` — C# プラグイン本体
- `tracks/<トラック>/crates/*_ffi/` — Rust 側 C ABI ラッパー
- `tracks/<トラック>/crates/*_plugin/src/` — エフェクトコア
  （FFI クレートが `effect.rs` を取り込みます）
- `crates/` — 共有クレート（色空間、決定的数学、Kuwahara、
  GPU エンジンなど）

## ライセンス

MIT License（[LICENSE](LICENSE)）。
YMM4 本体の DLL は参照のみで、本リポジトリには含まれていません。
