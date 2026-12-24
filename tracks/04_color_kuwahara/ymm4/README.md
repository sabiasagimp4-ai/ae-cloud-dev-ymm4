# Color Kuwahara for YMM4（ネイティブ方式）

Track 04 Color Kuwahara（色ごとにサイズが違う Kuwahara フィルター：各画素の
色相で窓サイズを決め、窓の平均と分散からペイント調に平滑化する）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`color_kuwahara_ffi.dll`
（`crates/color_kuwahara_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG /
Track 48 Toon の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `ColorKuwaharaEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Size Scale / Red / Yellow / Green / Cyan / Blue / Magenta / Gray (No Color) / Color Threshold / Size Smoothing / Sharpness / View / Window） |
| `ColorKuwaharaProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `ColorKuwaharaYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/color_kuwahara_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 2 つ（View / Window）は YMM4 の慣例に従いキーフレーム対象外の
プロパティで、値は AE 版のポップアップ値（1 始まり）をそのままネイティブへ渡す。
スカラー 11 個は `Animation` でキーフレーム対応。整数パラメーター（Sharpness）は
`Animation` の値をそのままネイティブへ渡し、ネイティブ側で整数化する。
Color Threshold の既定値は AE と同じ 15（%）で、ネイティブ側の既定スロット
（15.000000953674316）と同じコア値 0.15f32 に変換される（ffi の README 参照）。

## AE 版との仕様差

- **ダウンスケール係数（ds）**: AE 版ではサイズと Size Smoothing が `ds` で
  拡縮されるが、ABI に `ds` は無く、YMM4 では常時フル解像度（AE の ds=1 相当）
  で処理する。AE のプレビュー（ds>1）と比べるとサイズの効きが変わりうる。
- **窓の届く範囲**: 窓はフレームの内側だけで計算され、外側の色は作られない。
  AE ではレイヤーの一部を描くとき余白つきで入力をもらうためレイヤー全体と
  一致するが、YMM4 ではアイテムのフレーム端がそのまま窓の端になる
  （AE でレイヤー端に接している画素と同じ扱い）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p color_kuwahara_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/04_color_kuwahara/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/04_color_kuwahara/ymm4 -c Release
```

ビルド後、`ColorKuwaharaYmm4.dll` と `color_kuwahara_ffi.dll` が
`$(YMM4DirPath)user\plugin\ColorKuwaharaYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\ColorKuwaharaYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Color Kuwahara」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 縦横比（−100〜100 %、既定 0）は YMM4 版だけのパラメーター。＋で横長、−で縦長。
- GPU 版と CPU 版の差はほぼ 1 段階以内。Anisotropic の大きいサイズだけは、完全に平らで
  向きの決まらない場所で差が出る（CPU 版は丸め誤差から向きを決め、GPU 版は「向きなし」とする）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\ColorKuwaharaYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 2 つ（View / Window）の表示名、整数スライダー
  （Sharpness）と F0 表示（Size Smoothing）の丸めの効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
