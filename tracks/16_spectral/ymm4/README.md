# Spectral for YMM4（ネイティブ方式の PoC）

Track 16 Spectral を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かす
プラグイン。描画の実体は AE 版と同一の Rust 実装で、`spectral_ffi.dll`
（`crates/spectral_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。

## 構成

| ファイル | 内容 |
|---|---|
| `SpectralEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Dispersion / Center X / Center Y） |
| `SpectralProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SpectralYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/spectral_ffi/` | Rust 側。ABI の正典はそちらの README |

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p spectral_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/16_spectral/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/16_spectral/ymm4 -c Release
```

ビルド後、`SpectralYmm4.dll` と `spectral_ffi.dll` が
`$(YMM4DirPath)user\plugin\SpectralYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SpectralYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Spectral」が出る。パラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  1920×1080 の描画は AE 版の実測で約 1 秒/フレーム（ネイティブ）なので、
  プレビューの追随性は素材と PC に依存する。PoC の割り切り。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-26、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドした。本体アセンブリは NuGet には無く本体 zip に
  のみ同梱される。また、この VM ではプロキシ経由の NuGet 復元が極端に遅いため、
  参照パック（Microsoft.NETCore.App.Ref / Microsoft.WindowsDesktop.App.Ref
  10.0.15 / Microsoft.Windows.SDK.NET.Ref 10.0.19041.57）はローカルソースから
  復元した（Windows 機では通常の nuget.org 復元でよい）。
  コンパイルには次の2点の修正が必要だった：`SpectralProcessor.cs` への
  `using YukkuriMovieMaker.Commons;` 追加（`IGraphicsDevicesAndContext` の名前空間）と、
  `AlphaMode` の `Vortice.DCommon.AlphaMode` への修飾（DXGI 側と曖昧だった）。
  CS0012 等が出たら、公式ドキュメントの通り不足アセンブリを YMM4 フォルダから
  参照に追加する。
- YMM4 上での表示・動作確認は未実施（実機の YMM4 で確かめること）。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
