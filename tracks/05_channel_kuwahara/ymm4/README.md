# Channel Kuwahara for YMM4（ネイティブ方式）

Track 05 Channel Kuwahara（色空間の3チャンネル＝R・G・B / Y・Cb・Cr /
L・a・b をそれぞれ別のサイズで Kuwahara フィルターにかけて合成し直す
エフェクト）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かす
プラグイン。描画の実体は AE 版と同一の Rust 実装で、
`channel_kuwahara_ffi.dll`（`crates/channel_kuwahara_ffi` の C ABI）を
プロセス内で直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、
aexlo も .aex もワーカープロセスも使わない。構成は Track 16 Spectral /
Track 49 XDoG / Track 48 Toon の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `ChannelKuwaharaEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Color Space / Size 1 (R/Y/L) / Size 2 (G/Cb/a) / Size 3 (B/Cr/b) / Size Scale / Window / Sharpness / View） |
| `ChannelKuwaharaProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `ChannelKuwaharaYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/channel_kuwahara_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 3 つ（Color Space / Window / View）は YMM4 の慣例に従い
キーフレーム対象外のプロパティで、AE 版と同じ 1 始まりの値でネイティブへ
渡す。スカラー 5 つ（Size 1 / Size 2 / Size 3 / Size Scale / Sharpness）は
`Animation` でキーフレーム対応。整数パラメーター（Sharpness）は
`Animation` の値をそのままネイティブへ渡し、ネイティブ側で AE 境界と
同じく 0〜16 にクランプして整数化する。

## AE 版との仕様差

- **ダウンスケール係数（ds）**: AE 版ではサイズが `ds` で拡縮されるが、
  ABI に `ds` は無く、YMM4 では常時フル解像度（AE の ds=1 相当）で処理する。
  AE のプレビュー（ds>1）と比べると窓の大きさの効きが変わりうる。
- **位置依存性なし**: 窓は各画素中心で画像端はクランプされるため、
  格子の原点のような概念はない。アイテムの切り出しで見た目がずれる
  ことはない（AE 版の部分レンダリングでも余白を足せば全画面と一致する
  のと同じ性質）。
- **出力 α**: エフェクトは α を入力からそのまま保つ（レイヤーの形は
  変わらない）。ABI の premultiplied 変換でも α はそのまま通る。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p channel_kuwahara_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/05_channel_kuwahara/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/05_channel_kuwahara/ymm4 -c Release
```

ビルド後、`ChannelKuwaharaYmm4.dll` と `channel_kuwahara_ffi.dll` が
`$(YMM4DirPath)user\plugin\ChannelKuwaharaYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\ChannelKuwaharaYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Channel Kuwahara」が出る。スカラーパラメーターはキーフレーム対応。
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
  `YMM4DirPath` に指してビルドし、`user\plugin\ChannelKuwaharaYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 3 つ（Color Space / Window / View）の表示名と、
  整数スライダー（Sharpness）の丸めの効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
