# AoHue for YMM4（ネイティブ方式）

Track 32 AoHue（線画・輪郭が密な場所ほど、その場所の色の OKLab クロマを
持ち上げるイラスト的擬似 AO）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`aohue_ffi.dll`（`crates/aohue_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `AoHueEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Amount / Radius / Contrast / Output Mode / Invert Lines / Line Threshold / RGB Encoding） |
| `AoHueProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `AoHueYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/aohue_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 4 つ（Amount / Radius / Contrast / Line Threshold）は `Animation` で
キーフレーム対応。ポップアップ 2 つ（Output Mode / RGB Encoding）と
チェックボックス（Invert Lines）は YMM4 の慣例に従いキーフレーム対象外の
プロパティにし、ネイティブへはポップアップ値（1 始まり）と 0/1 で渡す。
色パラメーターは無いので、f64 スロットは AE パラメーターと 1 対 1 の 7 個。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p aohue_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/32_aohue/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/32_aohue/ymm4 -c Release
```

ビルド後、`AoHueYmm4.dll` と `aohue_ffi.dll` が
`$(YMM4DirPath)user\plugin\AoHueYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\AoHueYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「AoHue」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。
- 線検出と cavity はフレーム全体で決まる。AE 版はレイヤー全体を描いて
  切り出すが、こちらではアイテムのフレームが母集団になるため、アイテムが
  フレームの一部だけを占める場合は端の効きが AE と変わり得る。
  Radius は AE 版でもダウンスケールで拡縮されない（描画画素単位）ので、
  解像度による効きの差は無い。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\AoHueYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- YMM4 上での表示・動作確認は未実施（実機の YMM4 で確かめること）。
  実機での初確認事項：Output Mode ポップアップの表示名、Invert Lines の
  トグル表示、アイテムがフレーム全体でない場合のマスクの端の効き、
  透明部分を含む素材での見た目。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
