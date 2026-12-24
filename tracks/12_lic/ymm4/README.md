# Line Integral Convolution for YMM4（ネイティブ方式）

Track 12 Line Integral Convolution（レイヤー自身の輪郭の流れに沿ってノイズ
または画像を畳み込む LIC。R・G・B でカーネル長を変えるので筋に色のにじみが
出る）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`lic_ffi.dll`
（`crates/lic_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `LicEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Texture / Length R / Length G / Length B / Length Scale / Grain Size / Contrast / Flow Smoothing / Seed / Mix） |
| `LicProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `LicYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/lic_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ（Texture）は YMM4 の慣例に従いキーフレーム対象外の
`[EnumComboBox]` プロパティで、値は AE 版の 1 始まりと一致させる。
スカラー 9 つは `Animation` でキーフレーム対応。
ネイティブへは AE 版のパラメーター順にそのまま渡す（全 10 スロット）。

## AE 版との仕様差

- **母集団はアイテムのフレーム**: 流れ場は入力画像自身の輪郭から作られ、
  流線とノイズの升目は画像座標に固定される。AE 版はレイヤー全体が母集団で、
  部分レンダーでも全体レンダーと同じ画素を返す。YMM4 版はフレーム全体を
  渡すため、この ABI はフルフレーム専用で、出力は `effect::render` と
  ビット単位で一致する。アイテムがフレーム全体でない場合は、流れ場・
  ノイズの位相の原点が AE のレイヤー基準とは異なる。
- **ダウンスケール係数なし**: AE 版は長さ・粒・Flow Smoothing が
  ダウンスケール倍率（`ds`）で拡縮される。YMM4 は常時フル解像度で
  処理するため無倍率で効く。効きは AE のプレビュー（低解像度）とは
  違うが、AE のフル解像度レンダーとは一致する。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p lic_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/12_lic/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/12_lic/ymm4 -c Release
```

ビルド後、`LicYmm4.dll` と `lic_ffi.dll` が
`$(YMM4DirPath)user\plugin\LicYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\LicYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Line Integral Convolution」が出る。
  スカラーパラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  1080p・既定値で 1 フレーム約 2 秒（この VM での実測。流線の長さに比例）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\LicYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Texture ポップアップの表示名と、アイテムがフレーム全体でない
  場合の流れ・ノイズの位相は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
