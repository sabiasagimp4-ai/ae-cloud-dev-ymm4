# Sa_hexpixel for YMM4（ネイティブ方式）

Track 45 Sa_hexpixel（多角形モザイク：辺数でタイル形状が変わり、3=三角形・
4=正方形・6=六角形の厳密タイリング、それ以外は六角格子上に N 角形を
スタンプしたモザイク。各タイルはセルのサンプル点の色で一色に塗る）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`hexpixel_ffi.dll`
（`crates/hexpixel_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `HexpixelEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Cell Size / Sides / Amount） |
| `HexpixelProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `HexpixelYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/hexpixel_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。Sides は
AE 版と同じ整数スライダー（YMM4 側は F0 表示の Animation で持ち、
ネイティブ側で整数化する）。色・ポイントパラメーターは無いので、
ネイティブへは AE 版のパラメーター順そのままの 3 スロットで渡す。

## AE 版との仕様差

- **ダウンスケール係数なし**: AE 版は Cell Size がダウンスケール倍率
  （`ds`）で拡縮される。YMM4 は常時フル解像度で処理するため無倍率で
  効く。セルの大きさの効きは AE のプレビュー（低解像度）とは違うが、
  AE のフル解像度レンダーとは一致する。
- **格子の位相**: AE 版はセル格子をレイヤー座標に固定し、部分
  チェックアウトでもフル描画と一致させる。YMM4 はフレーム全体を
  渡すため、この ABI はフルフレーム専用で、格子はアイテムフレームの
  左上を原点とする（アイテムをトリミングした AE レイヤーとは位相が
  一致しない場合がある）。出力は `effect::render` とビット単位で
  一致する（premultiplied 空間での比較。hexpixel_ffi の README 参照）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p hexpixel_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/45_hexpixel/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/45_hexpixel/ymm4 -c Release
```

ビルド後、`HexpixelYmm4.dll` と `hexpixel_ffi.dll` が
`$(YMM4DirPath)user\plugin\HexpixelYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\HexpixelYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_hexpixel」が出る。全パラメーターがキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\HexpixelYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Sides の整数スライダーの効きと、アイテムがフレーム全体でない
  場合の格子の位相は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
