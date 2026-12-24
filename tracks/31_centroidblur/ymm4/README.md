# CentroidBlur for YMM4（ネイティブ方式）

Track 31 CentroidBlur（各画素のサンプリング位置を、その周辺の明るさの
重心へ引き寄せるワープ。画面の縁は固定され、引き寄せは小さな上限付き
ステップの反復で蓄積する）を YMM4（ゆっくりMovieMaker4）の映像エフェクト
として動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`centroidblur_ffi.dll`（`crates/centroidblur_ffi` の C ABI）をプロセス内で
直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も
.aex もワーカープロセスも使わない。構成は Track 16 Spectral / Track 49
XDoG の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `CentroidBlurEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Radius / Iterations / Strength / Edge Pin / Mix） |
| `CentroidBlurProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `CentroidBlurYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/centroidblur_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
ネイティブへは AE 版のパラメーター順にそのまま渡す（色・ポイントは
無いので展開なし、全 5 スロット）。Edge Pin と Mix は AE と同じ % 表記で
渡し、割合への変換はネイティブ側の境界変換が行う。Iterations は AE 版では
整数スライダーで、キーフレーム補間で端数を持つ値が来た場合はネイティブ側で
0 方向へ切り捨てられる。

## AE 版との仕様差

- **母集団（フレーム vs レイヤー）**: AE 版はレイヤー全体をレンダーして
  部分範囲を切り出す。YMM4 版はアイテムのフレーム全体を渡すため、
  重心場の計算対象はアイテムのフレームになる。同じ画素を
  渡せば出力は `effect::render` とビット単位で一致する。
- **ダウンスケール係数なし（失うものはない）**: AE 版でも Radius と
  歩幅上限はホストのダウンスケールで拡縮されない（レンダリング画素が定義）。
  YMM4 は常時フル解像度で処理するため、AE のフル解像度レンダーと
  一致する（AE の低解像度プレビューとは半径の相対的な効きが違う）。
- **隠れた色**: コアは straight な色を α で重み付けせずに読む（重心の
  重みは straight 色の輝度から作り、最終サンプルも straight RGB を引く）
  ため、AE 版では α=0 の画素の隠れた色が重心場へ効き、可視画素の
  サンプル先にも入りうる。premultiplied 経由では隠れた色が 0 になるため、
  完全透明な領域の近くでは重心場と変形が AE 版と食い違いうる
  （α>0 の画素は正確に復元される）。出力 α 自体は入力 α の素通し。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p centroidblur_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/31_centroidblur/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/31_centroidblur/ymm4 -c Release
```

ビルド後、`CentroidBlurYmm4.dll` と `centroidblur_ffi.dll` が
`$(YMM4DirPath)user\plugin\CentroidBlurYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\CentroidBlurYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「CentroidBlur」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\CentroidBlurYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Iterations の端数の切り捨て、透明領域の近くでの変形（隠れた色の
  扱い）、アイテムがフレーム全体でない場合の母集団の違いは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
