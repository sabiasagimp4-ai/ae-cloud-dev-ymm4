# Sa_stitch for YMM4（ネイティブ方式）

Track 43 Sa_stitch（クロスステッチ刺繍化：画像をステッチのグリッドに分解し、
各セルを2本の斜め糸の「X」で描く。糸の色はセル中心のサンプル、糸が覆わない
場所は後ろの布が透ける）を YMM4（ゆっくりMovieMaker4）の映像エフェクトとして
動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`stitch_ffi.dll`（`crates/stitch_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG /
Track 63 PixelComp の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `StitchEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Stitch Size / Thread Thickness / Relief / Top Strand Lift / Fabric Color / Fabric Opacity / Amount） |
| `StitchProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `StitchYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/stitch_ffi/` | Rust 側。ABI の正典はそちらの README |

色（Fabric Color）は YMM4 の慣例に従いキーフレーム対象外のプロパティで、
R, G, B を 0〜1 に正規化してネイティブへ渡す。スカラー 6 つ
（Stitch Size / Thread Thickness / Relief / Top Strand Lift /
Fabric Opacity / Amount）は `Animation` でキーフレーム対応。

## AE 版との仕様差

- **ダウンスケール係数なし**: AE 版は Stitch Size がダウンスケール倍率
  （`ds`、x/y 平均）で拡縮されるが、YMM4 は常時フル解像度で処理するため
  無倍率で効く。ステッチのピッチは AE のプレビュー（低解像度）とは
  効きが違うが、AE のフル解像度レンダーとは一致する。
- **格子の位相**: AE 版はセル格子をレイヤー座標に固定し、SmartRender の
  部分チェックアウトでもフル描画と切り取りが一致する。YMM4 はフレーム
  全体を渡し、格子はアイテムのフレーム左上を原点とするため、模様は
  アイテムに付いて動く（AE でレイヤーをトリミングした状態とは位相が
  一致しない場合がある）。
- **部分描画なし**: この ABI はフルフレーム専用で、出力は
  `effect::render` とビット単位で一致する（FFI テストで担保）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stitch_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/43_stitch/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/43_stitch/ymm4 -c Release
```

ビルド後、`StitchYmm4.dll` と `stitch_ffi.dll` が
`$(YMM4DirPath)user\plugin\StitchYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\StitchYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_stitch」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  処理は画素ごとに定数時間なので、1080p でも軽い。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\StitchYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Fabric Color の `[ColorPicker]` の既定値 (240, 234, 220) の効きは
  実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
