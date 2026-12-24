# Sa_subdiv for YMM4（ネイティブ方式）

Track 66 Sa_subdiv（再帰四分木分割：詳細チャンネルの分散が大きいセルだけを
再帰的に4分割し、顔や文字は細かく、空は大きな一枚のまま残る階層モザイク）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`subdiv_ffi.dll`
（`crates/subdiv_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG /
Track 45 Hexpixel の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `SubdivEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Detail From / Threshold / Min Cell / Depth / Output / Border Width / Border Color / Gap / Amount） |
| `SubdivProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `SubdivYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/subdiv_ffi/` | Rust 側。ABI の正典はそちらの README |

ポップアップ 2 つ（Detail From / Output）と色（Border Color）は YMM4 の
慣例に従いキーフレーム対象外のプロパティで、色は R, G, B を 0〜1 に
正規化してネイティブへ渡す。スカラー 6 個は `Animation` でキーフレーム
対応。整数パラメーター（Min Cell / Depth）は `Animation` の値をそのまま
ネイティブへ渡し、ネイティブ側で整数化する。

## AE 版との仕様差

- **格子の位相**: AE 版はルート格子（Min Cell × 2^Depth の固定グリッド）を
  レイヤー座標に固定し、部分チェックアウトでもフル描画と一致させる。
  YMM4 版はアイテムのフレーム左上が原点になるため、模様はアイテムに付いて
  動く（AE でレイヤーをトリミングした状態とは位相が一致しない場合がある）。
- **ダウンスケール係数（ds）**: AE 版では Min Cell・Border Width・Gap が
  `ds` で拡縮されるが、ABI に `ds` は無く、YMM4 では常時フル解像度
  （AE の ds=1 相当）で処理する。Depth は個数なので AE でも拡縮されない。
  AE のプレビュー（ds>1）と比べるとセルの細かさや枠の太さの効きが変わりうる。
- **出力 α**: エフェクト自身が計算する（リーフの平均 α × Gap・枠の形状
  カバレッジ）。Gap > 0 や Wireframe では不透明な入力でも出力 α が
  1 未満になる（AE 版と同じ性質）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p subdiv_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/66_subdiv/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/66_subdiv/ymm4 -c Release
```

ビルド後、`SubdivYmm4.dll` と `subdiv_ffi.dll` が
`$(YMM4DirPath)user\plugin\SubdivYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\SubdivYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_subdiv」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\SubdivYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Border Color の `[ColorPicker]` の既定値（黒）の効き、ポップアップ
  2 つの表示名、整数スライダー（Min Cell / Depth）の丸めの効きは
  実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
