# Sa_inshou for YMM4（ネイティブ方式）

Track 08 Sa_inshou（筆触分割：色をパレットで混ぜずに短い筆の跡を並べて置き、
見る人の目の中で色が混ざるようにする）を YMM4（ゆっくりMovieMaker4）の
映像エフェクトとして動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`sa_inshou_ffi.dll`（`crates/sa_inshou_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `InshouEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（筆の大きさ / 筆の長さ / 密度 / 細部 / 輪郭に沿う / 角度 / 角度のばらつき / 色の分割 / 明るさのばらつき / シード / 時間でシードを変える / 保持フレーム数 / ミックス / 色の平坦化 / 筆の質感） |
| `InshouProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す。アイテム内フレームを追加スロットで渡す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `InshouYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/sa_inshou_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 13 個は `Animation` でキーフレーム対応。「時間でシードを変える」は
`[ToggleSlider]` の bool（キーフレーム対象外）で、ネイティブへは 0/1 で渡す。

## AE 版との仕様差

- **筆の格子の位相**: AE 版は格子をレイヤー座標に固定し、部分チェックアウトでも
  フル描画と一致させる。YMM4 版はアイテムのフレーム左上が原点になるため、
  模様はアイテムに付いて動く（AE でレイヤーをトリミングした状態とは位相が
  一致しない場合がある）。
- **ダウンスケール係数（ds）**: AE 版では筆の形状が `ds` で拡縮されるが、
  ABI に `ds` は無く、YMM4 では常時フル解像度（AE の ds=1 相当）で処理する。
- **角度の量子化**: AE は角度を 16.16 固定小数点で保持するため、ネイティブ側でも
  同じグリッドに丸めてから使う（AE 版・プレビューと同じ値に落ちる）。
- **時間**: 「時間でシードを変える」がオンのとき、アイテム内フレームを
  保持フレーム数で割った商で再シードする。過去フレームは読まない（AE 版と同じ）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p sa_inshou_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/08_sa_inshou/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/08_sa_inshou/ymm4 -c Release
```

ビルド後、`InshouYmm4.dll` と `sa_inshou_ffi.dll` が
`$(YMM4DirPath)user\plugin\InshouYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\InshouYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_inshou」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\InshouYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に「時間でシードを変える」トグルの表示とフレームごとの再シードの効き、
  角度スライダーの丸めの効きは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
