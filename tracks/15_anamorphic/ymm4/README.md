# Anamorphic for YMM4（ネイティブ方式）

Track 15 Anamorphic（アナモルフィックレンズのストリークと縦長ボケグロー）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`anamorphic_ffi.dll`
（`crates/anamorphic_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `AnamorphicEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Threshold / Streak Intensity / Streak Length / Bokeh Intensity / Bokeh Aspect） |
| `AnamorphicProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `AnamorphicYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/anamorphic_ffi/` | Rust 側。ABI の正典はそちらの README |

全パラメーターがスカラー（`Animation`）でキーフレーム対応。
色・ポイントのパラメーターは無い。ネイティブへは AE 版のパラメーター順に
そのまま渡す（全 5 スロット、展開なし）。

## AE 版との仕様差

- **母集団はアイテムのフレーム**: ストリークはフレーム端まで届くため、AE 版は
  レイヤー全体を描いて要求範囲を切り出す。この ABI はフルフレーム専用なので、
  YMM4 ではアイテムのフレーム全体が母集団になる。アイテムがフレーム全体を
  占める場合は AE のフルレンダーとビット単位で一致するが、アイテムの外側の
  明部はストリークを引かない（AE ではレイヤー外周の明部も寄与しうる）。
- **ダウンスケール係数なし（AE 側にも無い）**: σ は AE でも描画画素そのままで、
  宿主の縮小率では拡縮されない。したがって倍率による効きの差はない。
  ただし解像度が変われば同じ σ でも相対的な長さは変わる（AE でレイヤー寸法が
  変わる場合と同じ）。
- **透明画素の隠れた色**: コアのブライトパスは透明画素の色も輝度として読むが、
  premultiplied の入力からは α=0 の画素の色は復元できないため、その画素は
  ストリークを引かない。可視画素については影響しない。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p anamorphic_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/15_anamorphic/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/15_anamorphic/ymm4 -c Release
```

ビルド後、`AnamorphicYmm4.dll` と `anamorphic_ffi.dll` が
`$(YMM4DirPath)user\plugin\AnamorphicYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\AnamorphicYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Anamorphic」が出る。全パラメーターがキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\AnamorphicYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Bokeh Aspect の小さい値での縦線化と、アイテムがフレーム全体でない
  場合のストリークの届き方は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
