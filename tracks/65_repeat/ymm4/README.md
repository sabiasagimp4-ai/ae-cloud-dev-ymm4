# Sa_repeat for YMM4（ネイティブ方式）

Track 65 Sa_repeat（レイヤーを Copies 回複製し、コピーごとにオフセット・
回転・スケールをアンカー中心に累積適用、不透明度を Start→End で
ランプさせるリピーター）を YMM4（ゆっくりMovieMaker4）の映像エフェクト
として動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`repeat_ffi.dll`（`crates/repeat_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `RepeatEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Copies / Offset X / Offset Y / Rotation / Scale / Anchor X / Anchor Y / Start Opacity / End Opacity / Stacking / Sampling） |
| `RepeatProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `RepeatYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/repeat_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 9 個が `Animation` でキーフレーム対応。ポップアップ 2 つ
（Stacking / Sampling）はキーフレーム対象外の enum プロパティ
（Sa_voronize の YMM4 版と同じ慣例）。
ネイティブへは AE 版のパラメーター順に渡し、Anchor は X, Y の
2 スロットに展開する（全 11 スロット）。

## AE 版との仕様差

- **Anchor の表現**: AE 版はレイヤー画素座標のポイント（既定はレイヤー中央、
  レイヤー外にも置ける）。YMM4 版は Track 16 Spectral の慣例に倣い、
  フレーム寸法に対する割合（%、0〜100）の 2 スカラーとし、プロセッサが
  フレーム画素座標へ変換して渡す。したがって中心はフレームの内側に限られ、
  座標の原点はアイテムフレームの左上になる（AE 版のレイヤー座標とは、
  アイテムがフレーム全体でない場合に原点が異なる）。
- **ダウンスケール係数なし**: AE 版は Offset X / Y がダウンスケール
  倍率（`ds`）で拡縮される。YMM4 は常時フル解像度で処理するため
  無倍率で効く。コピーの間隔の効きは AE のプレビュー（低解像度）とは
  違うが、AE のフル解像度レンダーとは一致する。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（レイヤー
  座標と辺ごとの非対称マージン）を持つ。あの非対称マージンは AE が
  入力範囲を要求するための仕組みで、描画の算術自体には参加しない。
  YMM4 はフレーム全体を渡すため、この ABI はフルフレーム専用で、
  出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。repeat_ffi の README 参照）。
- **既定値の見え方**: AE 版の既定値（Copies Behind・不透明度 100→100）は
  不透明な素材では copy 0 が全面を覆って恒等になるのが原典どおりの
  挙動で、YMM4 版でも同じ。コピーを目立たせるには Stacking を
  Copies In Front にするか、Start Opacity を下げる。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p repeat_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/65_repeat/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/65_repeat/ymm4 -c Release
```

ビルド後、`RepeatYmm4.dll` と `repeat_ffi.dll` が
`$(YMM4DirPath)user\plugin\RepeatYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\RepeatYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_repeat」が出る。スカラー 9 個がキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\RepeatYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Anchor X / Y の割合指定の効きと、アイテムがフレーム全体でない
  場合のコピー配置、Stacking / Sampling のコンボボックス表示は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
