# CoolBlur for YMM4（ネイティブ方式）

Track 36 CoolBlur（スペクトル分散レンズブラー：R, G, B を3つの異なる半径で
ぼかすため、合焦面から外れた領域が実レンズのように色縁取りする。ハイライトは
ピボット冪ブースト、処理はリニアライト、YMM4 版由来の玉ボケ強調つき）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`coolblur_ffi.dll`
（`crates/coolblur_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49
XDoG の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `CoolBlurEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Focus Mode / Focus Center / Focus Width / Feather / Angle / Invert / Focus Distance / Focus Range / Depth Feather / Max Radius / Bokeh Edge / Highlight Boost / Highlight Threshold / Bokeh Emphasis / Dispersion / Anamorphic Ratio / Show Focus Map / Quality / Disperse Color 1〜3 / Edge Repeat / Linear Light） |
| `CoolBlurProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `CoolBlurYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/coolblur_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 15 個は `Animation` でキーフレーム対応。ポップアップ 2 つ
（Focus Mode / Quality）とチェックボックス 4 つ（Invert /
Show Focus Map / Edge Repeat / Linear Light）は `[EnumComboBox]` /
`[ToggleSlider]` の通常プロパティ、色 3 つ（Disperse Color 1〜3）は
`[ColorPicker]` の `Color` プロパティで、いずれもキーフレーム対象外
（Sa_voronize の YMM4 版と同じ慣例）。ネイティブへは AE 版の
パラメーター順に渡す（ポイントはフレーム画素座標の 2 スロット、色は
R, G, B の 3 スロットに展開、全 30 スロット）。

Focus Center は AE 版ではレイヤー画素座標のポイントだが、YMM4 では
Track 42 Swirl と同じ慣例でフレーム寸法に対する割合（%）の 2 スカラーに
分け、プロセッサがフレーム画素座標へ変換して渡す（既定 50 %, 50 % =
フレーム中央、AE 版のポイント既定と同じ）。

## AE 版との仕様差

- **Depth Layer は持たない**：AE 版の Depth Layer はレイヤーパラメーター
  （第 2 の画像）で、ネイティブ ABI には運ぶ手段がない。Focus Mode =
  Depth Map のときは、AE 版で Depth Layer 未設定のときと全く同じ描画に
  なる（深度なし＝全面シャープ。コアの設計済みフォールバックで、
  プラグインのレガシー Render 経路も同じ入口を使う）。Focus Distance /
  Focus Range / Depth Feather は AE と揃えて並べてあるが、このモード
  では使われない。
- **母集団（フレーム vs レイヤー）**：AE 版はレイヤー全体をレンダーして
  部分範囲を切り出す。YMM4 版はアイテムのフレーム全体を渡すため、
  フォーカスマップ・FFT の畳み込み・玉ボケ強調が参照する母集団は
  アイテムのフレームになる。同じ画素を渡せば出力は `effect::render` と
  ビット単位で一致する。
- **ダウンスケール係数なし**：AE 版は Focus Width / Feather /
  Max Radius を読み取り時にホストのダウンスケール比で拡縮する。
  YMM4 は常時フル解像度で処理するため、AE のフル解像度レンダー
  （ds = 1）と一致する（AE の低解像度プレビューとは距離系パラメーターの
  相対的な効きが違う）。Focus Center は AE でも拡縮されない。
- **Angle のスナップ**：AE は角度パラメーターを 16.16 固定小数点で
  保持するため、ネイティブ側でスロット値を同じグリッドへ寄せてから
  渡す（30.05° → 30.0500030517578125°。AE 版が読み戻す値そのもの）。
- **隠れた色**：コアは最初の段で入力を premultiplied 化し、全ての
  タップは被覆率込みの値だけを読む（premultiplied ネイティブ）。
  α=0 の画素の隠れた色は AE 版でも何にも寄与しないため、
  premultiplied 経由で隠れた色が 0 になることは見た目に影響しない。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p coolblur_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/36_coolblur/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/36_coolblur/ymm4 -c Release
```

ビルド後、`CoolBlurYmm4.dll` と `coolblur_ffi.dll` が
`$(YMM4DirPath)user\plugin\CoolBlurYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\CoolBlurYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「CoolBlur」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  大きな半径では FFT エンジンが支配的で、玉ボケ強調は全体にギャザーが
  掛かるため重い（AE 版 README の実行時間の目安を参照）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\CoolBlurYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に Focus Mode のポップアップ表示名、Focus Center の % 指定の
  効き、アイテムがフレーム全体でない場合の母集団の違い、
  Depth Map モードが全面シャープになることは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
