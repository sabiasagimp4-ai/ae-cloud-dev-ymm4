# Sa_stepprint for YMM4（ネイティブ方式）

Track 37 StepPrint（ステッププリンティング：コマ保持＋シャッター合成）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`stepprint_ffi.dll`
（`crates/stepprint_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral / Track 49 XDoG の
YMM4 版と同一パターンに、本トラック固有の時間方向の仕組み（窓入口＋
フレームキャッシュ）を加えたもの。表示名は元の YMM4 版エフェクト
Sa_stepprint と同じにした。

## 構成

| ファイル | 内容 |
|---|---|
| `StepPrintEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（スカラー 11 + ポップアップ 4） |
| `StepPrintProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してキャッシュへ記録、窓を組んでネイティブを呼び、結果を戻す。ステップグリッド計算（`StepGrid`）もここ |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `StepPrintYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/stepprint_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 11 個は `Animation` でキーフレーム対応。ポップアップ 4 つ
（Method / Blend Mode / Stack Order / Threshold Target）は YMM4 の慣例に
従いキーフレーム対象外の `[EnumComboBox]` プロパティで、値は AE 版の
ポップアップ値（1 始まり）のままネイティブへ渡す。ネイティブへは AE 版の
パラメーター順 + 追加のフレーム番号スロット（全 16 スロット）で渡し、
% → 割合などの変換はネイティブ側の境界変換が行う。

## 時間方向の仕組み（本トラック固有）

StepPrint の出力は「基準コマから Shutter Frames 枚分の窓」の合成なので、
1 フレーム入力では決まらない。AE 版は PreRender で入力レイヤーを窓の
各時刻にチェックアウトして正確に供給するが、YMM4 のプロセッサには
過去フレームを遡って取得する手段がない。そこで：

- プロセッサは Update を通過した**入力フレームを最大 64 枚キャッシュ**する
  （フレーム番号キー、寸法が変わったら全消去）。
- 窓の選択はコアの公開関数 `window_frames` の C# 移植（`StepGrid`）で
  AE 版とビット単位で同じに計算する（ジッターのハッシュは整数演算のみ）。
- 基準コマがキャッシュにあれば、窓入口
  （`onmk_stepprint_process_window`、本トラックの ABI 追加）を呼ぶ。
  キャッシュに無い過去フレームは「供給できなかったフレーム」として
  読み飛ばされる（AE のチェックアウト失敗と同じ意味論）。
- 基準コマ自体がキャッシュに無い場合（シーク直後など）は、単一フレーム
  入口のレガシー意味論に落とす：現在のフレームが基準コマなら単一窓として
  合成され、そうでなければ素通しになる（AE 版レガシー Render 経路と同じ）。

**正直な制限**：シーク直後や、アイテムの途中から再生を始めた直後は、
キャッシュが温まるまで窓が欠けた合成になる。連続再生・書き出しのように
フレームが順に流れる状況では常に正確（窓の最古フレームは最大でも
frame − 46 までしか遡らないため、容量 64 で全窓が揃う）。これは元の
YMM4 版 Sa_stepprint（内部リングバッファ方式）と同じ割り切りであり、
AE 版のステートレスな正確さとはここだけが違う。

## AE 版との仕様差

- **窓の供給方法**：上記のとおり。AE 版は多時刻チェックアウトで常に正確、
  YMM4 版はキャッシュ依存（シーク直後は劣化、連続再生では正確）。
- **母集団（フレーム vs レイヤー）**：AE 版はレイヤー全体が母集団。
  YMM4 版はアイテムのフレームが母集団で、窓のフレームもアイテムの
  フレーム列から取る。同じ窓フレーム列を渡せば出力は
  `effect::render_window` とビット単位で一致する（FFI テストで固定済み）。
- **ダウンスケール係数なし（失うものはない）**：StepPrint のパラメーターは
  AE 版でもダウンスケールで拡縮されない（Shake Position はレンダリング
  画素が定義）。YMM4 は常時フル解像度で処理する。
- **隠れた色**：コアは premultiplied 空間で合成するため α=0 の画素の
  隠れた色は合成に影響しない。ただし Threshold マスクだけは straight 色の
  輝度を見るため、α=0 画素のマスクは AE 版と変わりうる（premultiplied
  からは隠れた色が復元できないため）。α>0 の画素は正確。
- **シェイクの基準**：AE 版・YMM4 版とも合成後のフレーム自体を再サンプル
  する（レイヤー／アイテムを動かす原典の方式とは違う、AE 移植時の仕様）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p stepprint_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/37_stepprint/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/37_stepprint/ymm4 -c Release
```

ビルド後、`StepPrintYmm4.dll` と `stepprint_ffi.dll` が
`$(YMM4DirPath)user\plugin\StepPrintYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\StepPrintYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_stepprint」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
  入力フレームのキャッシュ（最大 64 枚）をプロセッサが保持する。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\StepPrintYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特に次は実機で初確認になる：
  - **シーク時の振る舞い**（キャッシュが冷えた状態からの合成の劣化と、
    連続再生で温まった後の正確さ）。
  - ポップアップ 4 つの表示名と、整数スライダー（Hold / Shutter /
    Phase / Seed）のキーフレーム補間値の切り捨ての効き。
  - アイテムがフレーム全体でない場合の窓・シェイクの見え方。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
