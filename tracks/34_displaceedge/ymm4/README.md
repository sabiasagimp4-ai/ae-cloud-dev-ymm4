# Sa_displacedge for YMM4（ネイティブ方式）

Track 34 DisplaceEdge（輪郭を液体ガラスのように屈折させる：OKLab-L の Scharr
エッジ場を流れに変え、変位先を分光スイープで再サンプルし、稜線に虹色グリントを
乗せる。原典は作者自身の YMM4 エフェクト Sa_displacedge）を YMM4
（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。描画の実体は
AE 版と同一の Rust 実装で、`displaceedge_ffi.dll`（`crates/displaceedge_ffi` の
C ABI）をプロセス内で直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは
違い、aexlo も .aex もワーカープロセスも使わない。構成は Track 16 Spectral の
YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `DisplaceEdgeEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Detection Scale / Threshold / Contrast / Radius / Strength / Turbulence / Turbulence Detail / Swirl Size / Flow Speed / Dispersion / Dispersion Steps / Warp Red / Warp Blue / Warp Rotation / Iridescence / Light Angle / Seed / Phase / Output / Sampling Quality） |
| `DisplaceEdgeProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す。末尾の追加スロットにアイテム内フレーム番号を渡す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `DisplaceEdgeYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/displaceedge_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 18 つは `Animation` でキーフレーム対応。ポップアップ 2 つ
（Output / Sampling Quality）は YMM4 の慣例に従いキーフレーム対象外の
列挙型プロパティ（`[EnumComboBox]`）で、ネイティブへは AE 版の
ポップアップ値（1 始まり）を渡す。ネイティブへは AE 版のパラメーター順に
そのまま渡し（色・ポイントは無いので展開なし、全 20 スロット）、% 系は
AE と同じ % 表記で渡して割合への変換はネイティブ側の境界変換が行う。
整数スライダー（Threshold / Turbulence Detail / Dispersion Steps /
Seed / Phase）は AE 版では整数で、キーフレーム補間で端数を持つ値が
来た場合はネイティブ側で 0 方向へ切り捨てられる。

## AE 版との仕様差

- **時間（フレームスロット）**: コアの唯一の時間依存はフレーム番号で、
  `animTime = Frame × Flow Speed + Phase` と合成される（過去フレームの
  画素は読まない）。プロセッサはアイテム内フレーム番号を追加スロット
  （21 番目）として渡す。AE 版がレイヤー時刻から切り捨てで得る番号と
  同じ意味。Flow Speed が 0 のときフレーム番号は出力に影響しない。
- **母集団（フレーム vs レイヤー）**: AE 版はレイヤー全体をレンダーして
  部分範囲を切り出す。YMM4 版はアイテムのフレーム全体を渡すため、
  エッジ場の計算対象はアイテムのフレームになる。同じ画素を渡せば出力は
  `effect::render` とビット単位で一致する。
- **ダウンスケール係数なし（失うものはない）**: AE 版でも全ての距離は
  ホストのダウンスケールで拡縮されない（レンダリング画素が定義）。
  YMM4 は常時フル解像度で処理するため、AE のフル解像度レンダーと
  一致する（AE の低解像度プレビューとは効きが違う）。
- **隠れた色（差は生じない）**: コアはサンプリングを全て内部で
  premultiplied 化したフレームから行い、タップごとに
  `a > 0 ? c / a : 0` のガードで戻す。α=0 の画素の隠れた色は AE 版でも
  サンプリング前に α が掛かって消えるため、premultiplied 経由でも
  失うものはない。出力 α は Composite では中心画素の α の素通し、
  デバッグ表示（Flow Direction / Strength Mask）では 1 を書く
  （どちらも AE 版・原典のシェーダと同じ）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p displaceedge_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/34_displaceedge/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/34_displaceedge/ymm4 -c Release
```

ビルド後、`DisplaceEdgeYmm4.dll` と `displaceedge_ffi.dll` が
`$(YMM4DirPath)user\plugin\DisplaceEdgeYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\DisplaceEdgeYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_displacedge」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は GPU（wgpu / Vulkan）で行う。480×270 以下のフレーム、GPU が使えない環境、
  GPU がエラーを返したときは自動で CPU 計算になる（環境変数 `ONMK_NO_GPU` で常に CPU）。
  最初の 1 フレームだけは GPU の準備で 0.1〜0.4 秒ほどかかる。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\DisplaceEdgeYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップの表示名、整数スライダーの端数の切り捨て、
  フレーム番号でアニメーションが進むこと、アイテムがフレーム全体で
  ない場合の母集団の違いは実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
