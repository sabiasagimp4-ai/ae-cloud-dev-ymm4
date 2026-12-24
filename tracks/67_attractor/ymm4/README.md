# Sa_attractor for YMM4（ネイティブ方式）

Track 67 Sa_attractor（ストレンジ・アトラクター — De Jong / Clifford /
Svensson / Fractal Dream — を有界な流れ場として読み、絵をその折り目と
盆地に沿って引きずる）を YMM4（ゆっくりMovieMaker4）の映像エフェクト
として動かすプラグイン。描画の実体は AE 版と同一の Rust 実装で、
`attractor_ffi.dll`（`crates/attractor_ffi` の C ABI）をプロセス内で
直接呼ぶ。.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も
.aex も ワーカー プロセスも使わない。構成は Track 16 Spectral /
Track 49 XDoG の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `AttractorEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Attractor / A / B / C / D / Center X / Center Y / Scale / Rotate Flow / Steps / Step Size / Modulate By / Modulation / Output / Amount） |
| `AttractorProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `AttractorYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/attractor_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラーは全て `Animation` でキーフレーム対応。ポップアップ 3 つ
（Attractor / Modulate By / Output）は慣例どおりキーフレーム対象外の
enum プロパティで、値は AE 版の 1 始まりの値をそのまま渡す。
ネイティブへは AE 版のパラメーター順に渡し、Center は X, Y の
2 スロットに展開する（全 15 スロット）。

## AE 版との仕様差

- **Center の表現**: AE 版はレイヤー画素座標のポイント（既定はレイヤー中央、
  レイヤー外にも置ける）。YMM4 版は Track 16 Spectral の慣例に倣い、
  フレーム寸法に対する割合（%、0〜100）の 2 スカラーとし、プロセッサが
  フレーム画素座標へ変換して渡す。したがって中心はフレームの内側に限られ、
  座標の原点はアイテムフレームの左上になる（AE 版のレイヤー座標とは、
  アイテムがフレーム全体でない場合に原点が異なる）。
- **ダウンスケール係数なし**: AE 版は Scale と Step Size がダウンスケール
  倍率（`ds`、両軸の平均）で拡縮される。YMM4 は常時フル解像度で処理する
  ため無倍率で効く。場の大きさの効きは AE のプレビュー（低解像度）とは
  違うが、AE のフル解像度レンダーとは一致する。Steps は個数なので
  AE でも拡縮されない。
- **部分描画なし**: AE 版は SmartRender の部分チェックアウト（レイヤー
  座標と到達余白＝Steps × Step Size）を持つ。YMM4 はフレーム全体を渡す
  ため、この ABI はフルフレーム専用で、出力は `effect::render` と
  ビット単位で一致する（premultiplied 空間での比較。attractor_ffi の
  README 参照）。
- **C の既定値**: AE の float スライダ既定値は f32 の `dephault` を経由
  するため、C = −1.2 は AE ホストでは −1.2000000476837158 として届く。
  YMM4 版も C の既定値をその値に合わせ、未操作時の描画が AE 版
  （未操作）とビット単位で一致するようにしてある。ユーザーが値を
  触れば、その値は f64 のまま正確に渡る（AE の明示設定と同じ）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p attractor_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/67_attractor/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/67_attractor/ymm4 -c Release
```

ビルド後、`AttractorYmm4.dll` と `attractor_ffi.dll` が
`$(YMM4DirPath)user\plugin\AttractorYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\AttractorYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_attractor」が出る。スカラーは全てキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
  既定値でも歩行の積分が重い部類で、Steps / Step Size を上げるほど
  1 フレームの時間が伸びる（AE 版ネイティブプレビューで 1170×658 が
  既定値で約 2 秒、この VM 計測）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\AttractorYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  特にポップアップ 3 つの表示名、Center X / Y の割合指定の効き、
  アイテムがフレーム全体でない場合の中心位置、C の既定値表示
  （−1.200 と表示される想定）は実機で初確認になる。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
