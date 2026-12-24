# Sa_voronize for YMM4（ネイティブ方式）

Track 35 Voronize（ボロノイセルモザイク：各セルはサイト位置でサンプルした色で
塗られ、サイト配置はジッタ付き一様グリッド、または輝度／彩度／色相／エッジの
密度マップに従う適応散布。輪郭は二等分線への真の距離で描き、完成フレーム全体に
Corner Smooth を掛けて階段を消す。自作 AE プラグイン Sa_voronize の Rust 移植）を
YMM4（ゆっくりMovieMaker4）の映像エフェクトとして動かすプラグイン。
描画の実体は AE 版と同一の Rust 実装で、`voronize_ffi.dll`
（`crates/voronize_ffi` の C ABI）をプロセス内で直接呼ぶ。
.aex をホスティングする方式（aex_ymm4）とは違い、aexlo も .aex も
ワーカープロセスも使わない。構成は Track 16 Spectral の YMM4 版と同一パターン。

## 構成

| ファイル | 内容 |
|---|---|
| `VoronizeEffect.cs` | 設定クラス。パラメーターは AE 版と同じ名前・範囲・既定値（Cell Size / Independent Width/Height / Cell Width / Cell Height / Jitter / Seed / Sample Mode / Density Mode / Invert Map / Map Black Point / Map White Point / Map Gamma / Density Strength / Min Density / Edge Detect Gain / Show Outline / Edge Width / Edge Color / Edge Opacity / Hard Edge / Output Mode / Amount / Corner Smooth / Crop to Source Bounds） |
| `VoronizeProcessor.cs` | `IVideoEffectProcessor`。入力を B8G8R8A8_UNorm (premultiplied) ビットマップへ固定し、Map してネイティブを呼び、結果を戻す |
| `NativeMethods.cs` | P/Invoke 宣言 + プラグインフォルダから DLL を解決するリゾルバ |
| `VoronizeYmm4.csproj` | net10.0-windows10.0.19041.0 / UseWPF。YMM4 本体 DLL は参照のみ（Private=false） |
| `../crates/voronize_ffi/` | Rust 側。ABI の正典はそちらの README |

スカラー 15 個は `Animation` でキーフレーム対応（Seed は AE 版と同じ整数
スライダーで、YMM4 側は F0 表示の Animation で持ち、ネイティブ側で整数化する）。
ポップアップ 3 つ（Sample Mode / Density Mode / Output Mode）とチェックボックス
5 つ（Independent Width/Height / Invert Map / Show Outline / Hard Edge /
Crop to Source Bounds）はキーフレーム対象外のプロパティにし、ネイティブへは
ポップアップ値（1 始まり）と 0/1 で渡す。色（Edge Color）は `[ColorPicker]` の
`Color` プロパティで、ネイティブへは R, G, B を 0〜1 に正規化して渡す。
AE 版の Map Layer はレイヤー参照のためスロットが無く、ネイティブへは
AE 版のパラメーター順のまま 26 スロットで渡す。

## AE 版との仕様差

- **Map Layer が無い**: 密度マップは常にフレーム自身になる。これは AE 版で
  Map Layer を未設定にしたときの挙動そのもの（AE 版のレガシー Render 経路も
  同じフォールバック）。別レイヤーをマップに使う見た目は表現できない。
- **ダウンスケール係数なし**: AE 版は Cell Size / Cell Width / Cell Height /
  Edge Width がダウンスケール倍率（`ds`）で拡縮される。YMM4 は常時
  フル解像度で処理するため無倍率で効く。セルの効きは AE のプレビュー
  （低解像度）とは違うが、AE のフル解像度レンダーとは一致する。
- **格子のアンカーと母集団**: 格子はフレーム中心にアンカーされ、密度解析の
  自動ストレッチ・散布・Corner Smooth はフレーム全体で決まる。AE 版は
  レイヤー全体が母集団だが、こちらではアイテムのフレームが母集団になるため、
  アイテムがフレーム全体でない場合はセルの位相と密度の効きが AE と
  変わり得る。出力は `effect::render` とビット単位で一致する
  （premultiplied 空間での比較。voronize_ffi の README 参照）。
- Crop to Source Bounds は AE 版でも全体レイヤーモデルでは no-op で、
  こちらでも値だけ受け取り何もしない（互換のための項目）。

## ビルド（Windows / YMM4 インストール済み環境）

```powershell
# リポジトリ直下でネイティブ DLL を作る
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p voronize_ffi

# YMM4 の場所が既定 (D:\YukkuriMovieMaker_v4_Lite\) と違う場合
dotnet build tracks/35_voronize/ymm4 -c Release -p:YMM4DirPath=C:\path\to\YukkuriMovieMaker_v4_Lite\
# 既定の場所ならそのまま
dotnet build tracks/35_voronize/ymm4 -c Release
```

ビルド後、`VoronizeYmm4.dll` と `voronize_ffi.dll` が
`$(YMM4DirPath)user\plugin\VoronizeYmm4\` へ自動でコピーされる
（コピーしないとき: `-p:SkipYmm4Copy=true`）。YMM4 起動中は DLL が
使用中になるため、閉じてからビルドすること。

手作業で入れる場合は、この2ファイルを `YMM4\user\plugin\VoronizeYmm4\`
フォルダへ置けばよい。配布時はフォルダを zip して `.ymme` にリネームする。

## 動作

- エフェクト一覧の「加工」に「Sa_voronize」が出る。スカラーパラメーターはキーフレーム対応。
- 計算は CPU で行う（全コアを使う）。
- 入力の絵とパラメーターが前のフレームと同じなら、前の結果をそのまま使う（再計算しない）。
- DLL が無い・ABI 版が違う・ネイティブがエラーを返した場合は素通し
  （入力をそのまま表示）になり、YMM4 本体は落ちない。

## 未確認（実機の YMM4 で確かめること）

- C# の実コンパイルは開発 VM（Linux）で確認済み（2026-11-27、警告 0 / エラー 0）。
  .NET SDK 10.0.404 + 公式 YMM4Lite 4.57.0.1 の本体アセンブリを
  `YMM4DirPath` に指してビルドし、`user\plugin\VoronizeYmm4\` への配置まで確認した。
  この VM ではプロキシ経由の NuGet 復元が止まるため、参照パックは
  ローカルソース（`~/workspace/nuget_local/`）から復元した
  （Windows 機では通常の nuget.org 復元でよい）。
- **YMM4 上での表示・動作確認は未実施**（実機の YMM4 で確かめること）。
  実機での初確認事項：ポップアップ 3 つの表示名、チェックボックスの
  トグル表示、Edge Color のカラーピッカー、Seed の整数スライダーの効き、
  アイテムがフレーム全体でない場合のセルの位相と密度の効き、
  透明部分を含む素材での見た目（フレーム外サイトの透明サンプルを含む）。
- 32 bpc（float）経路：ABI 側は実装済みだが、このプロセッサは 8 bpc 固定。
  YMM4 の float ビットマップで受け渡す場合は Processor の形式分岐を追加する。
