# Track 37 — StepPrint

ステッププリンティング（コマ保持＋シャッター合成）。自作プラグイン
Sa_stepprint（YMM4 / C#・Direct2D）の Rust 移植。『恋する惑星』的な
コマ落とし表現：タイムラインを Hold Frames 間隔のグリッドに量子化して
代表コマ（基準コマ）を保持し、その基準コマから Shutter Frames 枚分
さかのぼった窓を合成する。合成は Average（シャッター平均）、
Blend Modes（ブレンドモード重ね）、Absolute Difference（基準コマとの
絶対差分）の3方式。輝度しきい値マスク、コマごとの揺れ（シェイク）も
原典どおり備える。

## 原典との最大の違い：ステートレス化

原典はエフェクト内部に過去フレームのリングバッファを持ち、再生履歴に
依存して出力が変わる設計だった（シークすると絵が変わる）。本移植は
**ステートレス**に再設計した：PreRender で入力レイヤーを窓の各時刻に
チェックアウトし（キットの多時刻チェックアウト
`pre_render_with_margin_and_times` / `smart_render_region_with_frames`、
本トラックで新設）、その窓だけから合成する。出力はタイムライン時刻の
純粋関数になり、シーク・逆順レンダリング・分散レンダリングでも
常に同じ絵になる。これが本移植の核であり、単体テストで
「レンダリング順序・ワーカー数に依存しない」ことを性質として固定した。

## 仕様

| 項目 | 内容 |
|---|---|
| 表示名 / カテゴリ | StepPrint / ONMK |
| マッチ名 | `ONMK StepPrint` |
| 入力 | レイヤー全体（SmartFX、全体マージン）＋ 同一レイヤーの過去フレーム（多時刻チェックアウト） |
| ビット深度 | 8 / 16 / 32 bpc |
| アルファ | ストレート（合成内部はプリマルチプライ f32） |

## パラメータ（原典の登録順からスコープカット分を除く、全 15 個）

グループトピックは省略（リポジトリのフラットリスト規約）。

| # | 名前 | 型 | 範囲 | 既定値 |
|---|---|---|---|---|
| 1 | Hold Frames | int | 1–240（スライダ 1–24） | 3 |
| 2 | Shutter Frames | int | 1–48（スライダ 1–24） | 3 |
| 3 | Method | popup | Average / Blend Modes / Absolute Difference | Average |
| 4 | Blend Mode | popup | 下記15種 | Add |
| 5 | Stack Order | popup | Past on Top / Base on Top | Past on Top |
| 6 | Decay | float | 0–100 %（内部は割合） | 0 |
| 7 | Phase Offset | int | 0–239（スライダ 0–23） | 0 |
| 8 | Jitter | float | 0–100 %（内部は割合） | 0 |
| 9 | Seed | int | 有効 0–9999（スライダ 0–999） | 0 |
| 10 | Threshold | float | 0–100 %（内部は割合、0 = マスク無効） | 0 |
| 11 | Threshold Target | popup | Bright / Dark | Bright |
| 12 | Threshold Softness | float | 0–100 %（内部は割合） | 10 |
| 13 | Shake Position | float | 有効 0–10000 px（スライダ 0–100） | 0 |
| 14 | Shake Rotation | float | 0–360 ° | 0 |
| 15 | Shake Zoom | float | 有効 0–90 %（スライダ 0–20、内部は割合） | 0 |

Blend Mode の15種：Normal / Add / Subtract / Screen / Multiply /
Lighten / Darken / Difference / Color Dodge / Color Burn / Overlay /
Soft Light / Hard Light / Divide / Exclusion。原典の33種から、
閉形式で定義できるものだけに絞った（Add は D2D の Composite Plus
相当として成分ごと加算。「Linear Dodge (Add)」は原典でも Add と同一）。
Divide は原典のシェーダ（PsDivide）が調査ツリーに含まれず式を
確認できないため、本移植の定義として Cb / Cs（黒ソースは白）を
採用し、ここに明記する。

## スコープカット（AE モデル上移植できない原典機能）

1. **子エフェクト**（子エフェクト群＋掛け方＋「基準コマにも掛ける」）：
   AE のエフェクトは他のエフェクトを内包できないため削除。
2. **Motion Blur**（ピラミッド型 Lucas-Kanade オプティカルフロー、
   HLSL）：本体と同規模の別実装になるため削除（将来の別トラック候補）。
3. **Lightweight（8bit キャッシュ）**：原典のキャッシュ前提の
   最適化であり、ステートレス化で前提自体が消えたため削除。
4. **ブレンドモード 33 → 15 種**（上記）。
5. **揺れの適用先の変更**：原典はレイヤーの描画設定（DrawSettings）を
   変えるが、AE エフェクトはレイヤー変換を変更できないため、合成後の
   画像自体を同じ変換（中心基準の平行移動／回転／拡大縮小、バイリニア、
   範囲外は透明）でリサンプルする近似とした。

## パイプライン

1. **ステップグリッド**：基準コマ b は「グリッド開始 ≤ 現在フレーム」の
   最新のもの。開始 = `k * Hold − Phase`、Jitter 有効時はセルごとに
   決定的ハッシュ（原典の整数ハッシュをそのまま転写、[-1, 1)）で
   最大 ±(Hold−1)/2 コマずらす（丸めは原典 `Math.Round` 既定の
   ties-to-even）。
2. **窓**：b, b−1, … と Shutter 枚（レイヤー開始前は存在しない）。
   年齢 a の重みは (1 − Decay)^a、1/1024 未満の層は捨てる。
   ホストが返せなかったフレームは単に欠落として読み飛ばす
   （原典のシークミス時の振る舞いと同じ）。
3. **合成**（プリマルチプライ f32、層順固定でワーカー不変）：
   - Average：重み正規化した平均。マスク有効時は、その平均の上に
     各層の「マスク × 重み」付き寄与を Blend Mode でマージし、
     最後にクランプ（原典の CompositeGraph 出力の D2D Clamp、
     ストレートアルファモード相当）。
   - Blend Modes：Past on Top は基準コマの上に過去層を年齢順に、
     Base on Top は最古層から積んで最後に基準コマを不透明で重ねる。
     基準コマ以外はマスク × 重み付き。最後にクランプ。
   - Absolute Difference：各過去層と基準コマの Difference マージを
     マスク × 正規化重みで合計しクランプ。層が基準コマだけの場合は
     自分自身との Difference（クランプなし、原典どおり）。
   マスクは直色 RGB の Rec.709 輝度から作る（Bright: 立ち上がり
   `(L − (t − s)) / s`、Dark: `(1 − t + s − L) / s`、s は
   Softness の下限 1/512 クランプ）。
4. **揺れ**：基準コマのハッシュから平行移動／回転／ズームを決め、
   合成結果を逆写像でリサンプル（sin/cos は ae_detmath）。
5. 旧 Render パスは多時刻チェックアウトができないため、基準コマ
   そのもののフレームでは単一フレーム合成、それ以外は入力素通し
   （原典のシークミス相当）。本命は SmartRender。

## 検証

- 単体テスト 26 件（プレビュー経由で実行）：グリッド／ハッシュ、
  **ステートレス性（レンダリング順序・履歴・ワーカー数に依らない
  同一出力）**、時刻 0・最初の保持コマ以前、α 規約、HDR/NaN の
  有限性、重みカットオフ、マスク、ブレンド式のスポット値など。
- 参照実装との照合：C# から独立に転写した Python (numpy f64)
  オラクルと、合成シーケンス 12 フレーム × 9 ケース（全方式・
  両マスク方向・両スタック順・ジッター・揺れ）を比較し、
  最大 0.500 LSB / 平均 ≤ 0.21 LSB（8bit 量子化誤差の範囲内）。
- パリティ（`scripts/cloud/parity.py stepprint`）：**aexlo には
  時刻制御がないため、.aex は常に時刻 0 で描かれ、窓はフレーム 0
  1枚だけになる**。パリティで固定できるのは時刻 0 の振る舞い
  （既定値の同一性、単一層しきい値マージ、Motion の自己差分、
  決定的シェイク）のビット一致までで、.aex 内部の多時刻
  チェックアウト経路自体はパリティでは踏めない。時間方向の
  正しさはプレビューの `--seq` モード＋上記オラクル照合＋
  単体テストで担保する（この制約は parity TOML にも明記した）。

## YMM4 版

`crates/stepprint_ffi/`（C ABI cdylib）+ `ymm4/`（薄い C# プラグイン）で
YMM4 でも動く（Track 16 Spectral で確立した方式。詳細は
`ymm4/README.md` と `crates/stepprint_ffi/README.md`）。
表示名は原典の YMM4 版と同じ `Sa_stepprint`。

パラメーターは AE 順の f64 スロットで渡し、末尾にタイムラインの
フレーム番号のスロットを追加する（色・ポイントは無いので展開なし。
AE パラメーター 15 個に対してスロットは 16 個）：

| スロット | 名前 | 単位 | 既定値 |
| --- | --- | --- | --- |
| 0 | Hold Frames | フレーム（整数） | 3 |
| 1 | Shutter Frames | フレーム（整数） | 3 |
| 2 | Method | ポップアップ（1=Average） | 1 |
| 3 | Blend Mode | ポップアップ（2=Add） | 2 |
| 4 | Stack Order | ポップアップ（1=Past on Top） | 1 |
| 5 | Decay | % | 0 |
| 6 | Phase Offset | フレーム（整数） | 0 |
| 7 | Jitter | % | 0 |
| 8 | Seed | 整数 | 0 |
| 9 | Threshold | % | 0 |
| 10 | Threshold Target | ポップアップ（1=Bright） | 1 |
| 11 | Threshold Softness | % | 10 |
| 12 | Shake Position | px | 0 |
| 13 | Shake Rotation | 度 | 0 |
| 14 | Shake Zoom | % | 0 |
| 15 | Frame（追加スロット） | タイムラインフレーム番号 | 0 |

本トラックは時間方向のエフェクトなので、ロールアウト標準の
単一フレーム ABI だけでは足りず、**ABI 追加**を 1 つ入れた：

- **窓入口 `onmk_stepprint_process_window`**：呼び出し側が選択した窓
  （基準コマ＋ age 1〜23 の過去フレーム、NULL = 供給できなかった
  フレーム）を丸ごと受け取り、`render_window` をそのまま実行する。
  状態は持たない純粋関数のままで、窓の選択は AE 版 PreRender と
  同じく呼び出し側の仕事（コアの `window_frames` を使う）。
- **単一フレーム入口**は AE 版レガシー Render 経路の再現：フレームが
  基準コマなら単一窓として合成し、そうでなければ素通し。
- C# プロセッサは入力フレームを最大 64 枚キャッシュし、`window_frames`
  の C# 移植で窓を組む。キャッシュに無いフレームは読み飛ばされ、
  基準コマ自体が無ければ単一フレーム入口に落ちる。**シーク直後は
  窓が欠けた合成になり、連続再生・書き出しでは正確になる**——
  原典 Sa_stepprint（内部リングバッファ方式）と同じ割り切りで、
  AE 版のステートレスな正確さとはここだけが違う（詳細は
  `ymm4/README.md`）。

検証（この VM で実施）：

- FFI テスト 13 件＋コアの単体テスト 22 件が全パス
  （`cargo test --release -p stepprint_ffi`、警告 0）。
  パリティ TOML の全 7 ケース × test01/test02 × 両ストライドを
  時刻 0 の単一フレーム入口で `render_window` とビット一致。
  窓入口は合成シーケンスで、全窓あり／途中欠け／Shutter=1／
  3 方式／両スタック順／Decay の重み打ち切り／Threshold／
  位相・ジッター付きグリッド／シェイク（フレームスロット依存）を
  ビット一致で固定。BGRA8 恒等往復・float 経路との一致・
  α=1/2 の premultiplied 往復・素通し・既定値充填・エラーコードも同様。
- `cargo xwin build` で `stepprint_ffi.dll`（253,440 バイト）を生成し、
  エクスポート 4 つ（`onmk_abi_version` / `onmk_stepprint_param_count` /
  `onmk_stepprint_process` / `onmk_stepprint_process_window`）を確認。
- C# は YMM4Lite 4.57.0.1 に対して **警告 0 / エラー 0** でビルドでき、
  `StepPrintYmm4.dll` と `stepprint_ffi.dll` が
  `user\plugin\StepPrintYmm4\` へ配置されることを確認。

未確認：YMM4 本体での表示・動作確認は実機（ユーザーの Windows 機）で
しかできない。特にシーク時の振る舞い（キャッシュが冷えた状態からの
劣化と、連続再生で温まった後の正確さ）、ポップアップの表示名、
整数スライダーのキーフレーム補間の効きは実機で初確認になる。

<!-- speed:begin -->
## 速度（書き直し前と後）

1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、Intel Xeon 2.3 GHz（Linux の仮想マシン）の 4 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。出力は全パターンで旧版とバイト単位で同じ（BGRA8 と RGBA32F の計 7 入力で確認）。

| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |
|---|--:|--:|--:|--:|
| 既定値 | 16.83 | 1.50 | 0.95 | **17.63×** |
| Method=AbsDifference | 33.29 | 1.62 | 1.98 | **16.85×** |
| Blend=blend1 | 31.09 | 0.78 | 0.43 | **73.10×** |
| Blend=blend2 | 18.42 | 1.58 | 0.99 | **18.62×** |
| Blend=blend3 | 30.69 | 0.79 | 0.94 | **32.55×** |
| Blend=blend4 | 31.46 | 2.32 | 1.70 | **18.52×** |
| Blend=blend5 | 31.89 | 2.29 | 1.65 | **19.29×** |
| Blend=blend6 | 32.39 | 0.75 | 0.97 | **33.30×** |
| Blend=blend7 | 30.80 | 0.76 | 0.92 | **33.46×** |
| Blend=blend8 | 30.90 | 0.88 | 0.87 | **35.68×** |
| Blend=blend9 | 33.98 | 2.75 | 1.81 | **18.76×** |
| Blend=blend10 | 36.37 | 2.77 | 1.80 | **20.18×** |
| Blend=blend11 | 34.12 | 2.68 | 2.05 | **16.65×** |
| Blend=blend12 | 35.58 | 3.28 | 2.73 | **13.03×** |
| Blend=blend13 | 34.13 | 2.68 | 1.99 | **17.15×** |
| Blend=blend14 | 31.72 | 2.47 | 2.11 | **15.05×** |
| Blend=blend15 | 30.71 | 2.25 | 1.64 | **18.69×** |
| Blend,Stack=BaseOnTop | 18.38 | 1.59 | 0.95 | **19.26×** |
| Shutter=1 | 9.96 | 0.98 | 0.29 | **34.86×** |
| Shutter=12 | 57.31 | 3.17 | 3.56 | **16.11×** |
| Shutter=24 | 129.70 | 5.35 | 5.68 | **22.86×** |
| Shutter=12,BlendModes | 66.39 | 3.93 | 4.12 | **16.12×** |
| Shutter=12,AbsDifference | 115.91 | 3.95 | 2.19 | **52.98×** |
| Decay=50 | 15.30 | 1.33 | 1.32 | **11.60×** |
| Jitter=100 | 15.46 | 1.43 | 0.93 | **16.67×** |
| Threshold=50,Target=Bright | 28.44 | 3.58 | 3.16 | **8.99×** |
| Threshold=50,Target=Dark | 28.50 | 3.49 | 3.19 | **8.92×** |
| ShakePosition=20 | 34.71 | 6.05 | 4.16 | **8.35×** |
| ShakeRotation=10 | 37.38 | 11.70 | 3.98 | **9.40×** |
| ShakeZoom=10 | 33.04 | 5.88 | 3.82 | **8.64×** |
| Shake all,Shutter=12 | 81.27 | 13.33 | 6.01 | **13.51×** |
| Missing past,Shutter=12 | 28.03 | 1.93 | 1.28 | **21.84×** |
| In place | 8.38 | 1.51 | 0.34 | **24.68×** |
| In place,AbsDifference | 10.48 | 1.72 | 0.98 | **10.69×** |
| In place,Threshold=50 | 13.63 | 2.49 | 1.55 | **8.79×** |
| In place,Shake all | 29.40 | 10.82 | 3.89 | **7.56×** |
| In place,not held | 0.03 | 0.04 | 0.04 | **0.92×** |

「In place,not held」は対象外のフレームで何も計算しない場合（約 0.04 ms）。200 回ずつ測り直すと 1.00× で、差は計測の揺れです。
<!-- speed:end -->
