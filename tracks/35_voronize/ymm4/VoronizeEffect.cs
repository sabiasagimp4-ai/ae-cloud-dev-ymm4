using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace VoronizeYmm4;

/// <summary>サンプリング方式。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum VoronizeSampleMode
{
    [Display(Name = "Center")] Center = 1,
    [Display(Name = "Approx Average")] ApproxAverage = 2,
}

/// <summary>密度マップの元になる量。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum VoronizeDensityMode
{
    [Display(Name = "Uniform")] Uniform = 1,
    [Display(Name = "Luminance")] Luminance = 2,
    [Display(Name = "Saturation")] Saturation = 3,
    [Display(Name = "Hue")] Hue = 4,
    [Display(Name = "Edge Detect")] EdgeDetect = 5,
}

/// <summary>出力の種類。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum VoronizeOutputMode
{
    [Display(Name = "Image")] Image = 1,
    [Display(Name = "Borders")] Borders = 2,
    [Display(Name = "Distance")] Distance = 3,
    [Display(Name = "Seeds")] Seeds = 4,
}

/// <summary>
/// Track 35 Voronize（ボロノイセルモザイク：サイト配置はジッタ付き一様グリッド、
/// または輝度／彩度／色相／エッジの密度マップに従う適応散布。輪郭は二等分線への
/// 真の距離、仕上げにフレーム全体の Corner Smooth）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（voronize_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（voronize_plugin の lib.rs）と一致させる。
/// AE 版の Map Layer（参照レイヤー）はこの ABI には無いため、密度マップは常に
/// フレーム自身になる（AE 版で Map Layer 未設定のときと同じ挙動）。
/// ポップアップ・チェックボックス・色は YMM4 の慣例に従いキーフレーム対象外の
/// プロパティにする。格子はフレーム中心にアンカーされ、密度解析・散布・
/// Corner Smooth はフレーム全体が母集団になる（voronize_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_voronize", ["加工"], ["voronize", "ボロノイ", "Voronoi", "モザイク", "セル", "ONMK"], isAviUtlSupported: false)]
public sealed class VoronizeEffect : VideoEffectBase
{
    const string Group = "Sa_voronize";

    public override string Label => "Sa_voronize";

    [Display(GroupName = Group, Name = "Cell Size", Description = "セルの一辺 px（Independent Width/Height が off のとき）。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 0)]
    [AnimationSlider("F1", "px", 1, 120)]
    public Animation CellSize { get; } = new(24, 1, 2000);

    [Display(GroupName = Group, Name = "Independent Width/Height", Description = "セルの幅と高さを別々に指定する（メトリック経路に切り替わる）", Order = 1)]
    [ToggleSlider]
    public bool IndependentSize { get => independentSize; set => Set(ref independentSize, value); }
    bool independentSize = false;

    [Display(GroupName = Group, Name = "Cell Width", Description = "セルの幅 px（Independent Width/Height が on のとき）", Order = 2)]
    [AnimationSlider("F1", "px", 1, 120)]
    public Animation CellWidth { get; } = new(24, 1, 2000);

    [Display(GroupName = Group, Name = "Cell Height", Description = "セルの高さ px（Independent Width/Height が on のとき）", Order = 3)]
    [AnimationSlider("F1", "px", 1, 120)]
    public Animation CellHeight { get; } = new(24, 1, 2000);

    [Display(GroupName = Group, Name = "Jitter", Description = "サイト位置のばらつき。100% でセル内の ±0.5 セルまで（固定近傍探索が正確な上限）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Jitter { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Seed", Description = "サイト配置のハッシュ種。AE 版と同じ整数スライダー（ネイティブ側で整数化する）", Order = 5)]
    [AnimationSlider("F0", "", 0, 10000)]
    public Animation Seed { get; } = new(1, 0, 10000);

    [Display(GroupName = Group, Name = "Sample Mode", Description = "セルの色の取り方。Center はサイト位置の1点、Approx Average はアルファ重み付き9タップ近似平均", Order = 6)]
    [EnumComboBox]
    public VoronizeSampleMode SampleMode { get => sampleMode; set => Set(ref sampleMode, value); }
    VoronizeSampleMode sampleMode = VoronizeSampleMode.Center;

    [Display(GroupName = Group, Name = "Density Mode", Description = "サイト密度を決める量。Uniform 以外はフレーム自身を密度マップとして解析する", Order = 7)]
    [EnumComboBox]
    public VoronizeDensityMode DensityMode { get => densityMode; set => Set(ref densityMode, value); }
    VoronizeDensityMode densityMode = VoronizeDensityMode.Uniform;

    [Display(GroupName = Group, Name = "Invert Map", Description = "密度マップを反転する", Order = 8)]
    [ToggleSlider]
    public bool InvertMap { get => invertMap; set => Set(ref invertMap, value); }
    bool invertMap = false;

    [Display(GroupName = Group, Name = "Map Black Point", Description = "密度マップの Levels 黒点（自動ストレッチの後段）", Order = 9)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation MapBlackPoint { get; } = new(0, 0, 400);

    [Display(GroupName = Group, Name = "Map White Point", Description = "密度マップの Levels 白点（自動ストレッチの後段）", Order = 10)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation MapWhitePoint { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Map Gamma", Description = "密度マップの Levels ガンマ", Order = 11)]
    [AnimationSlider("F2", "", 0.1, 9.99)]
    public Animation MapGamma { get; } = new(1, 0.1, 9.99);

    [Display(GroupName = Group, Name = "Density Strength", Description = "密度マップの効き。0 ではマップを無視して一様配置になる", Order = 12)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation DensityStrength { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Min Density", Description = "マップ値 0 の場所でのサイト生存確率の下限", Order = 13)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation MinDensity { get; } = new(10, 0, 100);

    [Display(GroupName = Group, Name = "Edge Detect Gain", Description = "Density Mode = Edge Detect の勾配ゲイン", Order = 14)]
    [AnimationSlider("F1", "", 0, 40)]
    public Animation EdgeDetectGain { get; } = new(10, 0, 200);

    [Display(GroupName = Group, Name = "Show Outline", Description = "セル境界の輪郭線を描く（Edge Width が 0 より大きいとき）", Order = 15)]
    [ToggleSlider]
    public bool ShowOutline { get => showOutline; set => Set(ref showOutline, value); }
    bool showOutline = true;

    [Display(GroupName = Group, Name = "Edge Width", Description = "輪郭線の幅 px。二等分線への真の距離で描く", Order = 16)]
    [AnimationSlider("F1", "px", 0, 8)]
    public Animation EdgeWidth { get; } = new(0, 0, 400);

    [Display(GroupName = Group, Name = "Edge Color", Description = "輪郭線の色", Order = 17)]
    [ColorPicker]
    public Color EdgeColor { get => edgeColor; set => Set(ref edgeColor, value); }
    Color edgeColor = Colors.Black;

    [Display(GroupName = Group, Name = "Edge Opacity", Description = "輪郭線の不透明度。輪郭は両隣セルのアルファ最大値でもマスクされる", Order = 18)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EdgeOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Hard Edge", Description = "輪郭線のアンチエイリアスを切り、帯の内側を一律にする", Order = 19)]
    [ToggleSlider]
    public bool HardEdge { get => hardEdge; set => Set(ref hardEdge, value); }
    bool hardEdge = false;

    [Display(GroupName = Group, Name = "Output Mode", Description = "Image はモザイク結果。Borders / Distance / Seeds は診断表示（アルファは 1 になる）", Order = 20)]
    [EnumComboBox]
    public VoronizeOutputMode OutputMode { get => outputMode; set => Set(ref outputMode, value); }
    VoronizeOutputMode outputMode = VoronizeOutputMode.Image;

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 21)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Corner Smooth", Description = "完成フレーム全体に掛ける角の平滑化（階段状の境界を三角形面積比でブレンド）。0 で無効", Order = 22)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CornerSmooth { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Crop to Source Bounds", Description = "AE 版でも全体レイヤーモデルでは no-op（出力バッファのトリミングのみ）。互換のためだけに存在する", Order = 23)]
    [ToggleSlider]
    public bool CropToSourceBounds { get => cropToSourceBounds; set => Set(ref cropToSourceBounds, value); }
    bool cropToSourceBounds = false;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new VoronizeProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() =>
    [
        CellSize, CellWidth, CellHeight, Jitter, Seed,
        MapBlackPoint, MapWhitePoint, MapGamma, DensityStrength, MinDensity,
        EdgeDetectGain, EdgeWidth, EdgeOpacity, Amount, CornerSmooth,
    ];
}
