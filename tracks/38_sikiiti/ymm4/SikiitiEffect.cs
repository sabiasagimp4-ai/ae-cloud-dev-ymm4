using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SikiitiYmm4;

/// <summary>二値化の判定基準。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SikiitiMode
{
    [Display(Name = "Alpha")] Alpha = 1,
    [Display(Name = "Luminance")] Luminance = 2,
    [Display(Name = "Red")] Red = 3,
    [Display(Name = "Green")] Green = 4,
    [Display(Name = "Blue")] Blue = 5,
    [Display(Name = "RGB Average")] RgbAverage = 6,
    [Display(Name = "RGB Max")] RgbMax = 7,
    [Display(Name = "RGB Min")] RgbMin = 8,
    [Display(Name = "Saturation")] Saturation = 9,
    [Display(Name = "Hue")] Hue = 10,
    [Display(Name = "Value (HSV)")] ValueHsv = 11,
    [Display(Name = "Lightness (HSL)")] LightnessHsl = 12,
    [Display(Name = "Lightness (Lab)")] LightnessLab = 13,
    [Display(Name = "Chroma")] Chroma = 14,
    [Display(Name = "Distance from Color")] DistanceFromColor = 15,
}

/// <summary>
/// Track 38 Sikiiti（二値化しきい値）を YMM4 で動かす映像エフェクト。
/// 選んだ判定基準（全15種）で各画素の「量」を測り、しきい値以上なら
/// 不透明な白、未満なら透明な黒に二値化する。
/// 描画は AE 版と同一の Rust 実装（sikiiti_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（sikiiti_plugin の lib.rs）と一致させる。
/// ポップアップ・色・チェックボックスは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に
/// 従いキーフレーム対象外のプロパティにする。
/// </summary>
[VideoEffect("Sikiiti", ["加工"], ["sikiiti", "二値化", "しきい値", "threshold", "マスク", "ONMK"], isAviUtlSupported: false)]
public sealed class SikiitiEffect : VideoEffectBase
{
    const string Group = "Sikiiti";

    public override string Label => "Sikiiti";

    [Display(GroupName = Group, Name = "Mode", Description = "二値化の判定基準", Order = 0)]
    [EnumComboBox]
    public SikiitiMode Mode { get => mode; set => Set(ref mode, value); }
    // Alpha だと不透明な絵が真っ白になるので、最初は明るさで分ける
    SikiitiMode mode = SikiitiMode.Luminance;

    [Display(GroupName = Group, Name = "Threshold", Description = "しきい値。量がこれ以上なら白、未満なら透明な黒（境界は含む）", Order = 1)]
    [AnimationSlider("F2", "%", 0, 100)]
    public Animation Threshold { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Target Color", Description = "Distance from Color モードの基準色。他のモードでは不使用", Order = 2)]
    [ColorPicker]
    public Color TargetColor { get => targetColor; set => Set(ref targetColor, value); }
    Color targetColor = Colors.White;

    [Display(GroupName = Group, Name = "Invert", Description = "判定を反転する", Order = 3)]
    public bool Invert { get => invert; set => Set(ref invert, value); }
    bool invert = false;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SikiitiProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Threshold];
}
