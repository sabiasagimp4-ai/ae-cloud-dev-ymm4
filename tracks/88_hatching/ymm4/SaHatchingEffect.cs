using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SaHatchingYmm4;

public enum HatchingMode
{
    [Display(Name = "Ink")] Ink = 1,
    [Display(Name = "Colour Print")] ColourPrint = 2,
}

/// <summary>YMM4 controls for Sa_hatching; rendering is performed by hatching_ffi.dll.</summary>
[VideoEffect("Sa_hatching", ["加工"], ["hatching", "hatch", "線描", "版画", "ONMK"], isAviUtlSupported: false)]
public sealed class SaHatchingEffect : VideoEffectBase
{
    const string Group = "Sa_hatching";

    public override string Label => "Sa_hatching";

    [Display(GroupName = Group, Name = "Scale", Description = "シード間隔と線追跡ステップの倍率（線幅は 1 px 固定）", Order = 0)]
    [AnimationSlider("F2", "", 0.25, 8)]
    public Animation Scale { get; } = new(1, 0.25, 8);

    [Display(GroupName = Group, Name = "Misregistration", Description = "Colour Print モードの版ずれ量（画素）", Order = 1)]
    [AnimationSlider("F2", "px", 0, 8)]
    public Animation Misregistration { get; } = new(0, 0, 8);

    [Display(GroupName = Group, Name = "Seed", Description = "ハッチ模様の決定論的な乱数種", Order = 2)]
    [AnimationSlider("F0", "", 0, 999)]
    public Animation Seed { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Mode", Description = "Ink または Colour Print", Order = 3)]
    [EnumComboBox]
    public HatchingMode Mode { get => mode; set => Set(ref mode, value); }
    HatchingMode mode = HatchingMode.Ink;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SaHatchingProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Scale, Misregistration, Seed];
}
