using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SpectralYmm4;

/// <summary>
/// Track 16 Spectral（波長依存の横色収差）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（spectral_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（spectral_plugin の lib.rs）と一致させる。
/// </summary>
[VideoEffect("Spectral", ["加工"], ["spectral", "色収差", "chromatic aberration", "ONMK"], isAviUtlSupported: false)]
public sealed class SpectralEffect : VideoEffectBase
{
    const string Group = "Spectral";

    public override string Label => "Spectral";

    [Display(GroupName = Group, Name = "Dispersion", Description = "波長ごとの倍率差の最大値。0 で無効（恒等）", Order = 0)]
    [AnimationSlider("F2", "%", 0, 20)]
    public Animation Dispersion { get; } = new(1.6, 0, 20);

    [Display(GroupName = Group, Name = "Center X", Description = "光軸の横位置（画像幅に対する割合）", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterX { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Center Y", Description = "光軸の縦位置（画像高さに対する割合）", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterY { get; } = new(50, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SpectralProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Dispersion, CenterX, CenterY];
}
