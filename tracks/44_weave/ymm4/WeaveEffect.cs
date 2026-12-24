using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace WeaveYmm4;

/// <summary>
/// Track 44 Sa_weave（バスケット織り：画像を横帯と縦帯に切り、市松状に
/// 上下を交互させ、各帯を円筒のように陰影し、帯方向にだけずらす）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装
/// （weave_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカープロセスは使わない。パラメーターの名前・範囲・
/// 既定値は AE 版（weave_plugin の lib.rs）と一致させる。色パラメーターは
/// 無い。織り目はフレーム左上を原点とする（weave_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_weave", ["加工"], ["weave", "織り", "バスケット織り", "編み目", "ONMK"], isAviUtlSupported: false)]
public sealed class WeaveEffect : VideoEffectBase
{
    const string Group = "Sa_weave";

    public override string Label => "Sa_weave";

    [Display(GroupName = Group, Name = "Strip Width", Description = "帯の一辺 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 0)]
    [AnimationSlider("F1", "px", 2, 80)]
    public Animation StripWidth { get; } = new(18, 2, 1000);

    [Display(GroupName = Group, Name = "Gap", Description = "帯の縁の影の幅（帯幅に対する割合）", Order = 1)]
    [AnimationSlider("F1", "%", 0, 40)]
    public Animation Gap { get; } = new(12, 0, 40);

    [Display(GroupName = Group, Name = "Depth", Description = "円筒陰影の強さ。0 で平らな帯", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Depth { get; } = new(45, 0, 100);

    [Display(GroupName = Group, Name = "Strip Offset", Description = "帯方向のずれ量（帯幅に対する割合、符号は帯ごとに交互）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation StripOffset { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new WeaveProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [StripWidth, Gap, Depth, StripOffset, Amount];
}
