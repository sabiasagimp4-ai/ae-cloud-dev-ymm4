using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace PowerBlurYmm4;

/// <summary>
/// Track 28 PowerBlur（リニア光のパワー平均ブラー）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（powerblur_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（powerblur_plugin の lib.rs）と一致させる。
/// 全パラメーターがスカラー（Animation）でキーフレーム対応。
/// </summary>
[VideoEffect("PowerBlur", ["加工"], ["powerblur", "パワー平均", "ブラー", "blur", "ONMK"], isAviUtlSupported: false)]
public sealed class PowerBlurEffect : VideoEffectBase
{
    const string Group = "PowerBlur";

    public override string Label => "PowerBlur";

    [Display(GroupName = Group, Name = "Exponent", Description = "パワー平均の指数。正でハイライト、負で影が滲む。1 で通常の円盤ブラー", Order = 0)]
    [AnimationSlider("F2", "", -4, 4)]
    public Animation Exponent { get; } = new(3, -4, 4);

    [Display(GroupName = Group, Name = "Radius", Description = "円盤カーネルの半径（レンダリング画素単位）", Order = 1)]
    [AnimationSlider("F1", "", 0, 128)]
    public Animation Radius { get; } = new(9, 0, 256);

    [Display(GroupName = Group, Name = "Mix", Description = "入力とのブレンド。0 で無効（恒等）", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new PowerBlurProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Exponent, Radius, Mix];
}
