using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace CentroidBlurYmm4;

/// <summary>
/// Track 31 CentroidBlur（サンプリング位置を明るさの重心へ引き寄せるワープ）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装
/// （centroidblur_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（centroidblur_plugin の lib.rs）と
/// 一致させる。全パラメーターがスカラー（Animation）でキーフレーム対応。
/// Iterations は AE 版では整数スライダーで、端数を持つ値はネイティブ側の
/// 境界変換で 0 方向へ切り捨てられる。
/// </summary>
[VideoEffect("CentroidBlur", ["加工"], ["centroidblur", "重心", "ワープ", "warp", "ONMK"], isAviUtlSupported: false)]
public sealed class CentroidBlurEffect : VideoEffectBase
{
    const string Group = "CentroidBlur";

    public override string Label => "CentroidBlur";

    [Display(GroupName = Group, Name = "Radius", Description = "明るさの重心を取る範囲の半径（レンダリング画素単位）", Order = 0)]
    [AnimationSlider("F1", "", 0, 120)]
    public Animation Radius { get; } = new(30, 0, 240);

    [Display(GroupName = Group, Name = "Iterations", Description = "引き寄せの反復回数。多いほど変形が蓄積する", Order = 1)]
    [AnimationSlider("F0", "", 0, 32)]
    public Animation Iterations { get; } = new(8, 0, 128);

    [Display(GroupName = Group, Name = "Strength", Description = "1 回の歩幅上限の倍率（1 で 3px）", Order = 2)]
    [AnimationSlider("F2", "", 0, 3)]
    public Animation Strength { get; } = new(1, 0, 10);

    [Display(GroupName = Group, Name = "Edge Pin", Description = "画面の縁の固定。縁から Radius × 本値 px の範囲で徐々に固定され、0 で固定なし", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EdgePin { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Mix", Description = "入力とのブレンド。0 で無効（恒等）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new CentroidBlurProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Radius, Iterations, Strength, EdgePin, Mix];
}
