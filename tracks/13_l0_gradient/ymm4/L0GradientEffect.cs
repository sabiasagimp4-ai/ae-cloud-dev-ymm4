using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace L0GradientYmm4;

/// <summary>
/// Track 13 L0 Gradient Minimization（L0 勾配最小化で R・G・B を別々の λ で
/// 平らにするフィルター）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（l0_gradient_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（l0_gradient_plugin の lib.rs）と
/// 一致させる。色・ポップアップ・チェックボックスは無く、全 4 つが
/// キーフレーム対応のスカラー。
/// 平滑化はフレーム全体の最適化なので、アイテムのフレーム全体が母集団になる
/// （AE でレイヤー全体にかける場合と母集団が違う点は ymm4/README.md に明記）。
/// </summary>
[VideoEffect("L0 Gradient Minimization", ["加工"], ["l0", "gradient", "平滑化", "smoothing", "ONMK"], isAviUtlSupported: false)]
public sealed class L0GradientEffect : VideoEffectBase
{
    const string Group = "L0 Gradient Minimization";

    public override string Label => "L0 Gradient Minimization";

    [Display(GroupName = Group, Name = "Lambda R", Description = "R チャンネルの λ。小さいほど細部が残る（既定は最も残す）", Order = 0)]
    [AnimationSlider("F4", "", 0, 0.1)]
    public Animation LambdaR { get; } = new(0.002, 0, 1);

    [Display(GroupName = Group, Name = "Lambda G", Description = "G チャンネルの λ", Order = 1)]
    [AnimationSlider("F4", "", 0, 0.1)]
    public Animation LambdaG { get; } = new(0.01, 0, 1);

    [Display(GroupName = Group, Name = "Lambda B", Description = "B チャンネルの λ。大きいほど大きな面に溶ける（既定は最も溶ける）", Order = 2)]
    [AnimationSlider("F4", "", 0, 0.1)]
    public Animation LambdaB { get; } = new(0.04, 0, 1);

    [Display(GroupName = Group, Name = "Lambda Scale", Description = "3 つの λ 全部に掛ける倍率（%）。0 で無効（恒等）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 400)]
    public Animation LambdaScale { get; } = new(100, 0, 1000);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new L0GradientProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [LambdaR, LambdaG, LambdaB, LambdaScale];
}
