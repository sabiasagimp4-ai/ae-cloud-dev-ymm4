using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace CohDiffusionYmm4;

/// <summary>
/// Track 82 CohDiffusion（コヒーレンス強調拡散：輝度から作った構造テンソルが
/// 異方性拡散を操り、流れのある構造に沿って滲んで横切る方向にはほぼ止まる。
/// Weickert 1999）を YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust
/// 実装（cohdiffusion_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカープロセスは使わない。パラメーターの名前・範囲・既定値は
/// AE 版（cohdiffusion_plugin の lib.rs）と一致させる。拡散はフレーム状態を
/// 持たない（構造テンソルは入力フレームから作って全イテレーションで固定）
/// ため、時刻パラメーターは無い。拡散は全画面・位置非依存の演算なので、
/// アイテム内での位相差も生じない。
/// </summary>
[VideoEffect("CohDiffusion", ["加工"], ["coherence", "拡散", "diffusion", "ONMK"], isAviUtlSupported: false)]
public sealed class CohDiffusionEffect : VideoEffectBase
{
    const string Group = "CohDiffusion";

    public override string Label => "CohDiffusion";

    [Display(GroupName = Group, Name = "Iterations", Description = "陽的スキームの反復回数。0 で無効（恒等）。大きいほど流れが伸びる（処理も重くなる）", Order = 0)]
    [AnimationSlider("F0", "", 0, 500)]
    public Animation Iterations { get; } = new(250, 0, 1000);

    [Display(GroupName = Group, Name = "Time Step", Description = "1 反復の時間刻み。上限 0.25 は陽的スキームの安定限界", Order = 1)]
    [AnimationSlider("F3", "", 0, 0.25)]
    public Animation TimeStep { get; } = new(0.15, 0, 0.25);

    [Display(GroupName = Group, Name = "Coherence", Description = "論文の C。構造の強さ（κ）に対して沿方向の拡散をどこまで開くか", Order = 2)]
    [AnimationSlider("F4", "", 0, 0.005)]
    public Animation Coherence { get; } = new(0.001, 0, 0.01);

    [Display(GroupName = Group, Name = "Min Diffusion", Description = "論文の α。構造を横切る方向の拡散量（最小の固有値）", Order = 3)]
    [AnimationSlider("F4", "", 0, 0.01)]
    public Animation MinDiffusion { get; } = new(0.001, 0, 0.1);

    [Display(GroupName = Group, Name = "Gradient Sigma", Description = "論文の σ。勾配を平滑化するノイズスケール。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 4)]
    [AnimationSlider("F2", "px", 0.1, 5)]
    public Animation GradientSigma { get; } = new(1, 0.1, 10);

    [Display(GroupName = Group, Name = "Integration Scale", Description = "論文の ρ。構造テンソルを平均するスケール。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 5)]
    [AnimationSlider("F2", "px", 0, 10)]
    public Animation IntegrationScale { get; } = new(4, 0, 20);

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との合成量。0 で無効（恒等）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new CohDiffusionProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Iterations, TimeStep, Coherence, MinDiffusion, GradientSigma, IntegrationScale, Mix];
}
