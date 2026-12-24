using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SketchLinesYmm4;

/// <summary>
/// Track 30 SketchLines（DrawingBotV3 Sketch Lines PFM：貪欲な残差被覆で
/// 白地に黒インクの手描き風スケッチ線を引く）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（sketchlines_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（sketchlines_plugin の lib.rs）と
/// 一致させる。全パラメーターがスカラーでキーフレーム対応。
/// 線のレイアウトはフレーム全体で決まる位置依存エフェクトで、この実装では
/// アイテムのフレーム全体がレイアウトの母集団になる（sketchlines_ffi の
/// README 参照）。
/// </summary>
[VideoEffect("SketchLines", ["加工"], ["sketch", "スケッチ", "手描き", "線画", "ONMK"], isAviUtlSupported: false)]
public sealed class SketchLinesEffect : VideoEffectBase
{
    const string Group = "SketchLines";

    public override string Label => "SketchLines";

    [Display(GroupName = Group, Name = "Density", Description = "線の本数の倍率（1 で試作の 2400 本）", Order = 0)]
    [AnimationSlider("F2", "", 0, 3)]
    public Animation Density { get; } = new(1, 0, 10);

    [Display(GroupName = Group, Name = "Max Length", Description = "1 本の線の長さの倍率（1 で試作の 60 ステップ）", Order = 1)]
    [AnimationSlider("F2", "", 0, 4)]
    public Animation MaxLength { get; } = new(1, 0, 10);

    [Display(GroupName = Group, Name = "Pen Width", Description = "ペンの太さ（描画画素）。AE 版でもダウンスケール倍率は掛からない", Order = 2)]
    [AnimationSlider("F2", "px", 0, 8)]
    public Animation PenWidth { get; } = new(2, 0, 20);

    [Display(GroupName = Group, Name = "Directionality", Description = "輪郭方向へのバイアスの強さ。0% で残差の暗さだけを見る", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Directionality { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Mix", Description = "スケッチとの合成量。100 で純スケッチ、0 で無効（恒等）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SketchLinesProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Density, MaxLength, PenWidth, Directionality, Mix];
}
