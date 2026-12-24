using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace XdogYmm4;

/// <summary>
/// Track 49 Sa_xdog 2（XDoG による線画抽出）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（xdog_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（xdog_plugin の lib.rs）と一致させる。
/// 色 2 つは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に従い
/// キーフレーム対象外の Color プロパティにする。
/// </summary>
[VideoEffect("Sa_xdog", ["加工"], ["xdog", "線画", "line art", "ink", "ONMK"], isAviUtlSupported: false)]
public sealed class XdogEffect : VideoEffectBase
{
    const string Group = "Sa_xdog";

    public override string Label => "Sa_xdog";

    [Display(GroupName = Group, Name = "Line Scale", Description = "ガウスぼかしの幅 σ。大きいほど太い線の構造を拾う", Order = 0)]
    [AnimationSlider("F2", "", 0.1, 6)]
    public Animation LineScale { get; } = new(1, 0.1, 20);

    [Display(GroupName = Group, Name = "Sharpness", Description = "DoG の広い側への重み τ", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Sharpness { get; } = new(97, 0, 100);

    [Display(GroupName = Group, Name = "Threshold", Description = "この応答以上を紙（白）にする閾値", Order = 2)]
    [AnimationSlider("F1", "%", 0, 150)]
    public Animation Threshold { get; } = new(72, 0, 200);

    [Display(GroupName = Group, Name = "Threshold Falloff", Description = "閾値まわりの柔らかさ φ。大きいほど硬い線になる", Order = 3)]
    [AnimationSlider("F1", "", 0, 60)]
    public Animation ThresholdFalloff { get; } = new(18, 0, 200);

    [Display(GroupName = Group, Name = "Ink Color", Description = "線（インク）の色", Order = 4)]
    [ColorPicker]
    public Color InkColor { get => inkColor; set => Set(ref inkColor, value); }
    Color inkColor = Colors.Black;

    [Display(GroupName = Group, Name = "Paper Color", Description = "紙の色", Order = 5)]
    [ColorPicker]
    public Color PaperColor { get => paperColor; set => Set(ref paperColor, value); }
    Color paperColor = Colors.White;

    [Display(GroupName = Group, Name = "Paper Opacity", Description = "紙の不透明度。0 ではインクの被覆が出力アルファになる", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation PaperOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new XdogProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [LineScale, Sharpness, Threshold, ThresholdFalloff, PaperOpacity, Amount];
}
