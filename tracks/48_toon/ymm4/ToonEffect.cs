using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace ToonYmm4;

/// <summary>
/// Track 48 Sa_toon 2（輝度を段階化してセル調に整え、Sobel のインク線を重ねる）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装（toon_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー
/// プロセスは使わない。パラメーターの名前・範囲・既定値は AE 版
/// （toon_plugin の lib.rs）と一致させる。色（Ink Color）は YMM4 の慣例
/// （Sa_voronize の YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// 位置依存性はない（Sobel の 1 px ハローはコア側で端クランプ）ため、
/// フレームの切り出しで見た目がずれることはない（toon_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_toon 2", ["加工"], ["toon", "セル画", "アニメ", "ポスタリゼーション", "ONMK"], isAviUtlSupported: false)]
public sealed class ToonEffect : VideoEffectBase
{
    const string Group = "Sa_toon 2";

    public override string Label => "Sa_toon 2";

    [Display(GroupName = Group, Name = "Levels", Description = "輝度の段数", Order = 0)]
    [AnimationSlider("F0", "", 2, 12)]
    public Animation Levels { get; } = new(4, 2, 32);

    [Display(GroupName = Group, Name = "Band Softness", Description = "段の境界の柔らかさ", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation BandSoftness { get; } = new(15, 0, 100);

    [Display(GroupName = Group, Name = "Saturation", Description = "彩度。100% で元通り", Order = 2)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Saturation { get; } = new(120, 0, 300);

    [Display(GroupName = Group, Name = "Edge Threshold", Description = "インク線を出す輝度勾配の下限。100% で線なし", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EdgeThreshold { get; } = new(25, 0, 100);

    [Display(GroupName = Group, Name = "Edge Softness", Description = "インク線の立ち上がりの柔らかさ", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EdgeSoftness { get; } = new(15, 0, 100);

    [Display(GroupName = Group, Name = "Ink Color", Description = "インク線の色", Order = 5)]
    [ColorPicker]
    public Color InkColor { get => inkColor; set => Set(ref inkColor, value); }
    Color inkColor = Colors.Black;

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new ToonProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Levels, BandSoftness, Saturation, EdgeThreshold, EdgeSoftness, Amount];
}
