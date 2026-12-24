using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace StipplingYmm4;

/// <summary>
/// Track 29 Stippling（重み付きボロノイ点描：暗さに比例した密度で点を撒き、
/// Lloyd 緩和で整え、点の半径を局所的な暗さで育てる。輪郭にはエッジ点を
/// 沿わせる）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（stippling_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（stippling_plugin の lib.rs）と一致させる。
/// ドットの配置はフレーム全体から決まる全体依存エフェクトで、AE 版はレイヤー全体を
/// 母集団にするが、こちらではアイテムのフレームが母集団になる
/// （stippling_ffi の README 参照）。
/// </summary>
[VideoEffect("Stippling", ["加工"], ["stippling", "点描", "ドット", "ハーフトーン", "ONMK"], isAviUtlSupported: false)]
public sealed class StipplingEffect : VideoEffectBase
{
    const string Group = "Stippling";

    public override string Label => "Stippling";

    [Display(GroupName = Group, Name = "Points", Description = "撒く点の数（暗さに比例した密度＋Lloyd 緩和）", Order = 0)]
    [AnimationSlider("F0", "", 0, 40000)]
    public Animation Points { get; } = new(13000, 0, 100000);

    [Display(GroupName = Group, Name = "Edge Points", Description = "輪郭に沿って撒く点の数", Order = 1)]
    [AnimationSlider("F0", "", 0, 10000)]
    public Animation EdgePoints { get; } = new(3000, 0, 40000);

    [Display(GroupName = Group, Name = "Dot Size", Description = "点の半径の倍率", Order = 2)]
    [AnimationSlider("F2", "", 0, 5)]
    public Animation DotSize { get; } = new(1, 0, 10);

    // 既定値は AE ホストが返す f32 拡大値（f32 の 1.1 を f64 化したもの）。
    // f64 の 1.1 とは末尾が違うので、AE 版の未操作レンダーと一致させるためこの値を使う。
    [Display(GroupName = Group, Name = "Contrast", Description = "点の半径が暗さで育つ指数", Order = 3)]
    [AnimationSlider("F2", "", 0, 4)]
    public Animation Contrast { get; } = new(1.1000000238418579, 0, 8);

    [Display(GroupName = Group, Name = "Mix", Description = "点描との合成量。0 で無効（恒等）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new StipplingProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Points, EdgePoints, DotSize, Contrast, Mix];
}
