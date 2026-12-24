using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AnamorphicYmm4;

/// <summary>
/// Track 15 Anamorphic（アナモルフィックレンズのストリークと縦長ボケグロー）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装
/// （anamorphic_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングではないため、
/// ワーカー プロセスは使わない。パラメーターの名前・範囲・既定値は
/// AE 版（anamorphic_plugin の lib.rs）と一致させる。全パラメーターが
/// スカラーでキーフレーム対応。
/// </summary>
[VideoEffect("Anamorphic", ["加工"], ["anamorphic", "アナモルフィック", "ストリーク", "フレア", "ボケ", "streak", "flare", "bokeh", "ONMK"], isAviUtlSupported: false)]
public sealed class AnamorphicEffect : VideoEffectBase
{
    const string Group = "Anamorphic";

    public override string Label => "Anamorphic";

    [Display(GroupName = Group, Name = "Threshold", Description = "ブライトパスが開き始めるリニア輝度。全開は +0.44", Order = 0)]
    [AnimationSlider("F2", "", 0, 2)]
    public Animation Threshold { get; } = new(0.74, 0, 2);

    [Display(GroupName = Group, Name = "Streak Intensity", Description = "水平ストリークの加算ゲイン。0 でストリーク無し", Order = 1)]
    [AnimationSlider("F2", "", 0, 2)]
    public Animation StreakIntensity { get; } = new(0.55, 0, 10);

    [Display(GroupName = Group, Name = "Streak Length", Description = "長いストリークのガウス σ（画素）", Order = 2)]
    [AnimationSlider("F1", "", 0, 150)]
    public Animation StreakLength { get; } = new(55, 0, 500);

    [Display(GroupName = Group, Name = "Bokeh Intensity", Description = "縦長ボケグローの加算ゲイン。0 でグロー無し", Order = 3)]
    [AnimationSlider("F2", "", 0, 2)]
    public Animation BokehIntensity { get; } = new(0.45, 0, 10);

    // 既定値はコアの f32 既定値（1.8f32 / 7.0f32）を f64 に広げたもの。
    // f64 の 1.8 / 7.0 と書くと FFI 側の f32 化けで 1 ulp ずれる。
    [Display(GroupName = Group, Name = "Bokeh Aspect", Description = "ボケの横 σ の縦 σ（7 固定）に対する比。0 で縦線、1 で円", Order = 4)]
    [AnimationSlider("F3", "", 0, 1)]
    public Animation BokehAspect { get; } = new(0.2571428418159485, 0, 1);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AnamorphicProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Threshold, StreakIntensity, StreakLength, BokehIntensity, BokehAspect];
}
