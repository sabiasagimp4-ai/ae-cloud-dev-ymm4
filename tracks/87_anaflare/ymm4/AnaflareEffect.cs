using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AnaflareYmm4;

/// <summary>
/// Track 87 Anaflare（アナモルフィック・レンズフレア）を YMM4 で動かす映像エフェクト。
/// 画面自身の明るい光源を検出し、各光源から青い水平ストリーク・縦に伸びた
/// ハロー・光軸上のゴースト列を加算合成する（テクスチャ不使用の疑似レンズ
/// シミュレーション）。
/// 描画は AE 版と同一の Rust 実装（anaflare_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（anaflare_plugin の lib.rs）と一致させる。
/// 全パラメーターが数値のため、全てキーフレーム対応の Animation にする。
/// エフェクトは全画面処理（光源が画面全体に効く）で、フレーム状態は持たない。
/// </summary>
[VideoEffect("Anaflare", ["加工"], ["anaflare", "アナモルフィック", "レンズフレア", "フレア", "ゴースト", "ストリーク", "ONMK"], isAviUtlSupported: false)]
public sealed class AnaflareEffect : VideoEffectBase
{
    const string Group = "Anaflare";

    public override string Label => "Anaflare";

    [Display(GroupName = Group, Name = "Threshold", Description = "ブライトパスのしきい値。これより明るい光がフレアの材料になる（0.25 のソフトニー付き）", Order = 0)]
    [AnimationSlider("F0", "%", 0, 100)]
    public Animation Threshold { get; } = new(55, 0, 100);

    [Display(GroupName = Group, Name = "Intensity", Description = "フレア全体の加算量", Order = 1)]
    [AnimationSlider("F0", "%", 0, 300)]
    public Animation Intensity { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Streak Length", Description = "水平ストリークの長さ（画面幅に対する割合）", Order = 2)]
    [AnimationSlider("F0", "%", 0, 100)]
    public Animation StreakLength { get; } = new(55, 0, 200);

    [Display(GroupName = Group, Name = "Streak Intensity", Description = "ストリークの強さ", Order = 3)]
    [AnimationSlider("F0", "%", 0, 200)]
    public Animation StreakIntensity { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Ghost Intensity", Description = "ゴースト列の強さ（ハローは含まない）", Order = 4)]
    [AnimationSlider("F0", "%", 0, 200)]
    public Animation GhostIntensity { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Squeeze", Description = "ゴーストとハローの縦伸び（アナモルフィックのスクイーズ）", Order = 5)]
    [AnimationSlider("F0", "%", 100, 300)]
    public Animation Squeeze { get; } = new(180, 100, 300);

    [Display(GroupName = Group, Name = "Sources", Description = "検出する光源の最大数", Order = 6)]
    [AnimationSlider("F0", "", 0, 8)]
    public Animation Sources { get; } = new(5, 0, 32);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AnaflareProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Threshold, Intensity, StreakLength, StreakIntensity, GhostIntensity, Squeeze, Sources];
}
