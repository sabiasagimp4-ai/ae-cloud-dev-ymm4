using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace StringArtYmm4;

/// <summary>ピンの配置。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum StringArtMode
{
    [Display(Name = "Full Frame")] FullFrame = 1,
    [Display(Name = "Circle")] Circle = 2,
}

/// <summary>
/// Track 26 StringArt（貪欲な計算機ストリングアート：ピン間に糸を張り続け、
/// 糸の密度で画像を描く）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（stringart_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（stringart_plugin の lib.rs）と一致させる。
/// Mode は YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に従い
/// キーフレーム対象外のプロパティにする。
/// 糸の配置はフレーム全体から決まる全体依存エフェクトで、AE 版はレイヤー全体を
/// 母集団にするが、こちらではアイテムのフレームが母集団になる
/// （stringart_ffi の README 参照）。
/// </summary>
[VideoEffect("StringArt", ["加工"], ["string art", "糸かけ", "ストリングアート", "thread", "ONMK"], isAviUtlSupported: false)]
public sealed class StringArtEffect : VideoEffectBase
{
    const string Group = "StringArt";

    public override string Label => "StringArt";

    [Display(GroupName = Group, Name = "Lines", Description = "張る糸の本数", Order = 0)]
    [AnimationSlider("F0", "", 0, 6000)]
    public Animation Lines { get; } = new(2400, 0, 20000);

    [Display(GroupName = Group, Name = "Pins", Description = "ピンの数", Order = 1)]
    [AnimationSlider("F0", "", 24, 360)]
    public Animation Pins { get; } = new(180, 24, 360);

    // 既定値は AE ホストが返す f32 拡大値（f32 の 0.145 を f64 化したもの）。
    // f64 の 0.145 とは末尾が違うので、AE 版の未操作レンダーと一致させるためこの値を使う。
    [Display(GroupName = Group, Name = "Opacity", Description = "糸 1 本の濃さ", Order = 2)]
    [AnimationSlider("F3", "", 0, 0.5)]
    public Animation Opacity { get; } = new(0.14499999582767487, 0, 1);

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との合成量。100 で無効（恒等）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Center X", Description = "円の中心 X（Circle モードのみ）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterX { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Center Y", Description = "円の中心 Y（Circle モードのみ）", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterY { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Radius", Description = "円の半径。フレームの短辺の半分に対する %（Circle モードのみ）", Order = 6)]
    [AnimationSlider("F1", "%", 1, 200)]
    public Animation Radius { get; } = new(100, 1, 400);

    [Display(GroupName = Group, Name = "Mode", Description = "ピンの配置。Full Frame = フレームの矩形周縁、Circle = 円周", Order = 7)]
    [EnumComboBox]
    public StringArtMode Mode { get => mode; set => Set(ref mode, value); }
    StringArtMode mode = StringArtMode.FullFrame;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new StringArtProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Lines, Pins, Opacity, Mix, CenterX, CenterY, Radius];
}
