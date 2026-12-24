using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace HalftoneYmm4;

/// <summary>網点の形状。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum HalftoneShape
{
    [Display(Name = "Dot")] Dot = 1,
    [Display(Name = "Line")] Line = 2,
    [Display(Name = "Cross")] Cross = 3,
    [Display(Name = "Square")] Square = 4,
}

/// <summary>スクリーンを駆動するチャンネル。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum HalftoneChannel
{
    [Display(Name = "Luminance")] Luminance = 1,
    [Display(Name = "RGB")] RGB = 2,
}

/// <summary>
/// Track 41 Sa_halftone（印刷式ハーフトーンスクリーン）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（halftone_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（halftone_plugin の lib.rs）と一致させる。
/// ポップアップ 2 つと色 2 つは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に従い
/// キーフレーム対象外のプロパティにする。
/// スクリーンはレイヤー座標に固定される位置依存エフェクトだが、この実装では
/// アイテムのフレーム左上が原点になる（halftone_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_halftone", ["加工"], ["halftone", "網点", "スクリーン", "ドット", "ONMK"], isAviUtlSupported: false)]
public sealed class HalftoneEffect : VideoEffectBase
{
    const string Group = "Sa_halftone";

    public override string Label => "Sa_halftone";

    [Display(GroupName = Group, Name = "Shape", Description = "網点の形状", Order = 0)]
    [EnumComboBox]
    public HalftoneShape Shape { get => shape; set => Set(ref shape, value); }
    HalftoneShape shape = HalftoneShape.Dot;

    [Display(GroupName = Group, Name = "Cell Size", Description = "スクリーンのセルサイズ。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 1)]
    [AnimationSlider("F1", "px", 1, 40)]
    public Animation CellSize { get; } = new(8, 1, 1000);

    [Display(GroupName = Group, Name = "Screen Angle", Description = "スクリーンの回転角", Order = 2)]
    [AnimationSlider("F1", "°", -180, 180)]
    public Animation ScreenAngle { get; } = new(45, -36000, 36000);

    [Display(GroupName = Group, Name = "Edge Softness", Description = "網点の縁の柔らかさ。0 はハードエッジ（意図的にクリスプな見た目）", Order = 3)]
    [AnimationSlider("F1", "px", 0, 4)]
    public Animation EdgeSoftness { get; } = new(1, 0, 50);

    [Display(GroupName = Group, Name = "Channel", Description = "Luminance は輝度で Ink/Paper の2色に、RGB はチャンネルごとに角度をずらしてスクリーンする", Order = 4)]
    [EnumComboBox]
    public HalftoneChannel Channel { get => channel; set => Set(ref channel, value); }
    HalftoneChannel channel = HalftoneChannel.Luminance;

    [Display(GroupName = Group, Name = "Ink Color", Description = "インクの色（Luminance モードのみ）", Order = 5)]
    [ColorPicker]
    public Color InkColor { get => inkColor; set => Set(ref inkColor, value); }
    Color inkColor = Colors.Black;

    [Display(GroupName = Group, Name = "Paper Color", Description = "紙の色（Luminance モードのみ）", Order = 6)]
    [ColorPicker]
    public Color PaperColor { get => paperColor; set => Set(ref paperColor, value); }
    Color paperColor = Colors.White;

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new HalftoneProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [CellSize, ScreenAngle, EdgeSoftness, Amount];
}
