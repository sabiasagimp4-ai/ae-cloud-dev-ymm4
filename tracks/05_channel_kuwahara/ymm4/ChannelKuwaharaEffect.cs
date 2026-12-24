using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace ChannelKuwaharaYmm4;

/// <summary>色空間。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum ChannelKuwaharaColorSpace
{
    [Display(Name = "RGB")] Rgb = 1,
    [Display(Name = "YCbCr")] YCbCr = 2,
    [Display(Name = "Lab")] Lab = 3,
}

/// <summary>窓の形。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum ChannelKuwaharaWindow
{
    [Display(Name = "Square")] Square = 1,
    [Display(Name = "Circle")] Circle = 2,
    [Display(Name = "Anisotropic")] Anisotropic = 3,
}

/// <summary>表示モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum ChannelKuwaharaView
{
    [Display(Name = "Result")] Result = 1,
    [Display(Name = "Channel 1")] Channel1 = 2,
    [Display(Name = "Channel 2")] Channel2 = 3,
    [Display(Name = "Channel 3")] Channel3 = 4,
}

/// <summary>
/// Track 05 Channel Kuwahara（色空間の3チャンネルをそれぞれ別のサイズで
/// Kuwahara フィルターにかけて合成し直す）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（channel_kuwahara_ffi.dll）をプロセス内で
/// 直接呼ぶ。.aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（channel_kuwahara_plugin の
/// lib.rs）と一致させる。ポップアップ 3 つは YMM4 の慣例（Sa_voronize の
/// YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// サイズは AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時
/// フル解像度のため無倍率で効く（channel_kuwahara_ffi の README 参照）。
/// </summary>
[VideoEffect("Channel Kuwahara", ["加工"], ["kuwahara", "桑原", "油絵", "チャンネル", "ONMK"], isAviUtlSupported: false)]
public sealed class ChannelKuwaharaEffect : VideoEffectBase
{
    const string Group = "Channel Kuwahara";

    public override string Label => "Channel Kuwahara";

    [Display(GroupName = Group, Name = "Color Space", Description = "チャンネルを分ける色空間", Order = 0)]
    [EnumComboBox]
    public ChannelKuwaharaColorSpace ColorSpace { get => colorSpace; set => Set(ref colorSpace, value); }
    ChannelKuwaharaColorSpace colorSpace = ChannelKuwaharaColorSpace.Rgb;

    [Display(GroupName = Group, Name = "Size 1 (R/Y/L)", Description = "第1チャンネルの窓サイズ px。0 でそのチャンネルは無加工。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 1)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Size1 { get; } = new(3, 0, 200);

    [Display(GroupName = Group, Name = "Size 2 (G/Cb/a)", Description = "第2チャンネルの窓サイズ px。0 でそのチャンネルは無加工", Order = 2)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Size2 { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Size 3 (B/Cr/b)", Description = "第3チャンネルの窓サイズ px。0 でそのチャンネルは無加工", Order = 3)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Size3 { get; } = new(9, 0, 200);

    [Display(GroupName = Group, Name = "Size Scale", Description = "3つのサイズへの倍率", Order = 4)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation SizeScale { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "Window", Description = "窓の形（Square = 四分割の正方形 / Circle = 円の扇形 / Anisotropic = 輪郭に沿う楕円）", Order = 5)]
    [EnumComboBox]
    public ChannelKuwaharaWindow Window { get => window; set => Set(ref window, value); }
    ChannelKuwaharaWindow window = ChannelKuwaharaWindow.Square;

    [Display(GroupName = Group, Name = "Sharpness", Description = "領域の重みの指数。大きいほど分散の小さい領域が勝ち、輪郭が硬くなる", Order = 6)]
    [AnimationSlider("F0", "", 0, 16)]
    public Animation Sharpness { get; } = new(4, 0, 16);

    [Display(GroupName = Group, Name = "View", Description = "Result = 合成結果 / Channel 1〜3 = そのチャンネルだけをグレー表示", Order = 7)]
    [EnumComboBox]
    public ChannelKuwaharaView View { get => view; set => Set(ref view, value); }
    ChannelKuwaharaView view = ChannelKuwaharaView.Result;

    [Display(GroupName = Group, Name = "縦横比", Description = "窓の縦横比。0 で 1:1、＋で横長、−で縦長。サイズは長いほうの辺（YMM4 版だけの機能）", Order = 8)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation AspectRatio { get; } = new(0, -100, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new ChannelKuwaharaProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Size1, Size2, Size3, SizeScale, Sharpness, AspectRatio];
}
