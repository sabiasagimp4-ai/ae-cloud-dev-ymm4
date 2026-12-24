using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace ColorKuwaharaYmm4;

/// <summary>表示モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum ColorKuwaharaView
{
    [Display(Name = "Result")] Result = 1,
    [Display(Name = "Size Map")] SizeMap = 2,
}

/// <summary>窓の形。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum ColorKuwaharaWindow
{
    [Display(Name = "Square")] Square = 1,
    [Display(Name = "Circle")] Circle = 2,
    [Display(Name = "Anisotropic")] Anisotropic = 3,
}

/// <summary>
/// Track 04 Color Kuwahara（色ごとにサイズが違う Kuwahara フィルター：
/// 各画素の色相で窓サイズを決め、4 つの正方形・円・輪郭に沿う楕円の
/// 平均と分散からペイント調に平滑化する）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（color_kuwahara_ffi.dll）をプロセス内で
/// 直接呼ぶ。.aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（color_kuwahara_plugin の
/// lib.rs）と一致させる。ポップアップ 2 つ（View / Window）は YMM4 の慣例
/// （Sa_voronize の YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// サイズ系は AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時
/// フル解像度のため無倍率で効く（color_kuwahara_ffi の README 参照）。
/// </summary>
[VideoEffect("Color Kuwahara", ["加工"], ["kuwahara", "クワハラ", "ペイント", "油絵", "ONMK"], isAviUtlSupported: false)]
public sealed class ColorKuwaharaEffect : VideoEffectBase
{
    const string Group = "Color Kuwahara";

    public override string Label => "Color Kuwahara";

    [Display(GroupName = Group, Name = "Size Scale", Description = "全部のサイズに掛ける倍率", Order = 0)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation SizeScale { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "Red", Description = "赤い画素の窓サイズ", Order = 1)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Red { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Yellow", Description = "黄色い画素の窓サイズ", Order = 2)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Yellow { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Green", Description = "緑の画素の窓サイズ", Order = 3)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Green { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Cyan", Description = "シアンの画素の窓サイズ", Order = 4)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Cyan { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Blue", Description = "青い画素の窓サイズ", Order = 5)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Blue { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Magenta", Description = "マゼンタの画素の窓サイズ", Order = 6)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Magenta { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Gray (No Color)", Description = "色の無い画素（グレー・黒・白・透明）の窓サイズ", Order = 7)]
    [AnimationSlider("F1", "px", 0, 40)]
    public Animation Gray { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Color Threshold", Description = "この色の濃さで色相のサイズを 100% 使う（0 で少しでも色があれば色相のサイズ）", Order = 8)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation ColorThreshold { get; } = new(15, 0, 100);

    [Display(GroupName = Group, Name = "Size Smoothing", Description = "サイズの地図をぼかす半径（整数に丸める）", Order = 9)]
    [AnimationSlider("F0", "px", 0, 16)]
    public Animation SizeSmoothing { get; } = new(2, 0, 32);

    [Display(GroupName = Group, Name = "Sharpness", Description = "窓の選び方の鋭さ。0 で全部の平均、16 でほぼ最も平らな窓だけ", Order = 10)]
    [AnimationSlider("F0", "", 0, 16)]
    public Animation Sharpness { get; } = new(4, 0, 16);

    [Display(GroupName = Group, Name = "View", Description = "Size Map はサイズの地図（設定できる最大のサイズが白）", Order = 11)]
    [EnumComboBox]
    public ColorKuwaharaView View { get => view; set => Set(ref view, value); }
    ColorKuwaharaView view = ColorKuwaharaView.Result;

    [Display(GroupName = Group, Name = "Window", Description = "窓の形。Square=4 つの正方形、Circle=円の扇形、Anisotropic=輪郭に沿う楕円の扇形", Order = 12)]
    [EnumComboBox]
    public ColorKuwaharaWindow Window { get => window; set => Set(ref window, value); }
    ColorKuwaharaWindow window = ColorKuwaharaWindow.Square;

    [Display(GroupName = Group, Name = "縦横比", Description = "窓の縦横比。0 で 1:1、＋で横長、−で縦長。サイズは長いほうの辺（YMM4 版だけの機能）", Order = 13)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation AspectRatio { get; } = new(0, -100, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new ColorKuwaharaProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [SizeScale, Red, Yellow, Green, Cyan, Blue, Magenta, Gray, ColorThreshold, SizeSmoothing, Sharpness, AspectRatio];
}
