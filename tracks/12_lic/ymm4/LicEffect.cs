using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace LicYmm4;

/// <summary>畳み込むテクスチャ。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum LicTexture
{
    [Display(Name = "Noise")] Noise = 1,
    [Display(Name = "Image")] Image = 2,
    [Display(Name = "Noise on Image")] NoiseOnImage = 3,
}

/// <summary>
/// Track 12 Line Integral Convolution（レイヤー自身の輪郭の流れに沿う LIC）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装（lic_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー プロセスは
/// 使わない。パラメーターの名前・範囲・既定値は AE 版（lic_plugin の lib.rs）と
/// 一致させる。ポップアップ 1 つは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に
/// 従いキーフレーム対象外のプロパティにする。
/// 流れ場・流線・ノイズの升目は画像全体に固定される位置依存エフェクトだが、
/// この実装ではアイテムのフレーム全体が母集団になる（lic_ffi の README 参照）。
/// </summary>
[VideoEffect("Line Integral Convolution", ["加工"], ["lic", "line integral convolution", "流線", "流れ", "ONMK"], isAviUtlSupported: false)]
public sealed class LicEffect : VideoEffectBase
{
    const string Group = "Line Integral Convolution";

    public override string Label => "Line Integral Convolution";

    [Display(GroupName = Group, Name = "Texture", Description = "流れに沿って畳み込むもの。Noise on Image はノイズの筋を画像へオーバーレイで重ねる", Order = 0)]
    [EnumComboBox]
    public LicTexture Texture { get => texture; set => Set(ref texture, value); }
    LicTexture texture = LicTexture.NoiseOnImage;

    [Display(GroupName = Group, Name = "Length R", Description = "R チャンネルのカーネル長（片側、フル解像度の px）。短いほど粒が残る", Order = 1)]
    [AnimationSlider("F1", "px", 0, 60)]
    public Animation LengthR { get; } = new(6, 0, 200);

    [Display(GroupName = Group, Name = "Length G", Description = "G チャンネルのカーネル長（片側、フル解像度の px）", Order = 2)]
    [AnimationSlider("F1", "px", 0, 60)]
    public Animation LengthG { get; } = new(12, 0, 200);

    [Display(GroupName = Group, Name = "Length B", Description = "B チャンネルのカーネル長（片側、フル解像度の px）。長いほど筋が伸び、色のにじみが出る", Order = 3)]
    [AnimationSlider("F1", "px", 0, 60)]
    public Animation LengthB { get; } = new(20, 0, 200);

    [Display(GroupName = Group, Name = "Length Scale", Description = "3 つの長さへの倍率。AE 版ではダウンスケール倍率も掛かるが、こちらは常時フル解像度のためこの値だけが効く", Order = 4)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation LengthScale { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "Grain Size", Description = "ノイズの升目の大きさ（フル解像度の px）", Order = 5)]
    [AnimationSlider("F1", "px", 0.5, 8)]
    public Animation GrainSize { get; } = new(1, 0.5, 20);

    [Display(GroupName = Group, Name = "Contrast", Description = "畳み込み後のノイズの広げ直しの強さ。100% で元のノイズと同じくらい", Order = 6)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Contrast { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "Flow Smoothing", Description = "流れ場（構造テンソル）をならす箱の半径（フル解像度の px）", Order = 7)]
    [AnimationSlider("F1", "px", 0, 10)]
    public Animation FlowSmoothing { get; } = new(2, 0, 20);

    [Display(GroupName = Group, Name = "Seed", Description = "ノイズのシード", Order = 8)]
    [AnimationSlider("F0", "", 0, 1000)]
    public Animation Seed { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Mix", Description = "元画像との合成量。0 で無効（恒等）", Order = 9)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new LicProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [LengthR, LengthG, LengthB, LengthScale, GrainSize, Contrast, FlowSmoothing, Seed, Mix];
}
