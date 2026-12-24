using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SaidoYmm4;

/// <summary>彩度を変える色空間。値は AE 版のポップアップ値（1 始まり）と一致させる。並びは AE 版（effect.rs の SPACES）と同一で、追加は末尾のみ。</summary>
public enum SaidoColorSpace
{
    [Display(Name = "YIQ")] Yiq = 1,
    [Display(Name = "CIELAB")] Cielab = 2,
    [Display(Name = "HSV")] Hsv = 3,
    [Display(Name = "RGB")] Rgb = 4,
    [Display(Name = "CIE XYZ")] CieXyz = 5,
    [Display(Name = "HSL")] Hsl = 6,
    [Display(Name = "HSI")] Hsi = 7,
    [Display(Name = "HWB")] Hwb = 8,
    [Display(Name = "YUV (BT.601)")] Yuv = 9,
    [Display(Name = "YDbDr")] YDbDr = 10,
    [Display(Name = "YCbCr (BT.601)")] YCbCr601 = 11,
    [Display(Name = "YCbCr (BT.709)")] YCbCr709 = 12,
    [Display(Name = "YCbCr (BT.2020)")] YCbCr2020 = 13,
    [Display(Name = "YCoCg")] YCoCg = 14,
    [Display(Name = "CIE xyY")] CieXyY = 15,
    [Display(Name = "CIE LCh(ab)")] LchAb = 16,
    [Display(Name = "CIELUV")] Cieluv = 17,
    [Display(Name = "CIE LCh(uv)")] LchUv = 18,
    [Display(Name = "Oklab")] Oklab = 19,
    [Display(Name = "Oklch")] Oklch = 20,
    [Display(Name = "LMS")] Lms = 21,
    [Display(Name = "ICtCp")] ICtCp = 22,
    [Display(Name = "Jzazbz")] Jzazbz = 23,
    [Display(Name = "Linear RGB")] LinearRgb = 24,
    [Display(Name = "CMY")] Cmy = 25,
}

/// <summary>入力のガンマ（レイヤー RGB のエンコード）。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SaidoTransfer
{
    [Display(Name = "sRGB")] Srgb = 1,
    [Display(Name = "Linear")] Linear = 2,
    [Display(Name = "Rec.709")] Rec709 = 3,
    [Display(Name = "Gamma 2.2")] Gamma22 = 4,
    [Display(Name = "Gamma 2.4")] Gamma24 = 5,
}

/// <summary>
/// Track 09 Sa_saido（彩度だけを変える。どの色空間で変えるかを 25 種類から選べる）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装（sa_saido_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（sa_saido_plugin の lib.rs）と一致させる。
/// ポップアップ 2 つは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）に従い
/// キーフレーム対象外のプロパティにする。
/// </summary>
[VideoEffect("Sa_saido", ["加工"], ["saido", "彩度", "saturation", "色空間", "ONMK"], isAviUtlSupported: false)]
public sealed class SaidoEffect : VideoEffectBase
{
    const string Group = "Sa_saido";

    public override string Label => "Sa_saido";

    [Display(GroupName = Group, Name = "色空間", Description = "彩度を変える色空間。色空間ごとに「動かさないもの」が違うので、同じ彩度でも見え方が変わる", Order = 0)]
    [EnumComboBox]
    public SaidoColorSpace Space { get => space; set => Set(ref space, value); }
    SaidoColorSpace space = SaidoColorSpace.Cielab;

    [Display(GroupName = Group, Name = "彩度", Description = "100% でそのまま、0% でその色空間の灰色、100% より上で鮮やかに", Order = 1)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Saturation { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "入力のガンマ", Description = "レイヤーの RGB のエンコード。リニア化したプロジェクトでは Linear", Order = 2)]
    [EnumComboBox]
    public SaidoTransfer Gamma { get => gamma; set => Set(ref gamma, value); }
    SaidoTransfer gamma = SaidoTransfer.Srgb;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SaidoProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Saturation];
}
