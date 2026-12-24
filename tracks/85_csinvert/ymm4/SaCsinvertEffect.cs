using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SaCsinvertYmm4;

/// <summary>変換先の色空間。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum CsinvertColorSpace
{
    [Display(Name = "RGB")] Rgb = 1,
    [Display(Name = "HSV")] Hsv = 2,
    [Display(Name = "HSL")] Hsl = 3,
    [Display(Name = "YIQ")] Yiq = 4,
    [Display(Name = "CIELAB")] Cielab = 5,
    [Display(Name = "Oklab")] Oklab = 6,
}

/// <summary>
/// Track 85 Sa_csinvert（色空間反転）を YMM4 で動かす映像エフェクト。
/// RGB を選んだ色空間へ変換し、選んだ成分だけをその空間の中で反転して戻す。
/// 描画は AE 版と同一の Rust 実装（csinvert_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（csinvert_plugin の lib.rs）と一致させる。
/// ポップアップ・チェックボックスは YMM4 の慣例に従いキーフレーム対象外の
/// プロパティにし、Mix と「強さ」（YMM4 版だけのパラメーター）を Animation（キーフレーム対応）にする。
/// </summary>
[VideoEffect("Sa_csinvert", ["加工"], ["csinvert", "色空間", "反転", "invert", "color space", "ONMK"], isAviUtlSupported: false)]
public sealed class SaCsinvertEffect : VideoEffectBase
{
    const string Group = "Sa_csinvert";

    public override string Label => "Sa_csinvert";

    [Display(GroupName = Group, Name = "Color Space", Description = "反転を行う色空間", Order = 0)]
    [EnumComboBox]
    public CsinvertColorSpace ColorSpace { get => colorSpace; set => Set(ref colorSpace, value); }
    CsinvertColorSpace colorSpace = CsinvertColorSpace.Rgb;

    [Display(GroupName = Group, Name = "Invert Channel 1", Description = "第1成分を反転する（RGB=R / HSV・HSL=色相 / YIQ・Lab・Oklab=明度）", Order = 1)]
    public bool InvertChannel1 { get => invertChannel1; set => Set(ref invertChannel1, value); }
    bool invertChannel1 = true;

    [Display(GroupName = Group, Name = "Invert Channel 2", Description = "第2成分を反転する（RGB=G / HSV・HSL=彩度 / YIQ=I / Lab・Oklab=a）", Order = 2)]
    public bool InvertChannel2 { get => invertChannel2; set => Set(ref invertChannel2, value); }
    bool invertChannel2 = true;

    [Display(GroupName = Group, Name = "Invert Channel 3", Description = "第3成分を反転する（RGB=B / HSV=V / HSL=L / YIQ=Q / Lab・Oklab=b）", Order = 3)]
    public bool InvertChannel3 { get => invertChannel3; set => Set(ref invertChannel3, value); }
    bool invertChannel3 = true;

    [Display(GroupName = Group, Name = "Channel 1 強さ", Description = "第1成分をどこまで反転するか（100 % で完全な反転、0 % で元のまま。HSV・HSL の色相は 180°×強さの回転）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount1 { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Channel 2 強さ", Description = "第2成分をどこまで反転するか（100 % で完全な反転、0 % で元のまま）", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount2 { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Channel 3 強さ", Description = "第3成分をどこまで反転するか（100 % で完全な反転、0 % で元のまま）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount3 { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Mix", Description = "反転結果と元の色の混合比", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SaCsinvertProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Amount1, Amount2, Amount3, Mix];
}
