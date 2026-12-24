using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace DitherYmm4;

/// <summary>
/// Bayer 行列の大きさ。値は AE 版ポップアップの 1 始まりの値と一致させ、
/// そのままネイティブへ渡す（値そのものが行列の次数：1=2x2 … 4=16x16）。
/// </summary>
public enum DitherMatrix
{
    [Display(Name = "2 x 2")] Two = 1,
    [Display(Name = "4 x 4")] Four = 2,
    [Display(Name = "8 x 8")] Eight = 3,
    [Display(Name = "16 x 16")] Sixteen = 4,
}

/// <summary>
/// 何を量子化するか。値は AE 版ポップアップの 1 始まりの値と一致させ、
/// そのままネイティブへ渡す。
/// </summary>
public enum DitherMode
{
    [Display(Name = "RGB")] Rgb = 1,
    [Display(Name = "Luminance")] Luminance = 2,
}

/// <summary>
/// Track 40 Sa_dither（Bayer 順序ディザ）を YMM4 で動かす映像エフェクト。
/// 描画は AE 版と同一の Rust 実装（dither_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（dither_plugin の lib.rs）と一致させる。
/// Matrix / Mode はポップアップと同じ慣例でキーフレーム対象外の enum プロパティにし、
/// GetAnimatables() には入れない。
/// </summary>
[VideoEffect("Sa_dither", ["加工"], ["dither", "ディザ", "Bayer", "ordered dithering", "ONMK"], isAviUtlSupported: false)]
public sealed class DitherEffect : VideoEffectBase
{
    const string Group = "Sa_dither";

    public override string Label => "Sa_dither";

    [Display(GroupName = Group, Name = "Matrix", Description = "Bayer 行列の大きさ。大きいほど細かいスクリーンになる", Order = 0)]
    [EnumComboBox]
    public DitherMatrix Matrix { get => matrix; set => Set(ref matrix, value); }
    DitherMatrix matrix = DitherMatrix.Eight;

    [Display(GroupName = Group, Name = "Levels", Description = "量子化の段数。2 で白黒2値", Order = 1)]
    [AnimationSlider("F0", "", 2, 16)]
    public Animation Levels { get; } = new(2, 2, 64);

    [Display(GroupName = Group, Name = "Mode", Description = "RGB はチャンネルごと、Luminance は色相を保って輝度だけを量子化する", Order = 2)]
    [EnumComboBox]
    public DitherMode Mode { get => mode; set => Set(ref mode, value); }
    DitherMode mode = DitherMode.Rgb;

    [Display(GroupName = Group, Name = "Amount", Description = "原画へのクロスフェード。0 で原画そのもの", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new DitherProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Levels, Amount];
}
