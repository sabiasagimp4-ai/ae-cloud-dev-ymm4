using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace FastsharpYmm4;

/// <summary>
/// Track 86 Sa_fastsharp（超高速アンシャープマスク）を YMM4 で動かす映像エフェクト。
/// ぼかしを「3 回のボックスブラーの重ね」で近似したガウスぼかしにしているため、
/// Radius を上げても処理コストが増えないのが特徴。
/// 出力 = 入力 + Amount ×（入力 − ぼかし）。Threshold は Photoshop 式の
/// ハードゲート（|delta| がしきい値以下の画素は無変更）。
/// 描画は AE 版と同一の Rust 実装（fastsharp_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（fastsharp_plugin の lib.rs）と一致させる。
/// チェックボックスは YMM4 の慣例に従いキーフレーム対象外のプロパティにする。
/// </summary>
[VideoEffect("Sa_fastsharp", ["加工"], ["fastsharp", "アンシャープ", "シャープ", "unsharp", "sharpen", "ONMK"], isAviUtlSupported: false)]
public sealed class FastsharpEffect : VideoEffectBase
{
    const string Group = "Sa_fastsharp";

    public override string Label => "Sa_fastsharp";

    [Display(GroupName = Group, Name = "Amount", Description = "シャープネスの強さ（%）", Order = 0)]
    [AnimationSlider("F1", "%", 0, 400)]
    public Animation Amount { get; } = new(100, 0, 400);

    [Display(GroupName = Group, Name = "Radius", Description = "ぼかしの半径（px）。ガウス σ = Radius / 2。大きくしても処理は重くならない", Order = 1)]
    [AnimationSlider("F1", "px", 0, 50)]
    public Animation Radius { get; } = new(2, 0, 50);

    [Display(GroupName = Group, Name = "Threshold", Description = "ゲート幅（0〜255 レベル）。|delta| がこれ以下の画素は変更しない", Order = 2)]
    [AnimationSlider("F0", "", 0, 255)]
    public Animation Threshold { get; } = new(0, 0, 255);

    [Display(GroupName = Group, Name = "Luminance Only", Description = "オン: 輝度（Rec.709）の差分だけを RGB に等しく適用。オフ: チャンネルごとの差分", Order = 3)]
    [ToggleSlider]
    public bool LuminanceOnly { get => luminanceOnly; set => Set(ref luminanceOnly, value); }
    bool luminanceOnly = true;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new FastsharpProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Amount, Radius, Threshold];
}
