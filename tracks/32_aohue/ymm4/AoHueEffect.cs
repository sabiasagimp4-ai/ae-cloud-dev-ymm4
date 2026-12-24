using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AoHueYmm4;

/// <summary>出力モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum AoHueOutputMode
{
    [Display(Name = "Composite")] Composite = 1,
    [Display(Name = "Lines")] Lines = 2,
    [Display(Name = "Lines Inverted")] LinesInverted = 3,
}

/// <summary>RGB の符号化。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum AoHueRgbEncoding
{
    [Display(Name = "sRGB")] SRgb = 1,
    [Display(Name = "Linear sRGB")] LinearSRgb = 2,
}

/// <summary>
/// Track 32 AoHue（線画が密な場所ほど色のクロマを持ち上げるイラスト的擬似 AO）を
/// YMM4 で動かす映像エフェクト。描画は AE 版と同一の Rust 実装（aohue_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（aohue_plugin の lib.rs）と一致させる。
/// ポップアップ 2 つとチェックボックスは YMM4 の慣例（Sa_voronize の YMM4 版と同じ）
/// に従いキーフレーム対象外のプロパティにする。
/// 線検出と cavity はフレーム全体で決まるため、AE ではレイヤー全体が母集団だが、
/// こちらではアイテムのフレームが母集団になる（aohue_ffi の README 参照）。
/// </summary>
[VideoEffect("AoHue", ["加工"], ["aohue", "擬似AO", "ambient occlusion", "線画", "ONMK"], isAviUtlSupported: false)]
public sealed class AoHueEffect : VideoEffectBase
{
    const string Group = "AoHue";

    public override string Label => "AoHue";

    [Display(GroupName = Group, Name = "Amount", Description = "クロマ持ち上げの強さ。0 で無効（恒等）", Order = 0)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Amount { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Radius", Description = "cavity ブラー（窪みマスク）の広がり。描画画素単位で、AE 版でもダウンスケールで拡縮されない", Order = 1)]
    [AnimationSlider("F1", "px", 0, 128)]
    public Animation Radius { get; } = new(24, 0, 512);

    [Display(GroupName = Group, Name = "Contrast", Description = "cavity マスクのガンマ（mask^(1/Contrast)）。大きいほど窪みが濃く出る", Order = 2)]
    [AnimationSlider("F2", "", 0.1, 4)]
    public Animation Contrast { get; } = new(1, 0.1, 10);

    [Display(GroupName = Group, Name = "Output Mode", Description = "合成結果／マスク表示（Lines）／その反転", Order = 3)]
    [EnumComboBox]
    public AoHueOutputMode OutputMode { get => outputMode; set => Set(ref outputMode, value); }
    AoHueOutputMode outputMode = AoHueOutputMode.Composite;

    [Display(GroupName = Group, Name = "Invert Lines", Description = "勾配の明るい側を線として検出する", Order = 4)]
    [ToggleSlider]
    public bool InvertLines { get => invertLines; set => Set(ref invertLines, value); }
    bool invertLines = false;

    [Display(GroupName = Group, Name = "Line Threshold", Description = "線として拾う勾配の敷居（内部では ×0.03 の DoG カットオフ）", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation LineThreshold { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "RGB Encoding", Description = "入力の符号化。Linear sRGB では格納値がリニアとして扱われる", Order = 6)]
    [EnumComboBox]
    public AoHueRgbEncoding RgbEncoding { get => rgbEncoding; set => Set(ref rgbEncoding, value); }
    AoHueRgbEncoding rgbEncoding = AoHueRgbEncoding.SRgb;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AoHueProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Amount, Radius, Contrast, LineThreshold];
}
