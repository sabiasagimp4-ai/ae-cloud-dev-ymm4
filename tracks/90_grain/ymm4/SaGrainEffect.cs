using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SaGrainYmm4;

/// <summary>粒の土台。値は grain_ffi のスロットと一致させる。</summary>
public enum GrainPreset
{
    [Display(Name = "標準")] Standard = 1,
    [Display(Name = "35mm 低感度（細かい）")] Fine35 = 2,
    [Display(Name = "35mm 高感度（粗い）")] Fast35 = 3,
    [Display(Name = "16mm")] Film16 = 4,
    [Display(Name = "8mm")] Film8 = 5,
    [Display(Name = "デジタルノイズ")] Digital = 6,
    [Display(Name = "65mm（とても細かい）")] Film65 = 7,
    [Display(Name = "スーパー16")] Super16 = 8,
    [Display(Name = "増感現像（荒れたカラー）")] Pushed = 9,
    [Display(Name = "ネガ風（暗い所に多い）")] Negative = 10,
    [Display(Name = "ポジ風（明るい所に多い）")] Reversal = 11,
    [Display(Name = "モノクロ粒 低感度")] MonoFine = 12,
    [Display(Name = "モノクロ粒 高感度")] MonoFast = 13,
    [Display(Name = "モノクロ粒 増感（荒い）")] MonoPushed = 14,
    [Display(Name = "古いフィルム")] Aged = 15,
    [Display(Name = "カメラの高感度")] Camera = 16,
    [Display(Name = "スマホの暗所（色むら）")] Phone = 17,
    [Display(Name = "ビデオテープ")] Tape = 18,
    [Display(Name = "紙のざらつき")] Paper = 19,
    [Display(Name = "砂嵐（とても強い）")] Static = 20,
}

/// <summary>粒の重ね方。値は grain_ffi のスロットと一致させる。</summary>
public enum GrainBlend
{
    [Display(Name = "フィルム")] Film = 1,
    [Display(Name = "乗算")] Multiply = 2,
    [Display(Name = "加算")] Add = 3,
    [Display(Name = "スクリーン")] Screen = 4,
    [Display(Name = "オーバーレイ")] Overlay = 5,
    [Display(Name = "ソフトライト")] SoftLight = 6,
    [Display(Name = "暗い粒だけ")] Darken = 7,
    [Display(Name = "明るい粒だけ")] Lighten = 8,
}

/// <summary>
/// AE の「グレイン（追加）」と同じ考え方のグレイン。プリセットが土台で、
/// ほかの項目はその倍率。描画は grain_ffi.dll（Rust）をプロセス内で呼ぶ。
/// </summary>
[VideoEffect("Sa_grain", ["加工"], ["grain", "グレイン", "フィルム", "ノイズ", "粒子", "film", "noise", "ONMK"], isAviUtlSupported: false)]
public sealed class SaGrainEffect : VideoEffectBase
{
    const string Group = "Sa_grain";
    const string GroupChannel = "Sa_grain チャンネルごと";
    const string GroupColor = "Sa_grain 色";
    const string GroupApply = "Sa_grain かかり方";
    const string GroupMotion = "Sa_grain 動き";

    public override string Label => "Sa_grain";

    [Display(GroupName = Group, Name = "プリセット", Description = "粒の土台。ほかの項目はこれに対する倍率", Order = 0)]
    [EnumComboBox]
    public GrainPreset Preset { get => preset; set => Set(ref preset, value); }
    GrainPreset preset = GrainPreset.Standard;

    [Display(GroupName = Group, Name = "強さ", Description = "粒の濃さ", Order = 1)]
    [AnimationSlider("F1", "%", 0, 300)]
    public Animation Intensity { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "サイズ", Description = "粒の大きさ", Order = 2)]
    [AnimationSlider("F1", "%", 10, 400)]
    public Animation Size { get; } = new(100, 10, 1000);

    [Display(GroupName = Group, Name = "やわらかさ", Description = "0 % で粒の輪郭がはっきり、100 % でぼんやり", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Softness { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "むら", Description = "0 % で均一、100 % で粒が所々に集まってまだらになる", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Clump { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "縦横比", Description = "粒の形。0 で丸、＋で横長、−で縦長", Order = 5)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation Aspect { get; } = new(0, -100, 100);

    [Display(GroupName = GroupChannel, Name = "R 強さ", Description = "R チャンネルの粒の強さ（モノクロでは使わない）", Order = 10)]
    [AnimationSlider("F1", "%", 0, 300)]
    public Animation IntensityR { get; } = new(100, 0, 1000);

    [Display(GroupName = GroupChannel, Name = "G 強さ", Description = "G チャンネルの粒の強さ（モノクロでは使わない）", Order = 11)]
    [AnimationSlider("F1", "%", 0, 300)]
    public Animation IntensityG { get; } = new(100, 0, 1000);

    [Display(GroupName = GroupChannel, Name = "B 強さ", Description = "B チャンネルの粒の強さ（モノクロでは使わない）", Order = 12)]
    [AnimationSlider("F1", "%", 0, 300)]
    public Animation IntensityB { get; } = new(100, 0, 1000);

    [Display(GroupName = GroupChannel, Name = "R サイズ", Description = "R チャンネルの粒のサイズ（モノクロでは使わない）", Order = 13)]
    [AnimationSlider("F1", "%", 10, 300)]
    public Animation SizeR { get; } = new(100, 10, 1000);

    [Display(GroupName = GroupChannel, Name = "G サイズ", Description = "G チャンネルの粒のサイズ（モノクロでは使わない）", Order = 14)]
    [AnimationSlider("F1", "%", 10, 300)]
    public Animation SizeG { get; } = new(100, 10, 1000);

    [Display(GroupName = GroupChannel, Name = "B サイズ", Description = "B チャンネルの粒のサイズ（モノクロでは使わない）", Order = 15)]
    [AnimationSlider("F1", "%", 10, 300)]
    public Animation SizeB { get; } = new(100, 10, 1000);

    [Display(GroupName = GroupColor, Name = "モノクロ", Description = "色の付かない、明るさだけの粒にする", Order = 20)]
    [ToggleSlider]
    public bool Monochrome { get => monochrome; set => Set(ref monochrome, value); }
    bool monochrome;

    [Display(GroupName = GroupColor, Name = "彩度", Description = "粒の色の鮮やかさ", Order = 21)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Saturation { get; } = new(100, 0, 400);

    [Display(GroupName = GroupColor, Name = "色付け", Description = "粒を下の色に寄せる量", Order = 22)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Tint { get; } = new(0, 0, 100);

    [Display(GroupName = GroupColor, Name = "色", Description = "色付けに使う色", Order = 23)]
    [ColorPicker]
    public Color TintColor { get => tintColor; set => Set(ref tintColor, value); }
    Color tintColor = Color.FromRgb(255, 204, 140);

    [Display(GroupName = GroupApply, Name = "合成モード", Description = "粒の重ね方。フィルムは真っ黒と真っ白に粒が乗らない", Order = 30)]
    [EnumComboBox]
    public GrainBlend Blend { get => blend; set => Set(ref blend, value); }
    GrainBlend blend = GrainBlend.Film;

    [Display(GroupName = GroupApply, Name = "シャドウ", Description = "暗い部分に乗る粒の量", Order = 31)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Shadows { get; } = new(100, 0, 400);

    [Display(GroupName = GroupApply, Name = "中間調", Description = "中くらいの明るさの部分に乗る粒の量", Order = 32)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Midtones { get; } = new(100, 0, 400);

    [Display(GroupName = GroupApply, Name = "ハイライト", Description = "明るい部分に乗る粒の量", Order = 33)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Highlights { get; } = new(100, 0, 400);

    [Display(GroupName = GroupApply, Name = "中間点", Description = "どの明るさを中間調とみなすか", Order = 34)]
    [AnimationSlider("F1", "%", 1, 99)]
    public Animation Midpoint { get; } = new(50, 1, 99);

    [Display(GroupName = GroupApply, Name = "元の絵とブレンド", Description = "100 % でグレインあり、0 % で元の絵", Order = 35)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    [Display(GroupName = GroupMotion, Name = "速度", Description = "100 % で毎フレーム粒が替わる。50 % で 2 フレームごと、0 % で止まる", Order = 40)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Speed { get; } = new(100, 0, 1000);

    [Display(GroupName = GroupMotion, Name = "なめらかに変化", Description = "次の粒へ少しずつ変わる（速度を下げたときに効く）", Order = 41)]
    [ToggleSlider]
    public bool Smooth { get => smooth; set => Set(ref smooth, value); }
    bool smooth;

    [Display(GroupName = GroupMotion, Name = "シード", Description = "粒の並びを変える", Order = 42)]
    [AnimationSlider("F0", "", 0, 1000)]
    public Animation Seed { get; } = new(0, 0, 100000);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SaGrainProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() =>
    [
        Intensity, Size, Softness, Clump, Aspect, IntensityR, IntensityG, IntensityB, SizeR, SizeG, SizeB, Saturation, Tint, Shadows, Midtones, Highlights, Midpoint, Mix, Speed, Seed,
    ];
}
