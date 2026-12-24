using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SubdivYmm4;

/// <summary>詳細チャンネル。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SubdivDetailFrom
{
    [Display(Name = "Luminance")] Luminance = 1,
    [Display(Name = "Saturation")] Saturation = 2,
    [Display(Name = "Alpha")] Alpha = 3,
}

/// <summary>リーフの描き方。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum SubdivOutput
{
    [Display(Name = "Flat")] Flat = 1,
    [Display(Name = "Outlined")] Outlined = 2,
    [Display(Name = "Wireframe")] Wireframe = 3,
    [Display(Name = "Source With Grid")] SourceWithGrid = 4,
}

/// <summary>
/// Track 66 Sa_subdiv（再帰四分木分割：絵の情報量が多い場所だけ正方形を
/// 細かく割っていく階層モザイク）を YMM4 で動かす映像エフェクト。描画は
/// AE 版と同一の Rust 実装（subdiv_ffi.dll）をプロセス内で直接呼ぶ。.aex の
/// ホスティングではないため、ワーカープロセスは使わない。パラメーターの
/// 名前・範囲・既定値は AE 版（subdiv_plugin の lib.rs）と一致させる。
/// ポップアップ 2 つと色（Border Color）は YMM4 の慣例（Sa_voronize の
/// YMM4 版と同じ）に従いキーフレーム対象外のプロパティにする。
/// ルート格子はフレーム左上を原点とする（subdiv_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_subdiv", ["加工"], ["subdiv", "四分木", "モザイク", "分割", "ONMK"], isAviUtlSupported: false)]
public sealed class SubdivEffect : VideoEffectBase
{
    const string Group = "Sa_subdiv";

    public override string Label => "Sa_subdiv";

    [Display(GroupName = Group, Name = "Detail From", Description = "分割の判断に使う詳細チャンネル", Order = 0)]
    [EnumComboBox]
    public SubdivDetailFrom DetailFrom { get => detailFrom; set => Set(ref detailFrom, value); }
    SubdivDetailFrom detailFrom = SubdivDetailFrom.Luminance;

    [Display(GroupName = Group, Name = "Threshold", Description = "詳細チャンネルの標準偏差がこれ（% 表示、内部では ×0.5）を超えたセルを分割する", Order = 1)]
    [AnimationSlider("F1", "%", 0, 40)]
    public Animation Threshold { get; } = new(16, 0, 100);

    [Display(GroupName = Group, Name = "Min Cell", Description = "分割の最小セル px。結果の細かさそのもの。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 2)]
    [AnimationSlider("F0", "px", 1, 32)]
    public Animation MinCell { get; } = new(6, 1, 512);

    [Display(GroupName = Group, Name = "Depth", Description = "分割の深さ。ルートは Min Cell × 2^Depth で、512 px を超える分は自動で浅くなる。個数なので解像度では拡縮されない", Order = 3)]
    [AnimationSlider("F0", "", 0, 6)]
    public Animation Depth { get; } = new(4, 0, 8);

    [Display(GroupName = Group, Name = "Output", Description = "ベタ塗り／枠付きベタ塗り／枠だけ／元画像に格子を重ねる", Order = 4)]
    [EnumComboBox]
    public SubdivOutput Output { get => output; set => Set(ref output, value); }
    SubdivOutput output = SubdivOutput.Outlined;

    [Display(GroupName = Group, Name = "Border Width", Description = "リーフの枠の太さ px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 5)]
    [AnimationSlider("F2", "px", 0, 4)]
    public Animation BorderWidth { get; } = new(1, 0, 32);

    [Display(GroupName = Group, Name = "Border Color", Description = "枠の色", Order = 6)]
    [ColorPicker]
    public Color BorderColor { get => borderColor; set => Set(ref borderColor, value); }
    Color borderColor = Colors.Black;

    [Display(GroupName = Group, Name = "Gap", Description = "各リーフを内側へ食べる量 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 7)]
    [AnimationSlider("F2", "px", 0, 8)]
    public Animation Gap { get; } = new(0, 0, 64);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 8)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SubdivProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Threshold, MinCell, Depth, BorderWidth, Gap, Amount];
}
