using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace StitchYmm4;

/// <summary>
/// Track 43 Sa_stitch（クロスステッチ刺繍化：各セルを2本の斜め糸の X で描き、
/// 糸の色はセル中心のサンプル、糸の隙間から布が透ける）を YMM4 で動かす
/// 映像エフェクト。描画は AE 版と同一の Rust 実装（stitch_ffi.dll）を
/// プロセス内で直接呼ぶ。.aex のホスティングではないため、ワーカー
/// プロセスは使わない。パラメーターの名前・範囲・既定値は AE 版
/// （stitch_plugin の lib.rs）と一致させる。色（Fabric Color）は YMM4 の
/// 慣例（Sa_voronize の YMM4 版と同じ）に従いキーフレーム対象外の
/// プロパティにする。格子はフレーム左上を原点とする（stitch_ffi の
/// README 参照）。
/// </summary>
[VideoEffect("Sa_stitch", ["加工"], ["stitch", "クロスステッチ", "刺繍", "糸", "ONMK"], isAviUtlSupported: false)]
public sealed class StitchEffect : VideoEffectBase
{
    const string Group = "Sa_stitch";

    public override string Label => "Sa_stitch";

    [Display(GroupName = Group, Name = "Stitch Size", Description = "ステッチ1セルの一辺 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 0)]
    [AnimationSlider("F1", "px", 3, 60)]
    public Animation StitchSize { get; } = new(12, 3, 1000);

    [Display(GroupName = Group, Name = "Thread Thickness", Description = "糸の幅（セルの割合、垂直距離基準）", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation ThreadThickness { get; } = new(38, 0, 100);

    [Display(GroupName = Group, Name = "Relief", Description = "糸の丸みの強さ。0 で平らな糸", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Relief { get; } = new(55, 0, 100);

    [Display(GroupName = Group, Name = "Top Strand Lift", Description = "上にある糸（/）の追加の明るさ。交差部が一本の糸として読めるようになる", Order = 3)]
    [AnimationSlider("F1", "%", 0, 50)]
    public Animation TopStrandLift { get; } = new(12, 0, 100);

    [Display(GroupName = Group, Name = "Fabric Color", Description = "糸の隙間から見える布の色", Order = 4)]
    [ColorPicker]
    public Color FabricColor { get => fabricColor; set => Set(ref fabricColor, value); }
    Color fabricColor = Color.FromRgb(240, 234, 220);

    [Display(GroupName = Group, Name = "Fabric Opacity", Description = "布の不透明度。0 で布が消え、糸だけの overlay になる", Order = 5)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation FabricOpacity { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量。0 で無効（恒等）", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new StitchProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [StitchSize, ThreadThickness, Relief, TopStrandLift, FabricOpacity, Amount];
}
