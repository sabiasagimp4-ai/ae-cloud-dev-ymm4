using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace HexpixelYmm4;

/// <summary>
/// Track 45 Sa_hexpixel（多角形モザイク：3/4/6 辺は厳密タイリング、それ以外は
/// 六角格子への N 角形スタンプ＋コーナー隙間セル。各タイルはセルのサンプル点の
/// 色で一色に塗る）を YMM4 で動かす映像エフェクト。描画は AE 版と同一の
/// Rust 実装（hexpixel_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカープロセスは使わない。パラメーターの名前・範囲・既定値は
/// AE 版（hexpixel_plugin の lib.rs）と一致させる。全パラメーターがスカラー
/// （Sides は AE 版と同じ整数スライダー）なので全てキーフレーム対応。
/// 格子はフレーム左上を原点とする（hexpixel_ffi の README 参照）。
/// </summary>
[VideoEffect("Sa_hexpixel", ["加工"], ["hexpixel", "モザイク", "六角形", "多角形", "タイル", "ONMK"], isAviUtlSupported: false)]
public sealed class HexpixelEffect : VideoEffectBase
{
    const string Group = "Sa_hexpixel";

    public override string Label => "Sa_hexpixel";

    [Display(GroupName = Group, Name = "Cell Size", Description = "セルの一辺 px。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 0)]
    [AnimationSlider("F1", "px", 1, 80)]
    public Animation CellSize { get; } = new(16, 1, 1000);

    [Display(GroupName = Group, Name = "Sides", Description = "タイルの辺数。3=三角形・4=正方形・6=六角形の厳密タイリング、それ以外は六角格子へのスタンプ型モザイク。AE 版と同じ整数スライダー", Order = 1)]
    [AnimationSlider("F0", "", 3, 12)]
    public Animation Sides { get; } = new(6, 3, 32);

    [Display(GroupName = Group, Name = "Amount", Description = "元画像との合成量（premultiplied 空間で補間）。0 で無効（恒等）、100 で全面モザイク", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Amount { get; } = new(100, 0, 100);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new HexpixelProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [CellSize, Sides, Amount];
}
