using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace AstigmatismYmm4;

/// <summary>
/// Track 17 Astigmatism（非点収差レンズのサジタル／メリディオナル焦点分離：
/// 焦点リングの内側は接線方向、外側は半径方向にボケが伸びる）を YMM4 で
/// 動かす映像エフェクト。描画は AE 版と同一の Rust 実装
/// （astigmatism_ffi.dll）をプロセス内で直接呼ぶ。.aex のホスティングでは
/// ないため、ワーカー プロセスは使わない。パラメーターの名前・範囲・
/// 既定値は AE 版（astigmatism_plugin の lib.rs）と一致させる。
/// Center X / Y は AE 版自体がフレーム寸法に対する割合（%）の独立した
/// スライダー（有効範囲はフレーム外まで届く）なので、YMM4 版も % のまま
/// 保持し、プロセッサは変換せずネイティブへ渡す。
/// 全パラメーターがスカラーなので全てキーフレーム対応。
/// </summary>
[VideoEffect("Astigmatism", ["加工"], ["astigmatism", "非点収差", "レンズ", "ボケ", "ONMK"], isAviUtlSupported: false)]
public sealed class AstigmatismEffect : VideoEffectBase
{
    const string Group = "Astigmatism";

    public override string Label => "Astigmatism";

    [Display(GroupName = Group, Name = "Amount", Description = "試作のブレンド強さに対する割合。0 で無効（入力そのまま）", Order = 0)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Amount { get; } = new(100, 0, 200);

    [Display(GroupName = Group, Name = "Focus", Description = "焦点リングの位置（中心から最遠角までの正規化半径に対する %）。リングの内側は接線方向、外側は半径方向のボケ", Order = 1)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Focus { get; } = new(45, 0, 100);

    [Display(GroupName = Group, Name = "Blur", Description = "極座標ブラーの σ（極座標サンプル単位。半径サンプルは 1 px 間隔）。AE 版でもダウンスケールで拡縮されないため、プレビューとの差は無い", Order = 2)]
    [AnimationSlider("F1", "", 0, 20)]
    public Animation Blur { get; } = new(4.5, 0, 100);

    [Display(GroupName = Group, Name = "Center X", Description = "極座標展開の中心の横位置（アイテムフレーム幅に対する割合）。AE 版と同じくフレーム外（−1000〜2000%）にも置ける", Order = 3)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterX { get; } = new(50, -1000, 2000);

    [Display(GroupName = Group, Name = "Center Y", Description = "極座標展開の中心の縦位置（アイテムフレーム高さに対する割合）", Order = 4)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation CenterY { get; } = new(50, -1000, 2000);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new AstigmatismProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Amount, Focus, Blur, CenterX, CenterY];
}
