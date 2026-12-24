using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace SaPaintYmm4;

/// <summary>画法モード。値は AE 版のポップアップ値（1 始まり）と一致させる。</summary>
public enum PaintMode
{
    [Display(Name = "Painterly")] Painterly = 1,
    [Display(Name = "Paint Texture")] PaintTexture = 2,
    [Display(Name = "Moments")] Moments = 3,
    [Display(Name = "Artistic Vision")] ArtisticVision = 4,
    [Display(Name = "Impressionism")] Impressionism = 5,
    [Display(Name = "Pointillism")] Pointillism = 6,
    [Display(Name = "Van Gogh")] VanGogh = 7,
    [Display(Name = "Composition")] Composition = 8,
}

/// <summary>
/// Track 84 Sa_paint（画家風ストローク画法の統合：Hertzmann 1998 の
/// Painterly を核に、Fast Paint Texture / Moments / Artistic Vision /
/// Hays &amp; Essa のプリセット 3 種 / Composition の 8 モードを Mode
/// 切替で 1 つにまとめたもの）を YMM4 で動かす映像エフェクト。描画は
/// AE 版と同一の Rust 実装（paint_ffi.dll）をプロセス内で直接呼ぶ。
/// .aex のホスティングではないため、ワーカープロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（paint_plugin の
/// lib.rs）と一致させる。Mode は YMM4 の慣例（Sa_voronize の YMM4 版
/// と同じ）に従いキーフレーム対象外のプロパティにする。ストローク
/// 配置は Seed から決まる決定論的な乱数列で、フレーム状態は持たない
/// ため、時刻パラメーターは無い。エフェクトは入力バッファの寸法
/// から画素スケールを導くため、AE のプレビュー倍率のような換算は
/// 無く、渡したフレームの大きさそのままで描く。
/// </summary>
[VideoEffect("Sa_paint", ["加工"], ["paint", "絵画", "油彩", "painterly", "ONMK"], isAviUtlSupported: false)]
public sealed class SaPaintEffect : VideoEffectBase
{
    const string Group = "Sa_paint";

    public override string Label => "Sa_paint";

    [Display(GroupName = Group, Name = "Stroke Scale", Description = "全モードのブラシ半径・間隔の倍率（1 = プロトタイプの半径）", Order = 0)]
    [AnimationSlider("F2", "", 0.05, 4)]
    public Animation StrokeScale { get; } = new(1, 0.05, 16);

    [Display(GroupName = Group, Name = "Detail", Description = "誤差しきい値の割り算。大きいほど密に細かく描く", Order = 1)]
    [AnimationSlider("F2", "", 0.1, 4)]
    public Animation Detail { get; } = new(1, 0.1, 10);

    [Display(GroupName = Group, Name = "Mix", Description = "描画結果と入力のブレンド。0 で無効（恒等）", Order = 2)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Mix { get; } = new(100, 0, 100);

    [Display(GroupName = Group, Name = "Relief", Description = "Paint Texture モードのインパスト（絵具の凹凸）の強さ", Order = 3)]
    [AnimationSlider("F2", "", 0, 3)]
    public Animation Relief { get; } = new(1, 0, 10);

    [Display(GroupName = Group, Name = "Swirl", Description = "Van Gogh モードの渦の強さ（方向場の回転振幅の倍率）", Order = 4)]
    [AnimationSlider("F2", "", 0, 3)]
    public Animation Swirl { get; } = new(1, 0, 4);

    [Display(GroupName = Group, Name = "Seed", Description = "ストローク配置の乱数列の種ずらし。同じ画像・同じ種では常に同じ絵になる", Order = 5)]
    [AnimationSlider("F0", "", 0, 999)]
    public Animation Seed { get; } = new(0, -100000, 100000);

    [Display(GroupName = Group, Name = "Mode", Description = "画法（Painterly = Hertzmann 1998、Paint Texture = 厚塗りの凹凸、Moments = モーメント楕円、Artistic Vision = メディア軸ハッチ、Impressionism / Pointillism / Van Gogh = Hays & Essa プリセット、Composition = 領域別描画）", Order = 6)]
    [EnumComboBox]
    public PaintMode Mode { get => mode; set => Set(ref mode, value); }
    PaintMode mode = PaintMode.Painterly;

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new SaPaintProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [StrokeScale, Detail, Mix, Relief, Swirl, Seed];
}
