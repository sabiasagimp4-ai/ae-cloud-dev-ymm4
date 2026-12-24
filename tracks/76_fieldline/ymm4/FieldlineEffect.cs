using System.ComponentModel.DataAnnotations;
using YukkuriMovieMaker.Commons;
using YukkuriMovieMaker.Controls;
using YukkuriMovieMaker.Exo;
using YukkuriMovieMaker.Player.Video;
using YukkuriMovieMaker.Plugin.Effects;

namespace FieldlineYmm4;

/// <summary>
/// Track 76 Sa_fieldline（画像のエッジから作った方向場に沿って絵を梳く
/// フローフィールド移流。シルエットの引き伸ばし、フローグロー、LIC 線画も
/// 同じ場で駆動する）を YMM4 で動かす映像エフェクト。元々は著者自身の
/// YMM4 エフェクト Sa_FieldLine（C# + HLSL）で、AE 移植（Track 76）の
/// Rust 実装（fieldline_ffi.dll）をプロセス内で直接呼ぶ形で戻ってきたもの。
/// .aex のホスティングではないため、ワーカー プロセスは使わない。
/// パラメーターの名前・範囲・既定値は AE 版（fieldline_plugin の lib.rs）と
/// 一致させる。パラメーターは全てスライダー（色・ポップアップなし）なので
/// 全て <c>Animation</c> でキーフレーム対応する。場はフレーム全体の統計から
/// 決まるため、処理は常にアイテムフレーム全体に対して行われる。
/// </summary>
[VideoEffect("Sa_fieldline", ["加工"], ["fieldline", "フローフィールド", "流線", "ONMK"], isAviUtlSupported: false)]
public sealed class FieldlineEffect : VideoEffectBase
{
    const string Group = "Sa_fieldline";

    public override string Label => "Sa_fieldline";

    [Display(GroupName = Group, Name = "Strength", Description = "場に沿って絵を引きずる強さ", Order = 0)]
    [AnimationSlider("F1", "%", 0, 200)]
    public Animation Strength { get; } = new(60, 0, 1000);

    [Display(GroupName = Group, Name = "Radius", Description = "場の拡散半径（エッジの向きを広げる範囲）。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 1)]
    [AnimationSlider("F1", "px", 8, 600)]
    public Animation Radius { get; } = new(150, 1, 4000);

    [Display(GroupName = Group, Name = "Flow Length", Description = "歩行の長さ（引きずりの到達距離）。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 2)]
    [AnimationSlider("F1", "px", 0, 600)]
    public Animation FlowLength { get; } = new(140, 0, 4000);

    [Display(GroupName = Group, Name = "Curvature", Description = "歩行の曲がり具合（場の渦への追随）", Order = 3)]
    [AnimationSlider("F1", "%", 0, 500)]
    public Animation Curvature { get; } = new(100, 0, 2000);

    [Display(GroupName = Group, Name = "Swirl", Description = "方向場全体の回転（±100% = ±90°）", Order = 4)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation Swirl { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Attract", Description = "エッジ強度の高い方への引き寄せ（負で反発）", Order = 5)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation Attract { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Edge Threshold", Description = "エッジとして扱う信頼度の下限", Order = 6)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation EdgeThreshold { get; } = new(10, 0, 100);

    [Display(GroupName = Group, Name = "Smoothness", Description = "方向場の滑らかさ", Order = 7)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Smoothness { get; } = new(40, 0, 100);

    [Display(GroupName = Group, Name = "Detail Scale", Description = "エッジの細かさ（マルチスケール勾配のオクターブ中心）", Order = 8)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation DetailScale { get; } = new(50, 0, 100);

    [Display(GroupName = Group, Name = "Stretch", Description = "シルエットの引き伸ばし量（エッジ側の色を下流へ伝播させる）", Order = 9)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Stretch { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Stretch Gate", Description = "引き伸ばしを適用する優先度の下限", Order = 10)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation StretchGate { get; } = new(35, 0, 100);

    [Display(GroupName = Group, Name = "Stretch Width", Description = "引き伸ばし優先度のブラー幅。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 11)]
    [AnimationSlider("F1", "px", 0, 64)]
    public Animation StretchWidth { get; } = new(0, 0, 256);

    [Display(GroupName = Group, Name = "Stretch Pick", Description = "引き伸ばしで色を拾う基準距離。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 12)]
    [AnimationSlider("F1", "px", 0, 32)]
    public Animation StretchPick { get; } = new(4, 0, 128);

    [Display(GroupName = Group, Name = "Stretch Swirl", Description = "引き伸ばし方向の回転（±100% = ±90°）", Order = 13)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation StretchSwirl { get; } = new(0, -100, 100);

    [Display(GroupName = Group, Name = "Stretch Decay", Description = "引き伸ばし伝播スコアの減衰", Order = 14)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation StretchDecay { get; } = new(60, 0, 100);

    [Display(GroupName = Group, Name = "Stretch Jitter", Description = "引き伸ばし優先度へのノイズ揺らぎ", Order = 15)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation StretchJitter { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Line Draw", Description = "LIC 線画（場に沿った値ノイズの線）の量", Order = 16)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation LineDraw { get; } = new(0, 0, 100);

    // 既定値は AE ホストが未操作のスライダへ実際に渡す値に合わせる。
    // AE の float スライダ既定値は f32 の dephault を経由するため、
    // Line Grain = 1.4 は 1.399999976158142 として届く（fieldline_ffi の
    // README 参照）。ここでも同じ値を既定にし、未操作時の描画を
    // AE 版とビット単位で一致させる。
    [Display(GroupName = Group, Name = "Line Grain", Description = "線画ノイズの粒の大きさ。AE 版ではダウンスケール倍率で拡縮されるが、こちらは常時フル解像度のため無倍率", Order = 17)]
    [AnimationSlider("F2", "px", 0.3, 8)]
    public Animation LineGrain { get; } = new(1.399999976158142, 0.1, 64);

    [Display(GroupName = Group, Name = "Line Density", Description = "線画の密度の倍率", Order = 18)]
    [AnimationSlider("F1", "%", 0, 300)]
    public Animation LineDensity { get; } = new(100, 0, 1000);

    [Display(GroupName = Group, Name = "Glow", Description = "フローグロー（場に沿ったハイライトの LIC、スクリーン合成）の量", Order = 19)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Glow { get; } = new(0, 0, 400);

    [Display(GroupName = Group, Name = "Shade", Description = "振幅差による陰影付けの倍率", Order = 20)]
    [AnimationSlider("F1", "%", -100, 100)]
    public Animation Shade { get; } = new(0, -400, 400);

    [Display(GroupName = Group, Name = "Chroma", Description = "チャネルごとの歩数のずれ（色収差的な分離）", Order = 21)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation Chroma { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Preserve Original", Description = "元画像へのブレンド戻し", Order = 22)]
    [AnimationSlider("F1", "%", 0, 100)]
    public Animation PreserveOriginal { get; } = new(0, 0, 100);

    [Display(GroupName = Group, Name = "Steps", Description = "歩行の歩数予算。到達距離は Flow Length で決まり、Steps はその分割数。個数なので解像度では拡縮されない", Order = 23)]
    [AnimationSlider("F0", "", 8, 512)]
    public Animation Steps { get; } = new(192, 8, 512);

    public override IEnumerable<string> CreateExoVideoFilters(int keyFrameIndex, ExoOutputDescription exoOutputDescription) => [];

    public override IVideoEffectProcessor CreateVideoEffect(IGraphicsDevicesAndContext devices) => new FieldlineProcessor(devices, this);

    protected override IEnumerable<IAnimatable> GetAnimatables() => [Strength, Radius, FlowLength, Curvature, Swirl, Attract, EdgeThreshold, Smoothness, DetailScale, Stretch, StretchGate, StretchWidth, StretchPick, StretchSwirl, StretchDecay, StretchJitter, LineDraw, LineGrain, LineDensity, Glow, Shade, Chroma, PreserveOriginal, Steps];
}
