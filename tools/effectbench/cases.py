"""Every parameter pattern the effect benchmark measures.

Per effect: the defaults, every value of every popup and checkbox, and
both ends of every numeric parameter that a user would plausibly set.
Slots follow tracks/<track>/crates/<name>_ffi/README.md.
"""

W, H = 1920, 1080


def one(slot, label, *values):
    """One parameter at each of `values`, the rest at their defaults."""
    return [(f"{label}={v:g}", {slot: float(v)}) for v in values]


def popup(slot, label, names, base=None, skip=()):
    """Every entry of a popup (1-based); `base` is set along with it."""
    return [
        (f"{label}={n}", {**(base or {}), slot: float(i)})
        for i, n in enumerate(names, 1)
        if n not in skip
    ]


def combo(label, **slots):
    return [(label, {int(k[1:]): float(v) for k, v in slots.items()})]


SAIDO_SPACES = (
    "YIQ CIELAB HSV RGB XYZ HSL HSI HWB YUV YDbDr YCbCr601 YCbCr709 YCbCr2020 YCoCg xyY "
    "LCh(ab) CIELUV LCh(uv) Oklab Oklch LMS ICtCp Jzazbz LinearRGB CMY"
).split()
SIKIITI_MODES = [f"mode{i}" for i in range(1, 16)]

# Effects that keep a table from one frame to the next while the settings it
# depends on stay the same, and a slot value that makes the table another one
# (the picture's size does it as well in 26 and 84). They are also timed
# without a fitting table: "the first frame after a change".
KEEPS = {"26_stringart": {}, "28_powerblur": {0: 3.7}, "84_paint": {}}

EFFECTS = {
    "04_color_kuwahara": (
        "color_kuwahara",
        [100, 6, 6, 6, 6, 6, 6, 6, 15, 2, 4, 1, 1, 0],
        popup(12, "Window", ["Square", "Circle", "Anisotropic"], skip=("Square",))
        + popup(11, "View", ["Result", "SizeMap"], skip=("Result",))
        + one(0, "SizeScale", 0, 50, 300)
        + popup(12, "SizeScale=300,Window", ["Square", "Circle", "Anisotropic"], {0: 300}, ("Square",))
        + one(8, "ColorThreshold", 0, 100)
        + one(9, "SizeSmoothing", 0, 32)
        + combo("Sharpness=0,Circle", s10=0, s12=2)
        + combo("Sharpness=16,Circle", s10=16, s12=2)
        + combo("Sharpness=16,Anisotropic", s10=16, s12=3)
        + combo("sizes 2..24", s1=2, s2=4, s3=8, s4=12, s5=16, s6=20, s7=24)
        + combo("sizes 2..24,Circle", s1=2, s2=4, s3=8, s4=12, s5=16, s6=20, s7=24, s12=2)
        + combo("sizes 2..24,Anisotropic", s1=2, s2=4, s3=8, s4=12, s5=16, s6=20, s7=24, s12=3)
        + popup(12, "Aspect=50,Window", ["Square", "Circle", "Anisotropic"], {13: 50}),
    ),
    "05_channel_kuwahara": (
        "channel_kuwahara",
        [1, 3, 6, 9, 100, 1, 4, 1, 0],
        [
            (f"{sn},{wn}", {0: s, 5: w})
            for s, sn in enumerate(["RGB", "YCbCr", "Lab"], 1)
            for w, wn in enumerate(["Square", "Circle", "Anisotropic"], 1)
            if (s, w) != (1, 1)
        ]
        + popup(7, "View", ["Result", "Ch1", "Ch2", "Ch3"], skip=("Result",))
        + one(4, "SizeScale", 0, 200)
        + combo("SizeScale=200,Circle", s4=200, s5=2)
        + combo("SizeScale=200,Anisotropic", s4=200, s5=3)
        + combo("Sharpness=0,Circle", s6=0, s5=2)
        + combo("Sharpness=16,Circle", s6=16, s5=2)
        + combo("Size=0/0/0", s1=0, s2=0, s3=0)
        + combo("Size=40/40/40", s1=40, s2=40, s3=40)
        + popup(5, "Aspect=50,Window", ["Square", "Circle", "Anisotropic"], {8: 50}),
    ),
    "06_vector_warp": (
        "vector_warp",
        [8, 1.5, 4, 0, 0, 1, 0, 0, 0, 0, 1, 100, 1, 1, 0, 100, 0, 1, 0, 1, 4, 1, 0, 50, 50, 0, 0,
         100, 0, 100, 100, 2, 0, 0, 50, 50, 0, 2, 2, 50, 0, 0, 0, 0, 4, 1, 3, 4, 15, 1.5, 100, 0, 1,
         0, 250, 3, 0, 0, 360, 100, 0, 0, 100],
        one(0, "Posterize", 2, 32)
        + one(1, "Smoothness", 0, 10)
        + one(2, "MinRegion", 0, 50)
        + one(3, "PuckerBloat", -50, 50)
        + one(4, "Decimate", 50, 100)
        + popup(5, "PathType", ["Smooth", "Polygon"], skip=("Smooth",))
        + one(6, "OutlineWidth", 4)
        + popup(10, "View", ["Result", "Paths", "Overlay"], skip=("Result",))
        + one(11, "Level", 0, 50)
        + combo("GapFill=Transparent,Pucker=50", s12=2, s3=50)
        + popup(13, "MergePaths", ["Off", "Add", "Subtract", "Intersect", "Exclude"], skip=("Off",))
        + combo("Trim 20-80 Simultaneously", s14=20, s15=80)
        + combo("Trim 20-80 Individually", s14=20, s15=80, s17=2)
        + popup(19, "Offset=6,Join", ["Miter", "Round", "Bevel"], {18: 6})
        + one(18, "Offset", -6)
        + combo("Repeater x5 Below", s21=5, s25=60, s28=10, s31=1)
        + combo("Repeater x5 Above", s21=5, s25=60, s28=10, s31=2)
        + one(32, "RoundCorners", 20)
        + one(33, "Twist", 90)
        + popup(38, "Wiggle=10,Points", ["Corner", "Smooth"], {36: 10})
        + popup(45, "ZigZag=10,Points", ["Corner", "Smooth"], {43: 10})
        + one(46, "MinWidth", 0, 10)
        + one(47, "Denoise", 0, 8)
        + one(48, "KeepLines", 0, 50)
        + one(49, "EdgeSmoothing", 0, 3)
        + one(50, "GradientFill", 0)
        + one(51, "EdgeSnap", 3)
        + popup(52, "SizeScaling", ["Layer", "Fixed"], skip=("Layer",))
        + combo("Turbulence=100,Complexity=1", s53=100, s55=1)
        + combo("Turbulence=100,Complexity=6", s53=100, s55=6)
        + one(57, "PolarWarp", 100)
        + one(62, "CentroidScale", 150),
    ),
    "07_sa_svdrank": (
        "sa_svdrank",
        [1, 20, 90, 1, 0, 1, 100, 1],
        one(1, "Rank", 1, 5, 100, 400)
        + [(f"Energy={e}", {0: 2, 2: e}) for e in (50, 90, 99)]
        + popup(3, "Channels", ["RGB", "Luma", "SideBySide"], skip=("RGB",))
        + one(4, "Center", 1)
        + popup(5, "View", ["Result", "Residual", "ComponentK", "SingularValues"], skip=("Result",))
        + one(6, "Mix", 0, 50)
        + popup(7, "Alpha", ["Keep", "Decompose"], skip=("Keep",)),
    ),
    "08_sa_inshou": (
        "sa_inshou",
        [10, 2.5, 100, 50, 80, 30, 15, 35, 10, 1, 0, 1, 100, 80, 50, 0],
        one(0, "Size", 2, 5, 30, 60)
        + one(1, "Length", 1, 6)
        + one(2, "Density", 0, 50)
        + one(3, "Detail", 0, 100)
        + one(4, "Follow", 0, 100)
        + one(6, "Jitter", 0, 90)
        + one(7, "Split", 0, 100)
        + one(8, "Lightness", 0, 100)
        + combo("Animate,Frame=7", s10=1, s15=7)
        + one(12, "Mix", 0, 50)
        + one(13, "Flatten", 0, 100)
        + one(14, "Texture", 0, 100),
    ),
    "09_sa_saido": (
        "sa_saido",
        [2, 100, 1],
        popup(0, "Sat=150,Space", SAIDO_SPACES, {1: 150})
        + popup(2, "Sat=150,Gamma", ["sRGB", "Linear", "Rec709", "Gamma2.2", "Gamma2.4"], {1: 150}, ("sRGB",))
        + one(1, "Saturation", 0, 400),
    ),
    "12_lic": (
        "lic",
        [3, 6, 12, 20, 100, 1, 100, 2, 0, 100],
        popup(0, "Texture", ["Noise", "Image", "NoiseOnImage"], skip=("NoiseOnImage",))
        + one(4, "LengthScale", 0, 50, 400)
        + one(5, "GrainSize", 0.5, 8)
        + one(6, "Contrast", 0, 400)
        + one(7, "FlowSmoothing", 0, 20)
        + one(9, "Mix", 0, 50),
    ),
    "13_l0_gradient": (
        "l0_gradient",
        [0.002, 0.01, 0.04, 100],
        one(3, "LambdaScale", 0, 10, 1000)
        + combo("Lambda equal 0.01", s0=0.01, s1=0.01, s2=0.01)
        + combo("Lambda R only", s1=0, s2=0),
    ),
    "15_anamorphic": (
        "anamorphic",
        [0.74, 0.55, 55, 0.45, 1.8 / 7],
        one(0, "Threshold", 0, 2)
        + one(1, "StreakIntensity", 0, 3)
        + one(2, "StreakLength", 0, 10, 200)
        + one(3, "BokehIntensity", 0, 3)
        + one(4, "BokehAspect", 0, 1),
    ),
    "16_spectral": (
        "spectral",
        [1.6, 50, 50],
        one(0, "Dispersion", 0, 0.3, 6, 20) + combo("Center 0/0", s1=0, s2=0) + combo("Center 100/30", s1=100, s2=30),
    ),
    "17_astigmatism": (
        "astigmatism",
        [100, 45, 4.5, 50, 50],
        one(0, "Amount", 0, 50, 200)
        + one(1, "Focus", 0, 100)
        + one(2, "Blur", 0, 1, 30)
        + combo("Center 10/20", s3=10, s4=20),
    ),
    "19_petzval": (
        "petzval",
        [100, 100, 50, 50],
        one(0, "Swirl", 0, 200) + one(1, "Blur", 0, 200) + combo("Center 10/20", s2=10, s3=20),
    ),
    "26_stringart": (
        "stringart",
        [2400, 180, 0.145, 0, 50, 50, 100, 1],
        popup(7, "Mode", ["FullFrame", "Circle"], skip=("FullFrame",))
        + one(0, "Lines", 0, 500, 6000)
        + one(1, "Pins", 24, 360)
        + one(2, "Opacity", 0.05, 0.5)
        + one(3, "Mix", 50, 100)
        + combo("Circle,Pins=360,Lines=6000", s7=2, s1=360, s0=6000)
        + combo("Circle,Radius=50", s7=2, s6=50),
    ),
    "27_abstraction": (
        "abstraction",
        [3, 1, 0.7, 100],
        one(0, "Smooth", 0, 1, 5, 10) + one(1, "Quantize", 0.25, 2) + one(2, "Edge", 0, 1.5) + one(3, "Mix", 0, 50),
    ),
    "28_powerblur": (
        "powerblur",
        [3, 9, 100],
        one(0, "Exponent", -4, -1, 0, 1, 2, 4) + one(1, "Radius", 1, 3, 20, 32) + one(2, "Mix", 0, 50),
    ),
    "29_stippling": (
        "stippling",
        [13000, 3000, 1, 1.1, 100],
        one(0, "Points", 0, 2000, 50000)
        + one(1, "EdgePoints", 0, 20000)
        + one(2, "DotSize", 0.5, 3)
        + one(3, "Contrast", 0.5, 3)
        + one(4, "Mix", 0, 50),
    ),
    "30_sketchlines": (
        "sketchlines",
        [1, 1, 2, 100, 100],
        one(0, "Density", 0, 0.3, 3)
        + one(1, "MaxLength", 0.3, 3)
        + one(2, "PenWidth", 0.5, 8)
        + one(3, "Directionality", 0, 50)
        + one(4, "Mix", 0, 50),
    ),
    "31_centroidblur": (
        "centroidblur",
        [30, 8, 1, 100, 100],
        one(0, "Radius", 0, 5, 120)
        + one(1, "Iterations", 1, 32)
        + one(2, "Strength", 0, 5)
        + one(3, "EdgePin", 0)
        + one(4, "Mix", 0, 50),
    ),
    "32_aohue": (
        "aohue",
        [100, 24, 1, 1, 0, 50, 1],
        popup(3, "Output", ["Composite", "Lines", "LinesInverted"], skip=("Composite",))
        + one(4, "InvertLines", 1)
        + popup(6, "Encoding", ["sRGB", "Linear"], skip=("sRGB",))
        + one(0, "Amount", 0, 400)
        + one(1, "Radius", 0, 4, 200)
        + one(2, "Contrast", 0.5, 4)
        + one(5, "LineThreshold", 0, 100),
    ),
    "33_crosschroma": (
        "crosschroma",
        [20, 90, 8, 1, 2, 3, 1, 1, 100, 1, 1, 3, 1, 2, 0, 0, 0, 2, 1, 100],
        popup(3, "Routing", ["Forward", "Backward", "SwapRG", "SwapGB", "SwapBR", "Luminance", "Custom"], skip=("Forward",))
        + popup(10, "Modulation", ["Remaining", "Driver", "Self", "Luminance", "None", "Custom"], skip=("Remaining",))
        + one(14, "InvertMod", 1)
        + one(0, "Intensity", 0, 200)
        + one(2, "Steps", 1, 64)
        + one(7, "EdgeRadius", 0, 16)
        + one(9, "EdgeGamma", 0.5, 2)
        + one(15, "Blur", 100)
        + one(16, "Morphology", -100, 100)
        + combo("Blur=100,FilterRadius=16", s15=100, s17=16)
        + combo("Morphology=100,FilterRadius=16", s16=100, s17=16)
        + one(18, "Iterations", 0, 4)
        + one(19, "Mix", 0, 50),
    ),
    "34_displaceedge": (
        "displaceedge",
        [1.5, 40, 1, 48, 46, 60.00000238418579, 4, 220, 100, 34.99999940395355, 16, 50, 100, 0,
         55.000001192092896, 55, 0, 0, 1, 1, 0],
        popup(18, "Output", ["Composite", "FlowDirection", "StrengthMask"], skip=("Composite",))
        + popup(19, "Quality", ["Standard", "Fast"], skip=("Standard",))
        + one(0, "DetectionScale", 0, 8)
        + one(1, "Threshold", 0, 200)
        + one(2, "Contrast", 0.5, 4)
        + one(3, "Radius", 0, 8, 200)
        + one(4, "Strength", 0, 200)
        + one(5, "Turbulence", 0, 100)
        + one(6, "TurbDetail", 1, 8)
        + one(9, "Dispersion", 0, 200)
        + one(10, "DispersionSteps", 3, 64)
        + one(14, "Iridescence", 0, 100)
        + one(20, "Frame", 30),
    ),
    "35_voronize": (
        "voronize",
        [24, 0, 24, 24, 100, 1, 1, 1, 0, 0, 100, 1, 100, 10, 10, 1, 0, 0, 0, 0, 100, 0, 1, 100, 50, 0],
        [
            (f"Density={dn},Sample={sn}", {7: d, 6: s})
            for d, dn in enumerate(["Uniform", "Luminance", "Saturation", "Hue", "EdgeDetect"], 1)
            for s, sn in enumerate(["Center", "ApproxAverage"], 1)
            if (d, s) != (1, 1)
        ]
        + popup(22, "Output", ["Image", "Borders", "Distance", "Seeds"], skip=("Image",))
        + one(0, "CellSize", 4, 120)
        + combo("Independent 60x12", s1=1, s2=60, s3=12)
        + one(4, "Jitter", 0)
        + one(8, "InvertMap(Luminance)", 1)[:0]
        + combo("InvertMap,Density=Luminance", s8=1, s7=2)
        + one(16, "EdgeWidth", 2, 8)
        + combo("EdgeWidth=2,HardEdge", s16=2, s21=1)
        + combo("EdgeWidth=2,ShowOutline=0", s16=2, s15=0)
        + combo("EdgeWidth=2,CornerSmooth=0", s16=2, s24=0)
        + combo("EdgeWidth=2,CornerSmooth=100", s16=2, s24=100)
        + one(23, "Amount", 0, 50)
        + one(25, "CropToSource", 1),
    ),
    "36_coolblur": (
        "coolblur",
        [1, W / 2, H / 2, 200, 300, 0, 0, 0.5, 0.10000000149011612, 0.20000000298023224, 20, 0, 30,
         0.80000001192092896, 0, 25, 1, 0, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1],
        [
            (f"{fn},{qn}", {0: f, 18: q})
            for f, fn in enumerate(["Linear", "Radial", "Depth", "Uniform"], 1)
            for q, qn in enumerate(["Fast", "Balanced", "High"], 1)
            if (f, q) != (1, 2)
        ]
        + one(6, "Invert", 1)
        + one(10, "MaxRadius", 0, 5, 60)
        + one(11, "BokehEdge", -100, 100)
        + one(12, "HighlightBoost", 0, 100)
        + one(14, "BokehEmphasis", 100)
        + one(15, "Dispersion", 0, 200)
        + one(16, "Anamorphic", 0.5, 2)
        + one(17, "ShowFocusMap", 1)
        + one(28, "EdgeRepeat", 0)
        + one(29, "LinearLight", 0)
        + combo("Disperse colours mixed", s19=1, s20=0.5, s21=0, s22=0.2, s23=1, s24=0.4, s25=0.3, s26=0, s27=1),
    ),
    "37_stepprint": (
        "stepprint",
        [3, 3, 1, 2, 1, 0, 0, 0, 0, 0, 1, 10, 0, 0, 0, 0],
        popup(2, "Method", ["Average", "BlendModes", "AbsDifference"], skip=("Average", "BlendModes"))
        + popup(3, "Blend", [f"blend{i}" for i in range(1, 16)], {2: 2})
        + popup(4, "Blend,Stack", ["PastOnTop", "BaseOnTop"], {2: 2}, ("PastOnTop",))
        + one(1, "Shutter", 1, 12, 24)
        + combo("Shutter=12,BlendModes", s1=12, s2=2)
        + combo("Shutter=12,AbsDifference", s1=12, s2=3)
        + one(5, "Decay", 50)
        + one(7, "Jitter", 100)
        + popup(10, "Threshold=50,Target", ["Bright", "Dark"], {9: 50})
        + one(12, "ShakePosition", 20)
        + one(13, "ShakeRotation", 10)
        + one(14, "ShakeZoom", 10)
        + combo("Shake all,Shutter=12", s1=12, s12=20, s13=10, s14=10)
        # How the host calls it besides the full window (see bench.py).
        + combo("Missing past,Shutter=12", s1=12)
        + combo("In place")
        + combo("In place,AbsDifference", s2=3)
        + combo("In place,Threshold=50", s9=50)
        + combo("In place,Shake all", s12=20, s13=10, s14=10)
        + combo("In place,not held", s15=1),
    ),
    "38_sikiiti": (
        "sikiiti",
        [2, 50, 1, 1, 1, 0],
        popup(0, "Mode", SIKIITI_MODES, skip=("mode2",)) + one(1, "Threshold", 0, 100) + one(5, "Invert", 1),
    ),
    "40_dither": (
        "dither",
        [3, 2, 1, 100],
        [
            (f"{mn},{on}", {0: m, 2: o})
            for m, mn in enumerate(["2x2", "4x4", "8x8", "16x16"], 1)
            for o, on in enumerate(["RGB", "Luminance"], 1)
            if (m, o) != (3, 1)
        ]
        + one(1, "Levels", 8, 64)
        + one(3, "Amount", 0, 50),
    ),
    "41_halftone": (
        "halftone",
        [1, 8, 45, 1, 1, 0, 0, 0, 1, 1, 1, 100],
        [
            (f"{sn},{cn}", {0: s, 4: c})
            for s, sn in enumerate(["Dot", "Line", "Cross", "Square"], 1)
            for c, cn in enumerate(["Luminance", "RGB"], 1)
            if (s, c) != (1, 1)
        ]
        + one(1, "CellSize", 2, 40)
        + one(2, "Angle", 0)
        + one(3, "Softness", 0, 4)
        + one(11, "Amount", 0, 50),
    ),
    "43_stitch": (
        "stitch",
        [12, 38, 55, 12, 240 / 255, 234 / 255, 220 / 255, 100, 100],
        one(0, "StitchSize", 3, 60)
        + one(1, "Thickness", 10, 100)
        + one(2, "Relief", 0, 100)
        + one(3, "TopLift", 0, 100)
        + one(7, "FabricOpacity", 0, 50)
        + one(8, "Amount", 0, 50),
    ),
    "44_weave": (
        "weave",
        [18, 12, 45, 50, 100],
        one(0, "StripWidth", 2, 100)
        + one(1, "Gap", 0, 40)
        + one(2, "Depth", 0, 100)
        + one(3, "StripOffset", 0, 100)
        + one(4, "Amount", 0, 50),
    ),
    "45_hexpixel": (
        "hexpixel",
        [16, 6, 100],
        one(1, "Sides", 3, 4, 5, 7, 8, 12, 32) + one(0, "CellSize", 1, 4, 80) + one(2, "Amount", 0, 50),
    ),
    "48_toon": (
        "toon",
        [4, 15, 120, 25, 15, 0, 0, 0, 100],
        one(0, "Levels", 2, 12)
        + one(1, "BandSoftness", 0, 100)
        + one(2, "Saturation", 0, 200)
        + one(3, "EdgeThreshold", 0, 100)
        + one(4, "EdgeSoftness", 0, 100)
        + one(8, "Amount", 0, 50),
    ),
    "49_xdog": (
        "xdog",
        [1, 97, 72, 18, 0, 0, 0, 1, 1, 1, 100, 100],
        one(0, "LineScale", 0.3, 5, 20)
        + one(1, "Sharpness", 0, 100)
        + one(2, "Threshold", 0, 150)
        + one(3, "Falloff", 0, 200)
        + one(10, "PaperOpacity", 0, 50)
        + one(11, "Amount", 0, 50),
    ),
    "65_repeat": (
        "repeat",
        [5, 60, 0, 0, 100, W / 2, H / 2, 100, 100, 1, 2],
        [
            (f"Rot=10,Scale=90,{sn},{pn}", {3: 10, 4: 90, 9: s, 10: p})
            for s, sn in enumerate(["Behind", "InFront"], 1)
            for p, pn in enumerate(["Nearest", "Bilinear"], 1)
        ]
        + popup(9, "Stacking", ["Behind", "InFront"], skip=("Behind",))
        + popup(10, "Sampling", ["Nearest", "Bilinear"], skip=("Bilinear",))
        + one(0, "Copies", 1, 64)
        + one(1, "OffsetX", 0.5)
        + combo("Opacity 100->0", s7=100, s8=0)
        + combo("Copies=64,Rot=5,Scale=97,Opacity 100->0", s0=64, s3=5, s4=97, s8=0),
    ),
    "66_subdiv": (
        "subdiv",
        [1, 16, 6, 4, 2, 1, 0, 0, 0, 0, 100],
        popup(0, "DetailFrom", ["Luminance", "Saturation", "Alpha"], skip=("Luminance",))
        + popup(4, "Output", ["Flat", "Outlined", "Wireframe", "SourceWithGrid"], skip=("Outlined",))
        + one(1, "Threshold", 0, 40)
        + one(2, "MinCell", 1, 32)
        + one(3, "Depth", 0, 8)
        + one(5, "BorderWidth", 0, 4)
        + one(9, "Gap", 4)
        + one(10, "Amount", 0, 50),
    ),
    "67_attractor": (
        "attractor",
        [1, -2, -2, -1.2000000476837158, 2, W / 2, H / 2, 300, 0, 24, 2, 1, 100, 1, 100],
        [
            (f"{an},{on}", {0: a, 13: o})
            for a, an in enumerate(["DeJong", "Clifford", "Svensson", "FractalDream"], 1)
            for o, on in enumerate(["Warped", "Streaks", "FlowField", "DisplacementMap"], 1)
            if (a, o) != (1, 1)
        ]
        + popup(11, "ModulateBy", ["None", "Brightness", "Darkness", "Saturation", "Alpha"], skip=("None",))
        + one(7, "Scale", 50, 2000)
        + one(8, "RotateFlow", 45)
        + one(9, "Steps", 0, 100)
        + one(10, "StepSize", 0.5, 8)
        + one(14, "Amount", 0, 50),
    ),
    "75_trimesh": (
        "trimesh",
        [2000, 1, 100, 50, 50, 15, 0, 1, 1, 0, 0, 0, 0, 100],
        popup(7, "ColorSpace", ["RGB", "OKLab"], skip=("RGB",))
        + popup(8, "Output", ["Flat", "Wireframe", "FlatWireframe"], skip=("Flat",))
        + one(0, "Triangles", 100, 8000, 30000)
        + one(1, "Detail", 0, 4)
        + one(2, "EdgeImportance", 0, 200)
        + one(3, "LumaImportance", 0, 200)
        + one(4, "ColorImportance", 0, 200)
        + one(5, "Uniform", 0, 100)
        + one(6, "Random", 100)
        + one(13, "Amount", 0, 50),
    ),
    "76_fieldline": (
        "fieldline",
        [60, 150, 140, 100, 0, 0, 10, 40, 50, 0, 35, 0, 4, 0, 60, 0, 0, 1.399999976158142, 100, 0, 0, 0, 0, 192],
        one(0, "Strength", 0, 200)
        + one(1, "Radius", 8, 600)
        + one(2, "FlowLength", 0, 600)
        + one(3, "Curvature", 0, 500)
        + one(4, "Swirl", 50)
        + one(5, "Attract", 50)
        + one(6, "EdgeThreshold", 0, 50)
        + one(7, "Smoothness", 0, 100)
        + one(8, "DetailScale", 0, 100)
        + one(9, "Stretch", 100)
        + combo("Stretch=100,Width=16", s9=100, s11=16)
        + combo("Stretch=100,Pick=32", s9=100, s12=32)
        + combo("Stretch=100,Swirl=50", s9=100, s13=50)
        + combo("Stretch=100,Jitter=100", s9=100, s15=100)
        + one(16, "LineDraw", 100)
        + combo("LineDraw=100,Grain=8", s16=100, s17=8)
        + one(19, "Glow", 100)
        + one(20, "Shade", 100)
        + one(21, "Chroma", 100)
        + one(22, "Preserve", 50)
        + one(23, "Steps", 32, 512),
    ),
    "82_coherence_diffusion": (
        "cohdiffusion",
        [250, 0.15, 0.001, 0.001, 1, 4, 100],
        one(0, "Iterations", 0, 10, 50)
        + combo("Iter=50,TimeStep=0.25", s0=50, s1=0.25)
        + combo("Iter=50,Coherence=0.01", s0=50, s2=0.01)
        + combo("Iter=50,MinDiffusion=0.1", s0=50, s3=0.1)
        + combo("Iter=50,GradientSigma=0.1", s0=50, s4=0.1)
        + combo("Iter=50,GradientSigma=5", s0=50, s4=5)
        + combo("Iter=50,Integration=0", s0=50, s5=0)
        + combo("Iter=50,Integration=20", s0=50, s5=20)
        + combo("Iter=50,Mix=50", s0=50, s6=50),
    ),
    "84_paint": (
        "paint",
        [1, 1, 100, 1, 1, 0, 1],
        popup(6, "Mode", ["Painterly", "PaintTexture", "Moments", "ArtisticVision", "Impressionism",
                          "Pointillism", "VanGogh", "Composition"], skip=("Painterly",))
        + one(0, "StrokeScale", 0.5, 4)
        + one(1, "Detail", 0.3, 4)
        + one(2, "Mix", 0, 50)
        + combo("PaintTexture,Relief=0", s6=2, s3=0)
        + combo("PaintTexture,Relief=3", s6=2, s3=3)
        + combo("VanGogh,Swirl=0", s6=7, s4=0)
        + combo("VanGogh,Swirl=3", s6=7, s4=3),
    ),
    "85_csinvert": (
        "csinvert",
        [1, 1, 1, 1, 100, 100, 100, 100],
        popup(0, "Space", ["RGB", "HSV", "HSL", "YIQ", "CIELAB", "Oklab"], skip=("RGB",))
        + popup(0, "Ch1 only,Space", ["RGB", "HSV", "HSL", "YIQ", "CIELAB", "Oklab"], {2: 0, 3: 0})
        + popup(0, "Strength=50,Space", ["RGB", "HSV", "HSL", "YIQ", "CIELAB", "Oklab"], {5: 50, 6: 50, 7: 50})
        + one(4, "Mix", 0, 50),
    ),
    "86_fastsharp": (
        "fastsharp",
        [100, 2, 0, 1],
        one(1, "Radius", 0, 8, 50)
        + one(0, "Amount", 0, 400)
        + one(2, "Threshold", 10)
        + one(3, "LuminanceOnly", 0)
        + combo("Radius=50,LuminanceOnly=0", s1=50, s3=0)
        + combo("Threshold=10,LuminanceOnly=0", s2=10, s3=0),
    ),
    "87_anaflare": (
        "anaflare",
        [55, 100, 55, 100, 100, 180, 5],
        one(0, "Threshold", 0, 100)
        + one(1, "Intensity", 0, 300)
        + one(2, "StreakLength", 0, 100)
        + one(3, "StreakIntensity", 0, 200)
        + one(4, "GhostIntensity", 0, 200)
        + one(5, "Squeeze", 100, 300)
        + one(6, "Sources", 0, 32),
    ),
    "88_hatching": (
        "hatching",
        [1, 0, 0, 1],
        popup(3, "Mode", ["Ink", "ColourPrint"], skip=("Ink",))
        + one(0, "Scale", 0.25, 4)
        + one(1, "Misregistration", 8)
        + combo("ColourPrint,Misregistration=8", s3=2, s1=8)
        + combo("ColourPrint,Scale=4", s3=2, s0=4),
    ),
    "90_grain": (
        "grain",
        [1, 100, 100, 0, 0, 100, 100, 100, 100, 100, 100, 0, 100, 0, 1, 0.8, 0.55, 1, 100, 100, 100, 50, 0,
         0, 0, 100, 0, 0, 0],
        popup(0, "Preset", [f"p{i}" for i in range(1, 21)], skip=("p1",))
        + popup(17, "Blend", ["Film", "Multiply", "Add", "Screen", "Overlay", "SoftLight", "DarkOnly", "LightOnly"], skip=("Film",))
        + one(1, "Strength", 0, 300)
        + one(2, "Size", 50, 400)
        + one(3, "Softness", 100)
        + one(4, "Aspect", -100, 100)
        + combo("ChannelSize 50/100/200", s8=50, s9=100, s10=200)
        + one(11, "Mono", 1)
        + one(12, "Saturation", 0, 200)
        + one(13, "Tint", 100)
        + combo("Shadows=0,Highlights=200", s18=0, s20=200)
        + one(21, "Midpoint", 20)
        + combo("Smooth,Time=0.5", s23=1, s22=0.5)
        + one(25, "BlendWithOriginal", 0, 50)
        + one(28, "Clump", 100),
    ),
}


def cases(track):
    """[(pattern name, full parameter list)], defaults first."""
    _, defaults, patterns = EFFECTS[track]
    out = [("default", [float(v) for v in defaults])]
    for name, slots in patterns:
        params = [float(v) for v in defaults]
        for slot, value in slots.items():
            params[slot] = float(value)
        out.append((name, params))
    return out
