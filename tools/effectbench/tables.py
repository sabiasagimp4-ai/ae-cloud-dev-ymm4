#!/usr/bin/env python3
"""Writes the speed tables from bench.py's JSON.

    tables.py results.json [README track numbers...]

docs/speed.md gets a summary and every pattern of every effect;
tracks/*/README.md get their own table between the speed markers.
"""
import json
import re
import statistics
import sys
from pathlib import Path

import cases

ROOT = Path(__file__).resolve().parents[2]
BEGIN, END = "<!-- speed:begin -->", "<!-- speed:end -->"
HOW = """1920×1080 の写真（`docs/images/original.jpg`）1 枚を BGRA8 で処理した時間（ms、中央値）。
BGRA8 と内部形式の変換を含む DLL 呼び出し全体の時間で、AMD EPYC 9V74（Linux、CPU 0・1 に固定）の 2 スレッドで計測。
倍率は「旧 Rust ÷ 新 Rust」。各パターンで BGRA8 と RGBA32F の計 7 入力を旧版とバイト比較。"""


def ms(v):
    return f"{v:.2f}"


def table(rows):
    out = ["| パターン | 旧 Rust | Blood | 新 Rust | 倍率 |", "|---|--:|--:|--:|--:|"]
    for r in rows:
        name = "既定値" if r["case"] == "default" else r["case"].replace("|", "\\|")
        blood = ms(r["blood"]) if "blood" in r else "-"
        out.append(f"| {name} | {ms(r['old'])} | {blood} | {ms(r['new'])} | **{r['old'] / r['new']:.2f}×** |")
    return "\n".join(out)


def gmean(rows):
    return statistics.geometric_mean(r["old"] / r["new"] for r in rows)


def summary(results):
    out = ["| エフェクト | 旧 Rust | Blood | 新 Rust | 倍率（既定値） | 全パターンの倍率（最小〜最大、幾何平均） |",
           "|---|--:|--:|--:|--:|--:|"]
    for track, rows in results.items():
        d = rows[0]
        x = [r["old"] / r["new"] for r in rows]
        blood = ms(d["blood"]) if "blood" in d else "-"
        out.append(f"| [{track}](#{track}) | {ms(d['old'])} | {blood} | {ms(d['new'])} | **{x[0]:.2f}×** "
                   f"| {min(x):.2f}〜{max(x):.2f}×、{gmean(rows):.2f}×（{len(rows)}） |")
    return "\n".join(out)


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    results = {t: data[t] for t in cases.EFFECTS if t in data}
    rows = [r for v in results.values() for r in v]
    doc = [
        "# 速度（書き直し前と後）\n",
        "計測済みのエフェクトについて、計算の中心を Rust → [Blood](../blood/README.md) → Rust と書き直した前後の比較です。\n",
        HOW + "\n",
        "- **旧 Rust**: 書き直し前（コミット `0b223c4`）",
        "- **Blood**: 旧 Rust の重い計算だけを Blood 版に差し替えたもの（設計の途中段階。配布はしない）",
        "- **新 Rust**: その設計を Rust に戻したもの。配布する DLL はこれ\n",
        "GPU に対応したエフェクトは、GPU が無いときの CPU 計算を測っています（GPU のシェーダーは変えていません）。\n",
        "## まとめ\n",
        f"{len(results)} エフェクト、{len(rows)} パターン。倍率の幾何平均は {gmean(rows):.2f}×。\n",
        summary(results) + "\n",
    ]
    for track, r in results.items():
        doc += [f"## {track}\n", table(r) + "\n"]
        if len(sys.argv)>2 and track.split("_")[0] not in sys.argv[2:]:
            continue
        readme = ROOT / "tracks" / track / "README.md"
        text = readme.read_text() if readme.exists() else f"# {track}\n"
        block = f"{BEGIN}\n## 速度（書き直し前と後）\n\n{HOW}\n\n{table(r)}\n{END}"
        if BEGIN in text:
            text = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S)
        else:
            text = text.rstrip("\n") + "\n\n" + block + "\n"
        readme.write_text(text)
    (ROOT / "docs/speed.md").write_text("\n".join(doc))


if __name__ == "__main__":
    main()
