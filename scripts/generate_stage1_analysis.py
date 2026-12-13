"""Analyze all 29 PLE dev trajectories and generate Stage 1 figures."""
from __future__ import annotations

import json
import pathlib
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def classify_domain(task_id: str) -> str:
    t = task_id.lower()
    if any(k in t for k in ("backfeed", "cable", "conveyance", "division-26", "takeoff", "permission-to-operate", "pre-application", "solar")):
        return "Electrical / Grid"
    if any(k in t for k in ("cooling", "heat-rejection", "fire-", "les-mesh", "mep-routing")):
        return "Mechanical / Thermal / CFD"
    if any(k in t for k in ("diaphragm", "eor-", "footing", "shoring", "roof-deck", "fill-compaction", "frame-extension")):
        return "Structural / Geotech"
    return "Civil / BIM / Site"


def load_stats():
    manifest = json.loads((ARTIFACTS / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for tid, info in sorted(manifest["tasks"].items()):
        tpath = ARTIFACTS / tid / "trajectory.json"
        steps = 0
        tool_calls = 0
        bash_errs = 0
        if tpath.is_file():
            tdata = json.loads(tpath.read_text(encoding="utf-8"))
            step_list = tdata.get("steps") or []
            steps = len(step_list)
            for s in step_list:
                for tc in s.get("tool_calls") or []:
                    tool_calls += 1
                obs = (s.get("observation") or {}).get("results") or []
                for o in obs:
                    txt = str(o.get("content") or "")
                    if "Traceback" in txt or "Error:" in txt or "No such file" in txt:
                        bash_errs += 1
        rows.append({
            "task_id": tid,
            "domain": classify_domain(tid),
            "reward": float(info.get("reward", 0.0)),
            "steps": steps,
            "tool_calls": tool_calls,
            "bash_errs": bash_errs,
            "files_count": len(info.get("files") or {}),
        })
    return rows


def make_arch_figure():
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)

    ax.text(0.4, 6.0, "M6 Verified Engineering Harness: Closed-Loop Architecture", color="#f8fafc", fontsize=17, fontweight="bold")
    ax.text(0.4, 5.65, "General-Purpose Physical Engineering Verification Layer (ple_tools/engineering_verify.py + harness.py)", color="#94a3b8", fontsize=10.5)

    boxes = [
        (0.5, 3.0, 2.3, 2.1, "#38bdf8", "1. Task & Record\nIngestion", "• Standards / Permits\n• Drawings / BOM / Specs\n• Discipline Constraints\n• Unit Normalization"),
        (3.4, 3.0, 2.4, 2.1, "#a78bfa", "2. Engineering\nSynthesis", "• Calculations & Sizing\n• Code Compliance Audit\n• Multi-Artifact Drafts\n• Traceable Citations"),
        (6.4, 3.0, 2.5, 2.1, "#34d399", "3. Deterministic\nVerify Gate", "• Artifact Existence\n• Physics / Unit Bounds\n• Zero-Trust Assertions\n• Cross-File Consistency"),
        (9.5, 3.0, 2.1, 2.1, "#fbbf24", "4. Verified\nDeliverable", "• Auditable Report\n• Failure-Free Output\n• Bounded Cost\n• Reproducible"),
    ]
    for x, y, w, h, col, title, body in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15", linewidth=2, edgecolor=col, facecolor="#111827")
        ax.add_patch(rect)
        ax.text(x + 0.15, y + h - 0.35, title, color=col, fontsize=11.5, fontweight="bold", va="top")
        ax.text(x + 0.15, y + h - 1.05, body, color="#e2e8f0", fontsize=9.2, va="top", linespacing=1.45)

    for x1, x2 in ((2.88, 3.32), (5.88, 6.32), (8.98, 9.42)):
        ax.annotate("", xy=(x2, 4.05), xytext=(x1, 4.05), arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=2.2))

    # Feedback arrow from Verify Gate back to Synthesis (curves cleanly downward)
    ax.annotate("", xy=(4.6, 2.95), xytext=(7.65, 2.95),
                arrowprops=dict(arrowstyle="->", color="#f87171", lw=2.2, connectionstyle="arc3,rad=-0.28"))
    ax.text(6.12, 2.18, "Fail -> Auto-Repair Loop (bounded retries)", color="#f87171", fontsize=9.8, fontweight="bold", ha="center", va="center")

    bottom = patches.FancyBboxPatch((0.5, 0.30), 11.1, 1.50, boxstyle="round,pad=0.08,rounding_size=0.15", linewidth=1.5, edgecolor="#334155", facecolor="#0f172a")
    ax.add_patch(bottom)
    ax.text(0.7, 1.55, "Core Principle: Separate Deliverable Synthesis from Deterministic Verification", color="#38bdf8", fontsize=10.5, fontweight="bold")
    ax.text(0.7, 1.15, "• Catches missing artifacts, broken ZIP/DOCX/IFC schemas, and unit anomalies before emission.\n• Domain-agnostic primitives verified across Electrical, Mechanical/CFD, Structural, and Civil tasks.", color="#cbd5e1", fontsize=8.8, linespacing=1.45)

    out = FIG_DIR / "1_architecture_diagram.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_score_cost_figure(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    palette = {
        "Electrical / Grid": "#38bdf8",
        "Mechanical / Thermal / CFD": "#fbbf24",
        "Structural / Geotech": "#34d399",
        "Civil / BIM / Site": "#a78bfa",
    }
    for dom, col in palette.items():
        sub = [r for r in rows if r["domain"] == dom]
        ax1.scatter([r["tool_calls"] for r in sub], [r["reward"] for r in sub], c=col, label=f"{dom} (n={len(sub)})", s=75, alpha=0.9, edgecolors="#0b1120")
    ax1.axhline(sum(r["reward"] for r in rows) / len(rows), color="#f87171", linestyle="--", lw=1.4, label=f"Mean Reward = {sum(r['reward'] for r in rows)/len(rows):.3f}")
    ax1.set_title("29 Dev Tasks: Reward vs. Tool-Call Effort", color="#f8fafc", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("Trajectory Tool Calls (Proxy for Compute/Latency)", color="#cbd5e1")
    ax1.set_ylabel("Task Reward (0.0 - 1.0)", color="#cbd5e1")
    ax1.set_ylim(-0.08, 1.08)
    ax1.grid(True, color="#1e293b", linestyle=":")
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="lower right")

    doms = list(palette.keys())
    means = [sum(r["reward"] for r in rows if r["domain"] == d) / max(1, sum(1 for r in rows if r["domain"] == d)) for d in doms]
    bars = ax2.barh([d.replace(" / ", "\n") for d in doms], means, color=[palette[d] for d in doms], height=0.55)
    for b, m in zip(bars, means):
        ax2.text(m + 0.02, b.get_y() + b.get_height() / 2, f"{m:.3f}", va="center", color="#f8fafc", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, 1.12)
    ax2.set_title("Mean Dev Reward by Engineering Domain (n=29)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("Mean Reward", color="#cbd5e1")
    ax2.grid(True, axis="x", color="#1e293b", linestyle=":")

    plt.tight_layout()
    out = FIG_DIR / "2_score_vs_cost.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_failure_figure(rows):
    cats = Counter()
    for r in rows:
        if r["files_count"] == 0:
            cats["Missing Output Artifact\n(Empty Deliverables)"] += 1
        elif r["reward"] < 0.5:
            cats["Technical / Calculation\nDeficit (Reward < 0.5)"] += 1
        elif r["reward"] < 0.85:
            cats["Partial Rubric Miss\n(0.5 <= Reward < 0.85)"] += 1
        else:
            cats["High-Compliance Pass\n(Reward >= 0.85)"] += 1
    zero_tasks = [r["task_id"] for r in rows if r["reward"] == 0.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    labels = list(cats.keys())
    vals = list(cats.values())
    colors = ["#34d399", "#38bdf8", "#fbbf24", "#f87171"][:len(labels)]
    # Sort descending
    paired = sorted(zip(labels, vals), key=lambda x: x[1], reverse=True)
    labels = [p[0] for p in paired]
    vals = [p[1] for p in paired]
    bars = ax1.barh(range(len(labels)), vals, color=["#38bdf8", "#fbbf24", "#34d399", "#f87171"][:len(labels)], height=0.55)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=9.5, color="#e2e8f0")
    ax1.invert_yaxis()
    for b, v in zip(bars, vals):
        ax1.text(v + 0.25, b.get_y() + b.get_height() / 2, str(v), va="center", color="#f8fafc", fontweight="bold")
    ax1.set_xlim(0, max(vals) + 2.5)
    ax1.set_title("Dev-Split Outcomes (29 Tasks)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("Number of Tasks", color="#cbd5e1")
    ax1.grid(True, axis="x", color="#1e293b", linestyle=":")

    ax2.axis("off")
    ax2.set_title("Observed Root Causes & M6 Gates", color="#f8fafc", fontsize=12.5, fontweight="bold")
    summary_lines = [
        f"• Total Dev Tasks Analyzed: {len(rows)}",
        f"• Zero-Reward Tasks (n={len(zero_tasks)}): {', '.join(zero_tasks[:3])}" + ("..." if len(zero_tasks) > 3 else ""),
        f"• Mean Steps / Task: {sum(r['steps'] for r in rows)/len(rows):.1f}   |   Mean Tool Calls: {sum(r['tool_calls'] for r in rows)/len(rows):.1f}",
        "",
        "Mitigations Added in m6-ple-verified-harness:",
        "1. Mandatory Artifact Presence & Non-Empty Archive Gate",
        "   -> Prevents 0.0-reward empty-submission exits (e.g. foundation-strategy).",
        "2. Numerical & Engineering Unit Sanity Check",
        "   -> Flags out-of-bounds quantities, NaN/Inf, and missing units.",
        "3. Structured Deliverable Completeness Check",
        "   -> Verifies required DOCX/XLSX/IFC/ZIP outputs before turn close.",
    ]
    ax2.text(0.03, 0.92, "\n".join(summary_lines), color="#cbd5e1", fontsize=10, va="top", linespacing=1.55)

    plt.tight_layout()
    out = FIG_DIR / "3_dev_failure_breakdown.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_cover(rows):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.axis("off")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.2)

    ax.text(0.7, 6.1, "M6 Verified Engineering Harness", color="#38bdf8", fontsize=30, fontweight="bold")
    ax.text(0.7, 5.45, "Closed-Loop Physical Verification & Failure-Driven Attribution for PLE", color="#f8fafc", fontsize=18)
    mean_r = sum(r["reward"] for r in rows) / len(rows)
    high_pass = sum(1 for r in rows if r["reward"] >= 0.8)
    stats_box = patches.FancyBboxPatch((0.7, 2.2), 11.4, 2.5, boxstyle="round,pad=0.1,rounding_size=0.2", linewidth=2, edgecolor="#334155", facecolor="#111827")
    ax.add_patch(stats_box)
    ax.text(1.1, 4.25, f"Dev Split Baseline: {len(rows)} Tasks  |  Mean Reward: {mean_r:.3f}  |  High-Score (>=0.8): {high_pass}/{len(rows)}", color="#34d399", fontsize=14, fontweight="bold")
    ax.text(1.1, 3.55, "• General-Purpose Engineering Verification: Deliverable Schema + Unit/Bound Audit + Zero-Trust Gate", color="#e2e8f0", fontsize=12.5)
    ax.text(1.1, 3.00, "• Built on Official PLE Submission Template (google-cloud/claude-opus-5-5, kit validate PASS)", color="#e2e8f0", fontsize=12.5)
    ax.text(1.1, 2.45, "• Public Open-Source Repository: https://github.com/jason-xhy/m6-ple-verified-harness", color="#a78bfa", fontsize=12.5)

    ax.text(0.7, 1.1, "Google Kaggle Physical Engineering's Last Exam (Stage 1 Submission)  ·  Author: Hongyu Xie", color="#94a3b8", fontsize=11.5)
    out = FIG_DIR / "cover_media_gallery.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    rows = load_stats()
    make_arch_figure()
    make_score_cost_figure(rows)
    make_failure_figure(rows)
    make_cover(rows)
    summary = {
        "n_tasks": len(rows),
        "mean_reward": round(sum(r["reward"] for r in rows) / len(rows), 4),
        "zero_reward_tasks": [r["task_id"] for r in rows if r["reward"] == 0.0],
        "empty_file_tasks": [r["task_id"] for r in rows if r["files_count"] == 0],
        "high_score_ge_0_8": sum(1 for r in rows if r["reward"] >= 0.8),
        "mean_steps": round(sum(r["steps"] for r in rows) / len(rows), 2),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in rows) / len(rows), 2),
    }
    print(json.dumps(summary, indent=2))
