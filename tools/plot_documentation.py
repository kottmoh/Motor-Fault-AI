"""Generate the technical architecture and selective prediction chart."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DARK = "#142842"
BLUE = "#2864ab"
TEAL = "#087f84"
ORANGE = "#bd671f"
SLATE = "#62758b"


def architecture():
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 13), ylim=(0, 7.2))
    ax.axis("off")
    ax.text(.35, 6.78, "Motor fault intelligence | system architecture",
            fontsize=22, fontweight="bold", color=DARK)
    ax.text(.35, 6.42, "Synthetic vibration benchmark • reproducible offline training and inference",
            fontsize=12, color=SLATE)

    def box(x, y, w, h, title, note, color):
        fill = {"blue": "#edf4fc", "teal": "#e7f5f4", "orange": "#fff2e5", "gray": "#f0f3f6"}[color]
        ink = {"blue": BLUE, "teal": TEAL, "orange": ORANGE, "gray": SLATE}[color]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.025,rounding_size=.10",
                                    facecolor=fill, edgecolor=ink, lw=1.5))
        ax.text(x+w/2, y+h*.68, title, ha="center", va="center", fontsize=11,
                fontweight="bold", color=DARK)
        ax.text(x+w/2, y+h*.32, note, ha="center", va="center", fontsize=10, color=DARK)

    def arrow(x1,y1,x2,y2, style="-|>"):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,
                                    mutation_scale=13, linewidth=1.5,color=SLATE))

    box(.35,4.62,2.8,1.25,"Motor simulator","80 motor identities\n5 operating conditions","blue")
    box(3.6,4.62,2.5,1.25,"Tri-axis vibration","4,096 samples / axis\n4,096 Hz • 1 second","blue")
    box(6.55,4.62,2.85,1.25,"DSP feature extraction","Time statistics • FFT\n450–1,600 Hz envelope","teal")
    box(9.85,4.62,2.8,1.25,"56 features / window","54 per-axis features\n+ 2 cross-axis ratios","teal")
    for a,b in [(3.15,3.6),(6.1,6.55),(9.4,9.85)]:
        arrow(a,5.245,b,5.245)
    arrow(11.25,4.62,11.25,4.13)
    box(9.85,2.88,2.8,1.25,"Training (40 motors)","Logistic regression\nRandom forest • MLP","blue")
    box(6.55,2.88,2.85,1.25,"Validation (10 motors)","Choose model by macro-F1\nSelect confidence threshold","teal")
    arrow(9.85,3.5,9.4,3.5)
    box(3.6,2.88,2.5,1.25,"Frozen model","Random forest\nCutoff = 0.625","gray")
    arrow(6.55,3.5,6.1,3.5)
    box(.35,2.88,2.8,1.25,"Independent tests","15 nominal motors\n15 shifted motors","orange")
    arrow(3.6,3.5,3.15,3.5)
    box(.35,.93,6.0,1.23,"Evaluation outputs","Macro-F1 • confusion matrices • coverage / accuracy\nCSV predictions • JSON metrics • offline dashboard","orange")
    arrow(1.75,2.88,1.75,2.16)
    box(6.9,.93,5.75,1.23,"New-window inference","CSV + shaft frequency + bearing orders → same DSP\nFrozen model → 5 probabilities → fault class or abstain","teal")
    arrow(4.85,2.88,4.85,2.43)
    ax.plot([4.85,9.77],[2.43,2.43],color=SLATE,lw=1.5)
    arrow(9.77,2.43,9.77,2.16)
    ax.text(.35,.42,"Motor IDs are disjoint across splits. All data are simulated; no laboratory or industrial validation.",
            color=SLATE,fontsize=11)
    fig.savefig(RESULTS/"architecture.png",bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def coverage():
    metrics = json.loads((RESULTS/"metrics.json").read_text(encoding="utf-8"))
    with (RESULTS/"test_predictions.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    fig, ax=plt.subplots(figsize=(9,5.2),dpi=160)
    fig.patch.set_facecolor("white")
    for split,color,label in [("test",BLUE,"Held-out motors"),("shifted_test",ORANGE,"Shifted motors")]:
        subset=[r for r in rows if r["split"]==split]
        conf=np.array([float(r["confidence"]) for r in subset])
        correct=np.array([r["actual"]==r["predicted"] for r in subset])
        cutoffs=np.unique(np.concatenate(([0],conf,[metrics["threshold"]])))
        xs,ys=[],[]
        for t in cutoffs:
            keep=conf>=t
            if keep.any():
                xs.append(100*keep.mean());ys.append(100*correct[keep].mean())
        ax.plot(xs,ys,color=color,lw=2,label=label)
        p=metrics["selective"][split]
        x,y=100*p["coverage"],100*p["accepted_accuracy"]
        ax.scatter(x,y,s=70,color=color,edgecolor="white",zorder=5)
        ax.annotate(f"{y:.1f}% accuracy\n{x:.1f}% coverage",(x,y),xytext=(4,-57) if split=="test" else (-98,-41),
                    textcoords="offset points",color=color,fontsize=10,
                    arrowprops={"arrowstyle":"-","color":color,"lw":.8})
    ax.set(xlim=(0,103),ylim=(68,102),xlabel="Coverage (% of test windows accepted)",ylabel="Accuracy on accepted windows (%)")
    ax.set_title("Accuracy–coverage trade-off",loc="left",color=DARK,fontsize=18,fontweight="bold",pad=18)
    ax.text(0.01,1.015,"Marked points: fixed confidence cutoff 0.625, selected on validation only.",
            transform=ax.transAxes,color=SLATE,fontsize=10)
    ax.grid(alpha=.2)
    ax.legend(frameon=False,loc="lower left")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS/"accuracy_coverage.png",bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    coverage()
