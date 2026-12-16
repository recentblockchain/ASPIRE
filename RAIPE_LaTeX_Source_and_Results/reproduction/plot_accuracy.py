"""Plot the four conditional accuracy curves for the policy settings in RAIPE.ipynb."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reproduce import generate, model_from_notebook

root = Path(__file__).resolve().parent
model = model_from_notebook(root / "RAIPE.ipynb")
data = generate(model, 42)
mean_mismatch = np.maximum(data.difficulty - data.proficiency, 0).mean()
positive_distance = np.linspace(0, 0.96, 250)
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.0, 3.25), layout="constrained")
colors = ["#686662", "#38718d", "#a5502c", "#183f43"]
labels = ["Conventional", "RAG", "Adaptive", "RAIPE"]
styles = ["-", "-.", "--", "-"]
for (name, params), color, label, style in zip(model["SYSTEMS"].items(), colors, labels, styles):
    probability = np.clip(params["accuracy"] - (0.1 - params["adaptivity"])*positive_distance, 0.01, 0.999)
    ax.plot(positive_distance, 100*probability, color=color, linestyle=style, linewidth=2.1)
    ax.text(.985, 100*probability[-1], label, color=color, va="center", fontsize=9.5)
ax.axvline(mean_mismatch, color="#999999", linewidth=1.1, linestyle=":")
ax.text(mean_mismatch+.015, 69.6, "Mean mismatch", color="#4b4b4b", fontsize=8.5)
ax.set(xlim=(0,1.18), ylim=(68.6,99), xticks=(0,.2,.4,.6,.8,.96), yticks=(70,75,80,85,90,95),
       ylabel="Conditional accuracy (%)", xlabel="Excess of task difficulty over learner proficiency")
ax.grid(axis="y", color="#e1e1de", linewidth=.65)
ax.spines[["right","top"]].set_visible(False)
ax.spines[["bottom","left"]].set_color("#999999")
out = root.parent / "figures"
out.mkdir(exist_ok=True)
for ext in ("pdf","png"):
    fig.savefig(out / f"accuracy_mechanism.{ext}", dpi=300, bbox_inches="tight")
