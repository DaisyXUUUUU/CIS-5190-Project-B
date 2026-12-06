"""Figure 1 of the report: leaderboard accuracy at the key milestones (8,000 test links), baseline first.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = [("V0\nbaseline", 0.7550, "0.755"), ("V1", 0.81825, "0.818"), ("V2\nTF-IDF + LR", 0.8460, "0.846"),
     ("V3\nNB-LR\n+ style", 0.85725, "0.857"), ("V4\n3 transformers\n+ NB-LR", 0.9000, "0.900"),
     ("V5\nRoBERTa\n+ NB-SVM", 0.92475, "0.92475"), ("V6\nV4, new\nweighted data", 0.9251, "0.9251"),
     ("V7 (final)\nV6\n+ RoBERTa", 0.9256, "0.9256")]
BLUE, INK, INK2, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#e7e6e2", "#ffffff"
n = len(S); x = list(range(n)); y = [s[1] for s in S]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": GRID, "axes.linewidth": 0.8})
fig, ax = plt.subplots(figsize=(6.5, 1.85), dpi=300)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)

ax.axhline(0.755, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(n - 0.6, 0.759, "baseline 0.755", ha="right", va="bottom", color=INK2, fontsize=7.5)
ax.plot(x, y, color=BLUE, lw=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
ax.scatter(x, y, s=30, color=BLUE, edgecolors=SURF, linewidths=1.5, zorder=4)
for i, v in enumerate(y):
    if i == 0:
        continue                                       # the dashed line already says 0.755
    below = False
    txt = S[i][2]
    ax.text(i, v + (-0.022 if below else 0.022), txt, ha="center", va="center", color=INK, fontsize=7.5,
            fontweight="bold" if i == n - 1 else "normal")

ax.set_xticks(x, [s[0] for s in S], color=INK2, fontsize=6.8, linespacing=1.05)
ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(0.735, 0.965)
ax.set_yticks([0.75, 0.85, 0.95])
ax.tick_params(axis="y", colors=INK2, labelsize=7.5, length=0); ax.tick_params(axis="x", length=0, pad=4)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.set_ylabel("Accuracy", color=INK2, fontsize=7.5)
fig.tight_layout(pad=0.4)
fig.savefig("fig1_leaderboard.pdf"); fig.savefig("fig1_leaderboard.png", dpi=300)
print("saved")
