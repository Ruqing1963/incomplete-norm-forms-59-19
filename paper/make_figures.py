"""Figures for the paper.  Run from this directory:  python make_figures.py
Figure 4 (left) and Figure 3 use the functions of ../code (bellman_cert6.py, s5.py)."""
import sys, os, math, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from matplotlib.colors import ListedColormap, LogNorm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "code"))
W = 0.32205
T = 1 - 3 * W
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.8,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
C = dict(J1="#c9c9c9", Al="#9ecae1", Ah="#3182bd", K="#fdae6b", band="#f2f2f2", ink="#222222", red="#b2182b", green="#1b7837")

def in_band(x):
    return ((x >= W) & (x <= 1 - 2 * W)) | ((x >= 2 * W) & (x <= 1 - W))

# ---------------------------------------------------------------- Figure 1
def fig1():
    n = 1400
    t1 = np.linspace(0, 0.52, n); t2 = np.linspace(0, 0.36, n)
    X, Y = np.meshgrid(t1, t2)
    D = (Y >= T) & (Y < X) & (X < 0.5) & (X + 2 * Y <= 1)
    band = in_band(X) | in_band(Y) | in_band(X + Y)
    cls = np.full(X.shape, np.nan)
    A = X + 2 * Y <= 1 - W
    J1 = ((X <= W) & (X + 2 * Y >= 1 - W)) | (X + Y >= 1 - W)
    K = (X >= 1 - 2 * W) & (X + 2 * Y >= 1 - W) & (X + Y <= 1 - W)
    cls[D & J1] = 0; cls[D & A & (X <= W)] = 1; cls[D & A & (X >= 1 - 2 * W)] = 2; cls[D & K & ~J1] = 3
    cls[D & band] = 4
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.imshow(cls, origin="lower", extent=[0, 0.52, 0, 0.36], aspect="auto", interpolation="nearest",
              cmap=ListedColormap([C["J1"], C["Al"], C["Ah"], C["K"], "white"]), vmin=0, vmax=4, rasterized=True)
    ax.contourf(X, Y, (D & band).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    # boundary lines
    tt = np.linspace(0, 0.52, 400)
    ax.plot(tt, tt, color=C["ink"], lw=0.8)
    ax.plot(tt, (1 - tt) / 2, color=C["ink"], lw=0.8)
    ax.plot(tt, (1 - W - tt) / 2, color=C["ink"], lw=1.0, ls="--")
    ax.plot(tt, 1 - W - tt, color=C["ink"], lw=1.0, ls="-.")
    ax.axhline(T, color=C["ink"], lw=0.8); ax.axvline(0.5, color=C["ink"], lw=0.8)
    for x in (W, 1 - 2 * W):
        ax.axvline(x, color=C["ink"], lw=0.6, ls=":")
    ax.text(0.135, 0.075, r"$A_{\mathrm{low}}$", ha="center", fontsize=12)
    ax.text(0.41, 0.075, r"$A_{\mathrm{high}}$", ha="center", fontsize=12, color="white")
    ax.text(0.425, 0.185, r"$K$", ha="center", fontsize=13)
    ax.text(0.285, 0.232, r"$J_1$", ha="center", fontsize=12)
    ax.text(0.479, 0.226, r"$J_1$", ha="center", fontsize=11)
    wb = dict(fc="white", ec="none", pad=1.2)
    ax.text((W + 1 - 2 * W) / 2, 0.19, r"$t_1\in B_1$", rotation=90, ha="center", va="center", fontsize=8.5, bbox=wb)
    ax.annotate(r"$t_1+t_2\in B_2$", xy=(0.432, 0.232), xytext=(0.405, 0.333), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.annotate(r"$t_1+t_2\in B_1$", xy=(0.185, 0.150), xytext=(0.075, 0.215), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], color=C["ink"], lw=0.8, label=r"$t_2=t_1$,  $t_2=T$,  $t_1=\frac{1}{2}$,  $t_1+2t_2=1$"),
                       Line2D([], [], color=C["ink"], lw=1.0, ls="--", label=r"$t_1+2t_2=1-\varpi$"),
                       Line2D([], [], color=C["ink"], lw=1.0, ls="-.", label=r"$t_1+t_2=1-\varpi$"),
                       Patch(fc="white", ec=C["ink"], hatch="////", label="Type II (removed)")],
              loc="upper left", fontsize=7.5, frameon=True, framealpha=1.0, edgecolor="#999999", borderpad=0.5)
    # key vertices (coordinates are listed in the caption of the figure)
    V = [((1 - W) / 3, (1 - W) / 3, (-0.012, 0.010)), (W, (1 - 2 * W) / 2, (-0.013, -0.016)), (1 - 2 * W, W / 2, (0.012, -0.015)),
         (1 - 2 * W, W, (0.014, 0.004)), (0.5, 0.5 - W, (-0.013, -0.014)), (0.5, (0.5 - W) / 2, (-0.013, -0.014))]
    for i, (x, y, (dx, dy)) in enumerate(V):
        ax.plot([x], [y], marker="o", ms=3.6, mfc="white", mec=C["red"], mew=1.0, zorder=6)
        ax.text(x + dx, y + dy, rf"$P_{i + 1}$", fontsize=7.5, color=C["red"], ha="center", va="center", zorder=7,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    for x, lab in ((W, r"$\varpi$"), (1 - 2 * W, r"$1-2\varpi$"), (0.5, r"$\frac{1}{2}$")):
        ax.text(x, -0.012, lab, ha="center", va="top", fontsize=9)
    ax.set_xlim(0, 0.52); ax.set_ylim(0, 0.36)
    ax.set_xticks([0, 0.1, 0.2, 0.4]); ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"$t_1$", labelpad=10); ax.set_ylabel(r"$t_2$")
    fig.savefig(os.path.join(here, "fig1_t1t2_partition.pdf"), dpi=400); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
def box(ax, xy, w, h, text, fc="white", ec="#222222", fs=8.0, lw=0.9):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)
def arrow(ax, p, q, text=None, off=(0, 0), fs=7.2):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#222222", shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center", fontsize=fs,
                bbox=dict(fc="white", ec="none", pad=0.6))

def fig2():
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0.29, 1); ax.axis("off")
    g, o, b = "#eeeeee", "#fde0c5", "#dbe9f6"
    lab = dict(fontsize=6.8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.8))
    box(ax, (0.50, 0.965), 0.26, 0.045, r"$T((1),z_{1/2})$", fc=g)
    box(ax, (0.50, 0.875), 0.46, 0.055, r"$\sum_{(t_1,t_2)\in D'} T(\mathfrak{p}_1\mathfrak{p}_2,\mathfrak{p}_2)$", fc=g)
    arrow(ax, (0.50, 0.942), (0.50, 0.903))
    ax.text(0.855, 0.94, "two Buchstab steps;\nType I and Type II\nterms removed", fontsize=6.5, ha="center", va="center")
    box(ax, (0.10, 0.775), 0.17, 0.05, r"$J_1$: stop", fc=g)
    box(ax, (0.40, 0.775), 0.28, 0.05, r"$A=A_{\rm low}\sqcup A_{\rm high}$", fc=b)
    box(ax, (0.80, 0.775), 0.30, 0.05, r"$K$: cell-wise minimum of", fc=o)
    for x in (0.10, 0.40, 0.80):
        arrow(ax, (0.50, 0.847), (x, 0.801))
    box(ax, (0.33, 0.655), 0.44, 0.05, r"four-fold terms $T(\mathfrak{p}_1\cdots\mathfrak{p}_4,\mathfrak{p}_4)$", fc=b)
    arrow(ax, (0.40, 0.749), (0.36, 0.681)); ax.text(0.33, 0.716, "forward", **lab)
    arrow(ax, (0.70, 0.749), (0.50, 0.681)); ax.text(0.615, 0.722, r"$s_3\leq 1-\varpi$", **lab)
    box(ax, (0.925, 0.655), 0.13, 0.05, r"stop: $F^*$", fc=g)
    arrow(ax, (0.90, 0.749), (0.925, 0.681)); ax.text(0.955, 0.716, "or", **lab)
    box(ax, (0.815, 0.52), 0.30, 0.065, "role reversal of the $\\mathfrak{p}_1$-slot;\n" + r"blocks $c,\mathfrak{p}_2,\mathfrak{p}_3,\mathfrak{p}_4,\gamma_1$", fc=o)
    arrow(ax, (0.80, 0.749), (0.80, 0.554)); ax.text(0.80, 0.612, r"$s_3>1-\varpi$", **lab)
    box(ax, (0.715, 0.385), 0.165, 0.06, "product\n" + r"$F^*(c)\,F^*(\gamma_1)$", fc=g)
    box(ax, (0.905, 0.385), 0.165, 0.06, "six-fold inside $\\gamma_1$:\n" + r"$F^*(c)\cdot[F^*\ \mathrm{or}\ g]$", fc=g, fs=7.0)
    arrow(ax, (0.77, 0.486), (0.72, 0.416)); arrow(ax, (0.86, 0.486), (0.90, 0.416))
    ax.text(0.925, 0.455, r"$2t_4\leq t_1-\varpi$", **lab)
    box(ax, (0.065, 0.52), 0.105, 0.05, r"stop: $F^*_4$", fc=g)
    box(ax, (0.255, 0.52), 0.185, 0.065, "deep zone:\nsix-fold terms", fc=b)
    box(ax, (0.495, 0.52), 0.195, 0.075, "middle zone,\n$t_1\\geq 1-2\\varpi$:\none step + reversal", fc=o, fs=7.2)
    arrow(ax, (0.18, 0.629), (0.075, 0.546)); ax.text(0.075, 0.598, r"$s_4>1-\varpi$", **lab)
    arrow(ax, (0.29, 0.629), (0.26, 0.554)); ax.text(0.285, 0.592, r"$s_4+t_4\leq 1-\varpi$", **lab)
    arrow(ax, (0.44, 0.629), (0.49, 0.559)); ax.text(0.505, 0.598, r"$s_4\leq 1-\varpi<s_4+t_4$", **lab)
    box(ax, (0.495, 0.385), 0.175, 0.05, r"$F^*(\gamma)\,F^*(\gamma_1)$", fc=g)
    arrow(ax, (0.495, 0.481), (0.495, 0.411))
    box(ax, (0.085, 0.385), 0.125, 0.05, r"stop: $F^*_6$", fc=g)
    box(ax, (0.285, 0.385), 0.165, 0.06, "eight-fold terms:\n" + r"bound $g(t_6)$", fc=g, fs=7.2)
    arrow(ax, (0.22, 0.486), (0.10, 0.411)); arrow(ax, (0.27, 0.486), (0.285, 0.416))
    ax.text(0.32, 0.455, r"$s_6+t_6\leq 1-\varpi$", **lab)
    ax.text(0.5, 0.315, "grey: terminal (discarded) terms;   blue: forward Buchstab expansion;   orange: role reversal", ha="center", fontsize=7.5)
    fig.savefig(os.path.join(here, "fig2_decomposition_tree.pdf")); plt.close(fig)
# ---------------------------------------------------------------- Figure 3
def fig3():
    sys.argv = ["x", str(W), "8", "1"]
    import s5
    u = s5.us; w = s5.w
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(wspace=0.3))
    m = u <= 5
    a1.plot(u[m], w[m], color=C["ink"], lw=1.2)
    a1.fill_between([3, 5], 0.560819, 0.564386, color=C["Al"], alpha=0.9, lw=0)
    a1.axvline(2.76322, color=C["red"], lw=0.8, ls=":")
    a1.set_xlim(1, 5); a1.set_ylim(0.48, 1.02); a1.set_xlabel(r"$u$"); a1.set_ylabel(r"$\omega(u)$")
    ins = a1.inset_axes([0.42, 0.40, 0.55, 0.55])
    mm = (u >= 2) & (u <= 5)
    ins.plot(u[mm], w[mm], color=C["ink"], lw=1.0)
    ins.fill_between([3, 5], 0.560819, 0.564386, color=C["Al"], alpha=0.9, lw=0)
    ins.axvline(2.76322, color=C["red"], lw=0.8, ls=":")
    ins.set_xlim(2, 5); ins.set_ylim(0.555, 0.5685); ins.tick_params(labelsize=6.5)
    ins.set_yticks([0.5608, 0.5644, 0.5671]); ins.set_xticks([2, 3, 4, 5])
    ins.text(2.83, 0.5566, r"$u^*$", color=C["red"], fontsize=8)
    a1.text(1.25, 0.55, r"$\omega=1/u$", fontsize=8, rotation=-55)
    a1.set_title("(a)", fontsize=9, loc="left")
    # (b) F*: an explicit configuration
    t = np.array([0.2467, 0.1904, 0.1739, 0.0673]); R = 1 - t.sum(); a = t[3]
    S = [sum(c) for k in range(5) for c in itertools.combinations(t, k)]
    g = np.linspace(a, R / 2, 4000)
    f = s5.omega((R - g) / g) / g ** 2
    bad = np.zeros_like(g, bool)
    for s in S:
        bad |= in_band(s + g)
    a2.plot(g, f, color=C["ink"], lw=1.2)
    a2.fill_between(g, 0, f, where=bad, color=C["K"], lw=0, label="deducted (Type II)")
    a2.fill_between(g, 0, f, where=~bad, color=C["J1"], lw=0, label="kept")
    a2.set_xlim(a, R / 2); a2.set_ylim(0, f.max() * 1.05)
    a2.set_xlabel("size $g$ of the smallest prime\nfactor of the cofactor"); a2.set_ylabel(r"$\omega((R-g)/g)/g^{2}$")
    a2.set_xticks([a, 0.10, 0.13, R / 2]); a2.set_xticklabels([r"$a$", "0.10", "0.13", r"$R/2$"])
    a2.legend(frameon=False, fontsize=7.5, loc="upper right")
    a2.set_title("(b)", fontsize=9, loc="left")
    fig.savefig(os.path.join(here, "fig3_buchstab_fstar.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
def fig4():
    NIN, NM = 64, 24
    sys.argv = ["x", str(W), "96", "96", str(NIN), str(NM), "2", "1e-9", "64", "96", "2"]
    import bellman_cert6 as m
    lg = lambda p, q, n: np.exp(np.linspace(math.log(p), math.log(q), n + 1))
    E56 = lg(m.T, 0.25, NIN); EM = lg(m.T, 0.25, NM)
    GAM = np.linspace(m.T, 0.5, 257); GAM2 = np.linspace(m.T, 0.5, 97)
    SUB = np.array([[(k >> i) & 1 for i in range(4)] for k in range(16)], dtype=np.float64)
    blocks = [(1.0, (-1.0, -1.0, -1.0, 0.0)), (0.0, (0, 1.0, 0, 0)), (0.0, (0, 0, 1.0, 0)), (0.0, (0, 0, 0, 1.0))]
    gblocks = [(1.0, 0.0, 0.0, -1.0), (0, 1.0, 0, 0), (0, 0, 1.0, 0), (0, 0, 0, 1.0)]
    RC = np.zeros((16, 4)); ROFF = np.zeros(16); GC = np.zeros((16, 4))
    for k in range(16):
        for i in range(4):
            if (k >> i) & 1:
                ROFF[k] += blocks[i][0]; RC[k] += np.array(blocks[i][1]); GC[k] += np.array(gblocks[i])
    CV = np.array([[1, 2, 0, 0], [1, 1, 0, 0], [-1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 2, 0], [1, 1, 1, 2], [0, -1, 1, 0],
                   [0, 0, -1, 1], [-1, 0, 0, 2], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float64)
    Sa = [np.zeros(16) for _ in range(4)]; P8 = [np.zeros(8), np.zeros(8)]
    def ev(lo, hi):
        o = np.zeros(3)
        cut = m.box_eval(0, np.array(lo), np.array(hi), SUB, RC, ROFF, GC, CV, GAM, GAM2, E56, NIN, EM, Sa[0], Sa[1], Sa[2], Sa[3], P8[0], P8[1], o)
        return o[0], cut
    t1 = (0.4000, 0.4016); t2 = (0.1200, 0.1206)                 # one (t1,t2) cell of A_high
    E3 = lg(m.T, 0.12, 44); E4 = lg(m.T, 0.12, 44)
    rects = []
    def rec(l3, h3, l4, h4, lev):
        v, cut = ev([t1[0], t2[0], l3, l4], [t1[1], t2[1], h3, h4])
        if cut and lev < 2 and v > 1e-12:
            m3, m4 = math.sqrt(l3 * h3), math.sqrt(l4 * h4)
            for (a, b) in ((l3, m3), (m3, h3)):
                for (c, d) in ((l4, m4), (m4, h4)):
                    rec(a, b, c, d, lev + 1)
        elif v > 0:
            rects.append((l3, h3, l4, h4, v / ((h3 - l3) * (h4 - l4)), lev))
    for i in range(44):
        for j in range(44):
            if E4[j] <= E3[i + 1]:
                rec(E3[i], E3[i + 1], E4[j], E4[j + 1], 0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(wspace=0.62, width_ratios=[1.2, 1]))
    dens = np.array([r[4] for r in rects]); norm = LogNorm(vmin=max(dens.max() * 1e-5, dens.min()), vmax=dens.max())
    cmap = plt.get_cmap("YlGnBu")
    for (l3, h3, l4, h4, d, lev) in rects:
        a1.add_patch(Rectangle((l3, l4), h3 - l3, h4 - l4, fc=cmap(norm(d)), ec="#555555", lw=0.15))
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(m.T, 0.12); a1.set_ylim(m.T, 0.12)
    a1.set_xlabel(r"$t_3$"); a1.set_ylabel(r"$t_4$")
    tk = [0.04, 0.06, 0.08, 0.11]
    a1.set_xticks(tk); a1.set_xticklabels([str(x) for x in tk]); a1.set_yticks(tk); a1.set_yticklabels([str(x) for x in tk])
    a1.minorticks_off()
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=a1, pad=0.02); cb.set_label("bound per unit area", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
    a1.set_title("(a)", fontsize=9, loc="left")
    labs = ["v4", "v5", "v6", "interval"]; vals = [1.02377, 0.98175, 0.98162, 0.982282]
    cols = [C["J1"], C["Al"], C["Al"], C["Ah"]]
    a2.bar(labs, vals, color=cols, ec="#222222", lw=0.6, width=0.62)
    a2.axhline(1.0, color=C["red"], lw=0.9, ls="--")
    for i, v in enumerate(vals):
        a2.text(i, v + 0.004, f"{v:.5f}", ha="center", fontsize=7)
    a2.set_ylim(0.94, 1.045); a2.set_ylabel("upper bound for the total loss")
    a2.text(3.35, 1.002, "1", color=C["red"], fontsize=8, va="bottom", ha="right")
    a2.set_title("(b)", fontsize=9, loc="left")
    fig.savefig(os.path.join(here, "fig4_adaptive_certificate.pdf")); plt.close(fig)
    print("fig4: rectangles drawn:", len(rects))

if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    if "1" in which: fig1()
    if "2" in which: fig2()
    if "3" in which: fig3()
    if "4" in which: fig4()
    print("done", which)
