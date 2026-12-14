"""Fig. 4: average fidelity of two concatenated single-qubit gates, protocols C1 and C2,
with the affine form of correction (C2: block rules composed as in Eq. (17)).

Data: concat_<D1>_<D2>.dat written by codes/2_concatenation/protocol_C2_sep_fixed.cpp,
columns alpha, C1 (affine), C1 (unrestricted), C2 (composed rule, Eq. (17)), C2 (unrestricted).
Run this script inside figures/.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 15, 'font.weight': 'bold', 'axes.labelweight': 'bold'})
plt.rc('text', usetex=True)
matplotlib.rcParams['text.latex.preamble'] = r"\usepackage{sfmath} \boldmath"
plt.rc('font', family='serif', weight='bold')

panels = [("I_I", r"I,I", r"\mathcal{D}_1=I,\mathcal{D}_2=I", "C0"),
          ("I_H", r"I,H", r"\mathcal{D}_1=I,\mathcal{D}_2=H", "C1"),
          ("I_T", r"I,T", r"\mathcal{D}_1=I,\mathcal{D}_2=T", "C2"),
          ("T_T", r"T,T", r"\mathcal{D}_1=T,\mathcal{D}_2=T", "C3"),
          ("H_T", r"H,T", r"\mathcal{D}_1=H,\mathcal{D}_2=T", "C4"),
          ("H_P", r"H,R_z(\frac{\pi}{2})", r"\mathcal{D}_1=H,\mathcal{D}_2=R_z(\frac{\pi}{2})", "C5")]

fig, ax = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
for k, (label, sub, title, col) in enumerate(panels):
    a = ax[k // 3, k % 3]
    d = np.loadtxt(f"concat_{label}.dat", comments="#")
    a.plot(d[:, 0], d[:, 1], linestyle=(0, (3, 1, 1, 1, 1, 1)), color=col, linewidth=3)   # C1, affine
    a.plot(d[:, 0], d[:, 3], linestyle=(5, (10, 3)), color=col, linewidth=3)              # C2, composed rule
    a.axhline(y=2/3, color='black', linestyle='dotted')
    a.set_xlim(0, 6.05)
    a.set_title(rf"${title}$", fontsize=17)
    a.set_xlabel(r"$\alpha$", fontsize=17)
    a.set_ylabel(rf"$\overline{{\mathcal{{F}}}}_{{{sub}}}$", fontsize=17, rotation='vertical', labelpad=12)
    a.xaxis.set_label_coords(0.50, -0.06, transform=a.transAxes)
    a.set_yticks([0.6, 0.8, 1.0])
    a.set_xticks([0, 2, 4, 6])
ax[0, 0].legend([r"$C1$", r"$C2$"], fontsize=12, loc='lower right', ncol=1, shadow=False, fancybox=False)
plt.savefig("avg_one_qubit_protocol.pdf", transparent=True)
