#%%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_parameter_sweep(name, eps_values, minpts_values, input_dir, output_path=None):
    input_dir = Path(input_dir)

    if output_path is None:
        output_path = input_dir / f"{name}_parameter_sweep.png"
    else:
        output_path = Path(output_path)

    fig, axes = plt.subplots(
        len(minpts_values),
        len(eps_values),
        figsize=(2.75 * len(eps_values), 2.5 * len(minpts_values)),
        squeeze=False,
    )

    for row, minpts in enumerate(minpts_values):
        for col, eps in enumerate(eps_values):
            ax = axes[row, col]
            image_path = input_dir / f"{name}_e-{eps:.2f}_pts-{minpts}.png"

            if image_path.exists():
                ax.imshow(plt.imread(image_path))
            else:
                ax.text(
                    0.5, 0.5, f"Missing\n{image_path.name}",
                    ha="center", va="center",
                    transform=ax.transAxes,
                )

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if row == 0:
                ax.set_title(f"eps = {eps:.2f}", fontsize=10)
            if col == 0:
                ax.set_ylabel(
                    f"min_pts = {minpts}",
                    rotation=0, ha="right", va="center", labelpad=22,
                )

    fig.suptitle(name, y=0.995)
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.96, bottom=0.02,
        wspace=0.03, hspace=0.12,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig, output_path



PROJECTROOT = Path(__file__).resolve().parents[1]
fig_dir = PROJECTROOT / 'intersubject_correlation' / 'figs'

eps_values = np.round(np.arange(1.00, 1.40, 0.05), 2)
minpts_values = range(10, 36, 5)

plot_parameter_sweep("coassignment_clustering", eps_values, minpts_values, fig_dir)
plot_parameter_sweep("region_jaccard_sim", eps_values, minpts_values, fig_dir)
plot_parameter_sweep("region_jaccard_sim_UNORDERD", eps_values, minpts_values, fig_dir)

# %%
