#%%
import sys
import os
import random
from pathlib import Path
from collections import Counter
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sklearn import manifold
from sklearn.cluster import DBSCAN, AgglomerativeClustering

from scipy.sparse import csr_matrix
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial.distance import squareform



#%%
# laod in all regional ISC

PROJECTROOT = Path(__file__).resolve().parents[1]
FULL_REGION_LIST = np.loadtxt('/N/project/NimbleMRI/SNACK_Kretzel/code/level2/eTS/custom_parc/schaefer200_tian1_labels.txt', dtype=str)

# limit to only DMN
REGION_LIST = [i for i in FULL_REGION_LIST if 'Cont' in i or 'Default' in i]

if len(REGION_LIST) == 216:
    network_labels = [region.split("_")[2] for region in REGION_LIST[:200]]
    network_labels += ['Subcortical']*16
else:
    network_labels = [region.split("_")[2] for region in REGION_LIST]

SEED = 8008

if SEED is None:
    SEED = random.randint(0, sys.maxsize)

subjectlist = np.loadtxt(PROJECTROOT / 'sublist_goodsubs.txt', dtype=str)
subject_group = np.array(['OLDER' if int(i.split('-')[1]) < 1000 else 'YOUNG' for i in subjectlist])
video_ver = 'full' # full, zoo, or shop


for region in REGION_LIST:
    # load in region
    region_isc = np.load(PROJECTROOT / 'intersubject_correlation' / 'region_isc' / f'{video_ver}_{region}.npy')
    R = squareform(region_isc)
    D = np.sqrt(np.maximum(0, 2 * (1 - R))) # get chord distance, effectively normalized euclidean distance of the two points as if they were normalized points on an N dim sphere.
    np.fill_diagonal(D, 0)

    # # classic MDS
    # cmds = manifold.ClassicalMDS(
    #     n_components=2,
    #     metric="precomputed"
    # )
    # X_cmds = cmds.fit_transform(D)

    # metric MDS
    mds = manifold.MDS(
        n_components=2,
        max_iter=3000,
        n_init=1,
        random_state=SEED,
        metric="precomputed",
        n_jobs=1,
        init="classical_mds"
        )
    X_mds = mds.fit(D).embedding_

    # #procrustes align
    # A = X_mds - X_mds.mean(axis=0)      # mean center
    # B = X_cmds - X_cmds.mean(axis=0)
    # U, _, Vt = np.linalg.svd(A.T @ B)   # find rotation that minimizes sum of squared distances
    # X_mds_aligned = A @ (U @ Vt) + X_cmds.mean(axis=0)

    # colors = np.where(subject_group == "OLDER", "tab:orange", "tab:blue")
    # # plt.scatter(X_cmds[:, 0], X_cmds[:, 1], c=colors, marker="o")
    # plt.scatter(X_mds[:, 0], X_mds[:, 1], c=colors)
    # plt.title(region)
    # plt.show()



# %%
# k distance matrix to guess epsilon

MINPTS = 20

for region in REGION_LIST:
    region_isc = np.load(PROJECTROOT / 'intersubject_correlation' / 'region_isc' / f'{video_ver}_{region}.npy')
    R = squareform(region_isc)
    D = np.sqrt(np.maximum(0, 2 * (1 - R))) # get chord distance, effectively normalized euclidean distance of the two points as if they were normalized points on an N dim sphere.
    np.fill_diagonal(D, 0)
    #determine eps via k distance estimation
    k = MINPTS
    kdists = []
    for row in range(D.shape[0]):
        kdists.append(np.sort(D[row,:])[k])
    #plot kdists in ascending order on line
    kdists = np.sort(kdists)
    plt.plot(np.arange(len(kdists)), kdists, alpha=0.2, color='k')
    plt.title(f'k= {k}, kth distance for all regions all subjects')
    plt.xlabel('subj (ascending)')
    plt.ylabel('distance')


plt.show()



# %%
#%% function defs
def linkage_from_model(model):
    n_samples = len(model.labels_)
    counts = np.zeros(model.children_.shape[0])

    for i, merge in enumerate(model.children_):
        count = 0
        for child in merge:
            if child < n_samples:
                count += 1
            else:
                count += counts[child - n_samples]
        counts[i] = count

    return np.column_stack(
        [model.children_, model.distances_, counts]
    ).astype(float)


def plot_clustered_matrix(
    model,
    matrix,
    annotations,
    title,
    colorbar_label,
    heatmap_cmap="viridis",
    label_cmap="tab20",
    label_colors=None,
    vmin=None,
    vmax=None,
    show_dendrogram=True,
    order=None,
    continuous_annotations=None,
    continuous_cmap="magma",
    continuous_label="Support",
):
    matrix = np.asarray(matrix)
    annotations = np.asarray(annotations)
    n = len(annotations)

    if matrix.shape != (n, n):
        raise ValueError(f"Matrix shape {matrix.shape} does not match {n} annotations")

    if continuous_annotations is not None:
        continuous_annotations = np.asarray(continuous_annotations, dtype=float)
        if continuous_annotations.shape != (n,):
            raise ValueError(
                f"Continuous annotations shape {continuous_annotations.shape} "
                f"does not match {n} annotations"
            )

    has_continuous_strip = continuous_annotations is not None

    fig = plt.figure(figsize=(12, 10) if has_continuous_strip else (11, 10))

    if has_continuous_strip:
        gs = fig.add_gridspec(
            2, 5,
            height_ratios=[0.28, 1],
            width_ratios=[0.04, 0.055, 1, 0.035, 0.04],
            hspace=0.01,
            wspace=0.01,
        )

        if show_dendrogram:
            ax_strip = fig.add_subplot(gs[1, 0])
            ax_support = fig.add_subplot(gs[1, 1])
            ax_dend = fig.add_subplot(gs[0, 2])
            ax_mat = fig.add_subplot(gs[1, 2])
            cax = fig.add_subplot(gs[1, 3])
            support_cax = fig.add_subplot(gs[1, 4])
        else:
            ax_strip = fig.add_subplot(gs[:, 0])
            ax_support = fig.add_subplot(gs[:, 1])
            ax_mat = fig.add_subplot(gs[:, 2])
            cax = fig.add_subplot(gs[:, 3])
            support_cax = fig.add_subplot(gs[:, 4])
    else:
        gs = fig.add_gridspec(
            2, 3,
            height_ratios=[0.28, 1],
            width_ratios=[0.04, 1, 0.035],
            hspace=0.01,
            wspace=0.01,
        )

        if show_dendrogram:
            ax_strip = fig.add_subplot(gs[1, 0])
            ax_dend = fig.add_subplot(gs[0, 1])
            ax_mat = fig.add_subplot(gs[1, 1])
            cax = fig.add_subplot(gs[1, 2])
        else:
            ax_strip = fig.add_subplot(gs[:, 0])
            ax_mat = fig.add_subplot(gs[:, 1])
            cax = fig.add_subplot(gs[:, 2])

    if show_dendrogram:
        plt.sca(ax_dend)
        dend = dendrogram(
            linkage_from_model(model),
            no_labels=True,
            color_threshold=0,
            above_threshold_color="black",
        )
        order = np.asarray(dend["leaves"])
    else:
        order = np.arange(n) if order is None else np.asarray(order)
        if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError("order must be a permutation of 0 through n-1")

    ordered_matrix = matrix[np.ix_(order, order)]

    # Autoscale from off-diagonal values unless limits were supplied.
    off_diagonal = matrix[~np.eye(n, dtype=bool)]
    finite_values = off_diagonal[np.isfinite(off_diagonal)]
    if finite_values.size:
        if vmin is None:
            vmin = finite_values.min()
        if vmax is None:
            vmax = finite_values.max()

    im = ax_mat.imshow(
        ordered_matrix,
        origin="upper",
        interpolation="nearest",
        aspect="auto",
        extent=(0, 10 * n, 10 * n, 0),
        vmin=vmin,
        vmax=vmax,
        cmap=heatmap_cmap,
    )
    ax_mat.set_xlim(0, 10 * n)
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])

    categories = list(dict.fromkeys(annotations.tolist()))
    category_to_code = {category: i for i, category in enumerate(categories)}
    codes = np.array([category_to_code[x] for x in annotations])

    if label_colors is None:
        palette = plt.get_cmap(label_cmap)
        colors = palette(np.linspace(0, 1, len(categories)))
    else:
        colors = [label_colors[category] for category in categories]

    strip_cmap = ListedColormap(colors)

    ax_strip.imshow(
        codes[order, None],
        origin="upper",
        interpolation="nearest",
        aspect="auto",
        extent=(0, 1, 10 * n, 0),
        cmap=strip_cmap,
        vmin=-0.5,
        vmax=len(categories) - 0.5,
    )
    ax_strip.set_xlim(0, 1)
    ax_strip.set_ylim(10 * n, 0)
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    ax_strip.set_ylabel("Assignment")

    if has_continuous_strip:
        support_im = ax_support.imshow(
            continuous_annotations[order, None],
            origin="upper",
            interpolation="nearest",
            aspect="auto",
            extent=(0, 1, 10 * n, 0),
            cmap=continuous_cmap,
            vmin=0,
            vmax=1,
        )
        ax_support.set_xlim(0, 1)
        ax_support.set_ylim(10 * n, 0)
        ax_support.set_xticks([])
        ax_support.set_yticks([])

        fig.colorbar(support_im, cax=support_cax, label=continuous_label)

    fig.colorbar(im, cax=cax, label=colorbar_label)

    legend_handles = [
        Patch(facecolor=colors[i], label=str(category))
        for i, category in enumerate(categories)
    ]
    fig.legend(
        handles=legend_handles,
        title="Assignment",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=min(len(categories), 6),
        frameon=False,
    )

    fig.suptitle(title)
    fig.subplots_adjust(bottom=0.18)

    return fig, order


def Jaccard(A, B):
    if not isinstance(A, set):
        A = set(A)
    if not isinstance(B, set):
        B = set(B)

    intersection = len(A & B)
    union = len(A) + len(B) - intersection
    return intersection / union if union else np.nan

#%%

fig_dir = PROJECTROOT / 'intersubject_correlation' / 'figs'
os.makedirs(fig_dir, exist_ok=True)

EPS = 1.3 # elbows in k distance appear to be from 1.15 - 1.3
MINPTS = 10

for EPS in np.arange(1,1, 1.35, 0.05):
    print(f'EPS val: {EPS}')
    print(f'MINPTS val: {MINPTS}')

    dbscan_clustering = {}

    print('region level DBSCAN:')
    ridx=1
    for region in REGION_LIST:
        
        print(f"\r\033[2K\t{ridx}/{len(REGION_LIST)}", end="", flush=True)
        
        region_isc = np.load(PROJECTROOT / 'intersubject_correlation' / 'region_isc' / f'{video_ver}_{region}.npy')
        R = squareform(region_isc)
        D = np.sqrt(np.maximum(0, 2 * (1 - R))) # get chord distance, effectively normalized euclidean distance of the two points as if they were normalized points on an N dim sphere.
        np.fill_diagonal(D, 0)

        dbscan = DBSCAN(eps=EPS, min_samples=MINPTS, metric='precomputed')
        clusters = dbscan.fit_predict(D)
        dbscan_clustering[region] = clusters
        ridx+=1

    print()
    print('Done\n')

    n_regions = len(REGION_LIST)
    n = len(clusters)

    coassigned = np.zeros((n, n), dtype=float)
    noise_count = np.zeros(n, dtype=int)

    region_clustsets = []

    print('calculating coassignment across regions:')
    ridx=1
    for region in REGION_LIST:

        print(f"\r\033[2K\t{ridx}/{len(REGION_LIST)}", end="", flush=True)

        clustlabs = np.asarray(dbscan_clustering[region])
        noise = clustlabs == -1

        same = clustlabs[:, None] == clustlabs[None, :]
        i, j = np.where(np.triu(same, k=1))
        region_clustsets.append(set(zip(i, j)))

        # Includes -1: two observations labeled noise count as co-assigned.
        coassigned += same

        # Track noise assignments separately.
        noise_count += noise

        ridx+=1
    
    print()
    print('Done\n')

    co_assn = coassigned / n_regions
    noise_prop = noise_count / n_regions

    print('calculating pairwise Jaccard index across regions')
    # calc pairwise JI for each region


    n_regions = len(region_clustsets)

    # Map each unique element to a column; deduplicate within each region.
    element_to_col = {}
    rows, cols = [], []

    for i, items in enumerate(region_clustsets):
        for item in set(items):
            col = element_to_col.setdefault(item, len(element_to_col))
            rows.append(i)
            cols.append(col)

    X = csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)),
        shape=(n_regions, len(element_to_col)),
    )

    # Pairwise intersections, sizes, and unions.
    intersections = (X @ X.T).toarray()
    sizes = np.asarray(X.sum(axis=1)).ravel()
    unions = sizes[:, None] + sizes[None, :] - intersections

    jaccard_mat = np.divide(
        intersections,
        unions,
        out=np.full((n_regions, n_regions), np.nan, dtype=float),
        where=unions != 0,
    )
    np.fill_diagonal(jaccard_mat, 1.0)
    # jaccard_mat = np.empty((n_regions, n_regions))
    # for i, row in enumerate(region_clustsets):
    #     print(f"\r\033[2K\trow: {i}", end="", flush=True)
    #     for j, col in enumerate(region_clustsets):
    #         jaccard_mat[i,j] = Jaccard(row, col)

    print()
    print('Done\n')

    print('running agglometrive clustering on coassignment clustering')
    dist_mat = 1-co_assn # inverse of co-assignment
    consensus_cluster = AgglomerativeClustering(metric='precomputed', 
                                                linkage='average', 
                                                compute_distances=True,
                                                n_clusters=None,
                                                distance_threshold=0.5).fit(dist_mat)

    con_labs = consensus_cluster.labels_

    print('running agglometrive clustering on regional Jaccard distance')
    j_dist = 1-jaccard_mat 
    jaccard_cluster = AgglomerativeClustering(metric='precomputed', 
                                                linkage='average', 
                                                compute_distances=True,
                                                n_clusters=None,
                                                distance_threshold=0.5).fit(j_dist)

    j_labs = jaccard_cluster.labels_


    fig1, subject_order = plot_clustered_matrix(
        consensus_cluster, co_assn, subject_group,
        f"Subject co-assignment: e-{EPS:.2f}_pts-{MINPTS}", "Co-assignment",
        heatmap_cmap="viridis",
        label_cmap="Set1"
    )

    plt.savefig(fig_dir / f'coassignment_clustering_e-{EPS:.2f}_pts-{MINPTS}.png')
    plt.show()

    fig2, region_order = plot_clustered_matrix(
        jaccard_cluster, jaccard_mat, network_labels,
        f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
        heatmap_cmap="viridis",
        label_cmap="tab20",
    )

    cluster_counts = np.array([
        len(set(labels) - {-1})
        for labels in dbscan_clustering.values()
    ])
    fig2.text(
        0.5, 0.935,
        (
            f"DBSCAN clusters per region: "
            f"{cluster_counts.min()}–{cluster_counts.max()} "
            f"(median {np.median(cluster_counts):g})"
        ),
        ha="center",
        va="top",
        fontsize=9,
        color="0.35",
    )
    
    plt.savefig(fig_dir / f'region_jaccard_sim_e-{EPS:.2f}_pts-{MINPTS}.png')
    plt.show()


    fig2, region_order = plot_clustered_matrix(
        None, jaccard_mat, network_labels,
        f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
        heatmap_cmap="viridis",
        label_cmap="tab20",
        show_dendrogram=False,
    )

    plt.savefig(fig_dir / f'region_jaccard_sim_UNORDERD_e-{EPS:.2f}_pts-{MINPTS}.png')
    plt.show()

#%%

EPS_VALUES = np.arange(1150, 1250) / 1000
all_region_metrics = []

for EPS in EPS_VALUES:
    print(f"EPS val: {EPS:.3f}")
    print(f"MINPTS val: {MINPTS}")

    dbscan_clustering = {}
    region_metrics = []

    for region in REGION_LIST:
        region_isc = np.load(PROJECTROOT / 'intersubject_correlation' / 'region_isc' / f'{video_ver}_{region}.npy')
        R = squareform(region_isc)
        D = np.sqrt(np.maximum(0, 2 * (1 - R))) # get chord distance, effectively normalized euclidean distance of the two points as if they were normalized points on an N dim sphere.
        np.fill_diagonal(D, 0)

        dbscan = DBSCAN(eps=EPS, min_samples=MINPTS, metric="precomputed")
        clusters = dbscan.fit_predict(D)
        dbscan_clustering[region] = clusters

        cluster_sizes = np.unique(
            clusters[clusters != -1], return_counts=True
        )[1]
        n_subjects = len(clusters)
        noise_n = np.count_nonzero(clusters == -1)

        region_metrics.append({
            "eps": EPS,
            "minpts": MINPTS,
            "region": region,
            "n_clusters": len(cluster_sizes),
            "noise_n": noise_n,
            "noise_fraction": noise_n / n_subjects,
            "largest_cluster_n": (
                int(cluster_sizes.max()) if cluster_sizes.size else 0
            ),
            "largest_cluster_fraction": (
                float(cluster_sizes.max() / n_subjects)
                if cluster_sizes.size else 0.0
            ),
            "n_core": len(dbscan.core_sample_indices_),
        })

    all_region_metrics.extend(region_metrics)

    print('running agglometrive clustering on coassignment clustering')
    dist_mat = 1-co_assn # inverse of co-assignment
    consensus_cluster = AgglomerativeClustering(metric='precomputed', 
                                                linkage='average', 
                                                compute_distances=True,
                                                n_clusters=None,
                                                distance_threshold=0.5).fit(dist_mat)

    con_labs = consensus_cluster.labels_

    print('running agglometrive clustering on regional Jaccard distance')
    j_dist = 1-jaccard_mat 
    jaccard_cluster = AgglomerativeClustering(metric='precomputed', 
                                                linkage='average', 
                                                compute_distances=True,
                                                n_clusters=None,
                                                distance_threshold=0.5).fit(j_dist)

    j_labs = jaccard_cluster.labels_

    
    # fig1, subject_order = plot_clustered_matrix(
    #     consensus_cluster, co_assn, subject_group,
    #     f"Subject co-assignment: e-{EPS:.2f}_pts-{MINPTS}", "Co-assignment",
    #     heatmap_cmap="viridis",
    #     label_cmap="Set1"
    # )

    # plt.savefig(fig_dir / f'coassignment_clustering_e-{EPS:.2f}_pts-{MINPTS}.png')
    # plt.show()

    # fig2, region_order = plot_clustered_matrix(
    #     jaccard_cluster, jaccard_mat, network_labels,
    #     f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
    #     heatmap_cmap="viridis",
    #     label_cmap="tab20",
    # )

    # cluster_counts = np.array([
    #     len(set(labels) - {-1})
    #     for labels in dbscan_clustering.values()
    # ])
    # fig2.text(
    #     0.5, 0.935,
    #     (
    #         f"DBSCAN clusters per region: "
    #         f"{cluster_counts.min()}–{cluster_counts.max()} "
    #         f"(median {np.median(cluster_counts):g})"
    #     ),
    #     ha="center",
    #     va="top",
    #     fontsize=9,
    #     color="0.35",
    # )
    
    # plt.savefig(fig_dir / f'region_jaccard_sim_e-{EPS:.2f}_pts-{MINPTS}.png')
    # plt.show()


    # fig2, region_order = plot_clustered_matrix(
    #     None, jaccard_mat, network_labels,
    #     f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
    #     heatmap_cmap="viridis",
    #     label_cmap="tab20",
    #     show_dendrogram=False,
    # )

    # plt.savefig(fig_dir / f'region_jaccard_sim_UNORDERD_e-{EPS:.2f}_pts-{MINPTS}.png')
    # plt.show()


metrics_df = pd.DataFrame(all_region_metrics)
metrics_df.to_csv(
    fig_dir / f"dbscan_region_metrics_pts-{MINPTS}.csv",
    index=False,
)

metrics_df["all_noise"] = metrics_df["n_clusters"] == 0
metrics_df["one_cluster_no_noise"] = (
    (metrics_df["n_clusters"] == 1) & (metrics_df["noise_n"] == 0)
)
metrics_df["one_cluster_with_noise"] = (
    (metrics_df["n_clusters"] == 1) & (metrics_df["noise_n"] > 0)
)
metrics_df["multi_cluster"] = metrics_df["n_clusters"] >= 2

summary = metrics_df.groupby("eps").agg(
    all_noise_regions=("all_noise", "sum"),
    one_cluster_no_noise_regions=("one_cluster_no_noise", "sum"),
    one_cluster_with_noise_regions=("one_cluster_with_noise", "sum"),
    multi_cluster_regions=("multi_cluster", "sum"),
    median_noise_fraction=("noise_fraction", "median"),
    median_largest_cluster_fraction=("largest_cluster_fraction", "median"),
)
print(summary)

# %% single min points and eps

MINPTS = 15
EPS = 1.2

#%%
print(f'EPS val: {EPS}')
print(f'MINPTS val: {MINPTS}')

dbscan_clustering = {}

print('region level DBSCAN:')
ridx=1
for region in REGION_LIST:
    
    print(f"\r\033[2K\t{ridx}/{len(REGION_LIST)}", end="", flush=True)
    
    region_isc = np.load(PROJECTROOT / 'intersubject_correlation' / 'region_isc' / f'{video_ver}_{region}.npy')
    R = squareform(region_isc)
    D = np.sqrt(np.maximum(0, 2 * (1 - R))) # get chord distance, effectively normalized euclidean distance of the two points as if they were normalized points on an N dim sphere.
    np.fill_diagonal(D, 0)

    dbscan = DBSCAN(eps=EPS, min_samples=MINPTS, metric='precomputed')
    clusters = dbscan.fit_predict(D)
    dbscan_clustering[region] = clusters
    ridx+=1

print()
print('Done\n')

n_regions = len(REGION_LIST)
n = len(clusters)

coassigned = np.zeros((n, n), dtype=float)
noise_count = np.zeros(n, dtype=int)

region_clustsets = []

print('calculating coassignment across regions:')
ridx=1
for region in REGION_LIST:

    print(f"\r\033[2K\t{ridx}/{len(REGION_LIST)}", end="", flush=True)

    clustlabs = np.asarray(dbscan_clustering[region])
    noise = clustlabs == -1

    same = clustlabs[:, None] == clustlabs[None, :]
    i, j = np.where(np.triu(same, k=1))
    region_clustsets.append(set(zip(i, j)))

    # Includes -1: two observations labeled noise count as co-assigned.
    coassigned += same

    # Track noise assignments separately.
    noise_count += noise

    ridx+=1

print()
print('Done\n')

co_assn = coassigned / n_regions
noise_prop = noise_count / n_regions

print('calculating pairwise Jaccard index across regions')
# calc pairwise JI for each region


n_regions = len(region_clustsets)

# Map each unique element to a column; deduplicate within each region.
element_to_col = {}
rows, cols = [], []

for i, items in enumerate(region_clustsets):
    for item in set(items):
        col = element_to_col.setdefault(item, len(element_to_col))
        rows.append(i)
        cols.append(col)

X = csr_matrix(
    (np.ones(len(rows), dtype=np.int64), (rows, cols)),
    shape=(n_regions, len(element_to_col)),
)

# Pairwise intersections, sizes, and unions.
intersections = (X @ X.T).toarray()
sizes = np.asarray(X.sum(axis=1)).ravel()
unions = sizes[:, None] + sizes[None, :] - intersections

jaccard_mat = np.divide(
    intersections,
    unions,
    out=np.full((n_regions, n_regions), np.nan, dtype=float),
    where=unions != 0,
)
np.fill_diagonal(jaccard_mat, 1.0)
# jaccard_mat = np.empty((n_regions, n_regions))
# for i, row in enumerate(region_clustsets):
#     print(f"\r\033[2K\trow: {i}", end="", flush=True)
#     for j, col in enumerate(region_clustsets):
#         jaccard_mat[i,j] = Jaccard(row, col)

print()
print('Done\n')

print('running agglometrive clustering on coassignment clustering')
dist_mat = 1-co_assn # inverse of co-assignment
consensus_cluster = AgglomerativeClustering(metric='precomputed', 
                                            linkage='average', 
                                            compute_distances=True,
                                            n_clusters=None,
                                            distance_threshold=0.5).fit(dist_mat)

con_labs = consensus_cluster.labels_

for cluster_id in np.unique(con_labs):
    members = con_labs == cluster_id
    rates = noise_prop[members]
    print(
        f"Consensus cluster {cluster_id}: "
        f"{members.sum()} subjects; "
        f"median noise rate {np.median(rates):.2f}; "
        f"range {rates.min():.2f}–{rates.max():.2f}"
    )

print('running agglometrive clustering on regional Jaccard distance')
j_dist = 1-jaccard_mat 
jaccard_cluster = AgglomerativeClustering(metric='precomputed', 
                                            linkage='average', 
                                            compute_distances=True,
                                            n_clusters=None,
                                            distance_threshold=0.5).fit(j_dist)

j_labs = jaccard_cluster.labels_


fig1, subject_order = plot_clustered_matrix(
    consensus_cluster, co_assn, subject_group,
    f"Subject co-assignment: e-{EPS:.2f}_pts-{MINPTS}", "Co-assignment",
    heatmap_cmap="viridis",
    label_cmap="Set1"
)

plt.savefig(fig_dir / f'coassignment_clustering_e-{EPS:.2f}_pts-{MINPTS}.png')
plt.show()

fig2, region_order = plot_clustered_matrix(
    jaccard_cluster, jaccard_mat, network_labels,
    f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
    heatmap_cmap="viridis",
    label_cmap="tab20",
)

cluster_counts = np.array([
    len(set(labels) - {-1})
    for labels in dbscan_clustering.values()
])
fig2.text(
    0.5, 0.935,
    (
        f"DBSCAN clusters per region: "
        f"{cluster_counts.min()}–{cluster_counts.max()} "
        f"(median {np.median(cluster_counts):g})"
    ),
    ha="center",
    va="top",
    fontsize=9,
    color="0.35",
)

plt.savefig(fig_dir / f'region_jaccard_sim_e-{EPS:.2f}_pts-{MINPTS}.png')
plt.show()


fig2, region_order = plot_clustered_matrix(
    None, jaccard_mat, network_labels,
    f"Region clustering similarity: e-{EPS:.2f}_pts-{MINPTS}", "Jaccard similarity",
    heatmap_cmap="viridis",
    label_cmap="tab20",
    show_dendrogram=False,
)

plt.savefig(fig_dir / f'region_jaccard_sim_UNORDERD_e-{EPS:.2f}_pts-{MINPTS}.png')
plt.show()

cluster_support = 1 - noise_prop
subject_order = np.argsort(-cluster_support, kind="stable")

fig1, subject_order = plot_clustered_matrix(
    None,
    co_assn,
    subject_group,
    f"Subject co-assignment: e-{EPS:.2f}_pts-{MINPTS}",
    "Co-assignment",
    heatmap_cmap="viridis",
    label_cmap="Set1",
    vmin=0,
    vmax=1,
    show_dendrogram=False,
    order=subject_order,
    continuous_annotations=cluster_support,
    continuous_cmap="magma",
    continuous_label="Fraction of regions assigning subject to a cluster",
)

fig1.savefig(
    fig_dir / f"coassignment_by_cluster_support_e-{EPS:.2f}_pts-{MINPTS}.png"
)
plt.show()

# %%

# save noise probability assignment alongside subject id.

assndf = pd.DataFrame({'subID': subjectlist, 'Age': subject_group, 'cluster_prob': cluster_support})
assndf.to_csv('subject_assignment_pairwise_Con-DMN_dbscan.csv', index=False)

# %%
