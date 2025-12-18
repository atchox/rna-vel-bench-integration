#!/usr/bin/env python3

import argparse
import os
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path


def filter_zero_cells_genes(adata: ad.AnnData) -> ad.AnnData:
    total = adata.layers["spliced"] + adata.layers["unspliced"]
    cell_sum = np.asarray(total.sum(axis=1)).ravel()
    gene_sum = np.asarray(total.sum(axis=0)).ravel()

    keep_cells = cell_sum > 0
    keep_genes = gene_sum > 0
    return adata[keep_cells, keep_genes].copy()


def preprocess_and_cluster(
    adata: ad.AnnData,
    resolution: float = 1.0,
    n_top_genes: int = 3000,
    n_neighbors: int = 30,
    n_pcs: int = 50,
    cluster_key: str = "cluster",
    do_umap: bool = True,
) -> None:
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(
        adata, n_top_genes=n_top_genes, flavor="seurat_v3", subset=False
    )
    sc.tl.pca(adata, n_comps=n_pcs, use_highly_variable=True)

    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)

    if do_umap:
        sc.tl.umap(adata)

    sc.tl.leiden(adata, resolution=resolution, key_added=cluster_key)


def timepoint_cbdir_edges(
    adata: ad.AnnData,
    cluster_key: str = "cluster",
    time_key: str = "timepoint",
    connectivities_key: str = "connectivities",
    max_out_edges_per_cluster: int = 1,
) -> None:
    if cluster_key not in adata.obs:
        raise ValueError(f"Missing adata.obs['{cluster_key}']")
    if connectivities_key not in adata.obsp:
        raise ValueError(f"Missing adata.obsp['{connectivities_key}']")

    clusters = adata.obs[cluster_key].astype(str)
    tp = adata.obs[time_key].astype(str).str.replace("E", "", regex=False).astype(float)

    # mean timepoint per cluster
    ct = tp.groupby(clusters).mean().sort_values()
    adata.uns["cbdir_cluster_time"] = ct.to_dict()

    # cluster membership indices
    clist = ct.index.to_list()
    idx = {c: np.where(clusters.values == c)[0] for c in clist}

    # adjacency via cell-cell graph
    G = adata.obsp[connectivities_key].tocsr()

    edges = []
    for a in clist:
        a_cells = idx[a]
        if a_cells.size == 0:
            continue

        # sum connectivity from all A-cells to every cell
        s = np.asarray(G[a_cells].sum(axis=0)).ravel()

        # score forward clusters by total connectivity mass
        scores = {}
        for b in clist:
            if ct[b] <= ct[a]:
                continue
            b_cells = idx[b]
            if b_cells.size == 0:
                continue
            w = float(s[b_cells].sum())
            if w > 0:
                scores[b] = w

        # keep top forward neighbors
        for b, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[
            :max_out_edges_per_cluster
        ]:
            edges.append((a, b))

    # de-duplicate preserving order
    seen = set()
    edges = [(a, b) for (a, b) in edges if not ((a, b) in seen or seen.add((a, b)))]

    adata.uns["cbdir_edges"] = edges


def integrate(count_manifest_path: Path, out_dir: Path, dataset_name: str) -> None:
    count_manifest = pd.read_csv(count_manifest_path, sep="\t")

    per_sample = []
    for _, row in count_manifest.iterrows():
        a = sc.read_h5ad(Path(row.counts_dir) / "counts_filtered" / "adata.h5ad")

        a.layers["spliced"] = a.layers["mature"]
        a.layers["unspliced"] = a.layers["nascent"]
        del a.layers["mature"]
        del a.layers["nascent"]

        for col in count_manifest.columns[5:]:
            a.obs[col] = row[col]

        a.obs_names = pd.Index(
            [f"{row.accession}-{bc}" for bc in a.obs_names], name="cell"
        )

        a = filter_zero_cells_genes(a)

        per_sample.append(a)

    merged = ad.concat(per_sample, join="outer", merge="same")
    merged = filter_zero_cells_genes(merged)
    preprocess_and_cluster(merged)
    if dataset_name == "panc-endo":
        timepoint_cbdir_edges(merged, max_out_edges_per_cluster=3)
    merged.write(out_dir / f"{dataset_name}.integrated.h5ad")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="output directory to store anndata file.",
        default=os.getcwd(),
    )
    parser.add_argument("--name", type=str, help="name of dataset", required=True)
    parser.add_argument(
        "--count.manifest",
        dest="count_manifest",
        type=Path,
        help="count manifest path",
        required=True,
    )
    args = parser.parse_args()

    integrate(args.count_manifest, args.output_dir, args.name)


if __name__ == "__main__":
    main()
