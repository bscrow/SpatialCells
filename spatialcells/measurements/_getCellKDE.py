import numpy as np
from sklearn.neighbors import KernelDensity


def getCellKDE(
    adata,
    regions,
    phenotype_col=None,
    phenotype_subset=[],
    bandwidth=1,
    name="kde_likelihood",
    region_col="region",
):
    """Get per cell log likelihood based on a kernel density estimate.
    This can be normalized by the area of the region to be comparable across regions.
    Likelihoods will be stored in adata.obs[name].

    :param adata: Anndata object
    :param regions: A list of regions to compute the density in
    :param phenotype_col: A column name to stratify the density by. If None,
        no phenotype filter is applied.
    :param phenotype_subset: A list of cell type markers to subset the data by
    :param bandwidth: Bandwidth for the KernelDensity estimator
    :param name: Column name to store the log likelihood in
    :param region_col: Name of the column containing the region. Default is "region".
    """
    mask = adata.obs[region_col].isin(regions)
    if phenotype_col is not None:
        mask &= adata.obs[phenotype_col].isin(phenotype_subset)
    subset = adata.obs.loc[mask, ["X_centroid", "Y_centroid"]]
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(subset)
    adata.obs[name] = kde.score_samples(adata.obs[["X_centroid", "Y_centroid"]])
    return kde
