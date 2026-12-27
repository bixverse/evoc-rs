# evoc-rs

EVoC clustering for high-dimensional embeddings. The
[Rust crate](https://github.com/bixverse/evoc-rs) does the work; this is a
thin scikit-learn shaped layer over it.

## How it works

<div class="grid cards" markdown>

-   ![Scatter of points forming three blobs, with scattered noise](img/vectors.png)

    **1. Your vectors**

    1,460 points in 64 dimensions. A flat view shows three blobs, but each
    holds three subgroups.

-   ![One blob of points joined to their neighbours, one point's 15 links in yellow](img/graph.png)

    **2. Neighbour graph**

    Every point is linked to its 15 nearest neighbours in all 64 dimensions.
    Zoomed on one blob: one point's links in yellow, faint lines for 5 per point.

-   ![Nine separate point clouds joined by a yellow tree](img/tree.png)

    **3. Small embedding, then a tree**

    The graph is laid out in 4 dimensions and a minimum spanning tree is built
    over that layout. The nine subgroups come apart.

-   ![Nine coloured clouds, outlined in three groups of three](img/layers.png)

    **4. Layers of clusters**

    Colours are the 9 clusters of the layer `labels_` picks, outlines the 3
    clusters of a coarser layer. A third, finer layer (13 clusters, 38% noise)
    is not drawn.

</div>

A real run on made-up data (three groups of three subgroups, plus 20 noise
points). Panels 1 and 2 show the input's first two principal components, panels
3 and 4 those of the embedding. Most noise points still get a cluster. I picked
a run that shows both scales; most random draws of this data give no 3-cluster
layer.

## Install

```bash
uv pip install evoc-rs
```

```python
import numpy as np
import evoc_rs

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(c * 20, 1, (500, 32)) for c in range(4)]).astype(np.float32)

model = evoc_rs.EVoC(n_neighbours=15).fit(X)
model.labels_
```

## What EVoC does differently

Most density-based clustering runs on your data as it stands. EVoC embeds the
kNN graph first, with a UMAP-like optimiser, then builds an MST over *that* and
pulls clusters out by persistence. Two consequences follow.

It is fast on wide data. The expensive stages see a 4-to-16 dimensional
embedding, not your 768-dimensional one, and the original space is only touched
by the kNN search and by the embedding's starting layout.

And you get a hierarchy, not a labelling. `cluster_layers_` holds one labelling
per granularity, `persistence_scores_` says how stable each is, and `labels_`
picks the most stable for you. That last part is a convenience, not the answer:
the layers either side can be the interesting ones. See
[the cluster hierarchy](hierarchy.md).

## Where to go next

[Quickstart](quickstart.md) is the five-minute version.
[kNN backends](backends.md) covers the eight graph builders, when the default
is wrong, and the experimental MLX ones for Apple Silicon. [GPU](gpu.md) covers
`EVoCGpu` and when it pays off.
[Changelog](https://github.com/bixverse/evoc-rs/blob/main/python/CHANGELOG.md)
covers what changed in this package. It versions separately from the Rust crate,
which keeps its own.

## Credit

Port of [evoc](https://github.com/TutteInstitute/evoc) by Leland McInnes. Where
behaviour diverges, the Python original is the source of truth.
