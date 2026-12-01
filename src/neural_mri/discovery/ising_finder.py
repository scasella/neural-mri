"""Estimate conditional residual-channel associations without diagonalizing the covariance."""

import warnings
import networkx as nx
import numpy as np
from sklearn.covariance import graphical_lasso
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score


def discover(x: np.ndarray, k: int = 128, alpha: float = 0.12) -> dict:
    x = np.asarray(x, dtype=np.float64)
    # Original high-variance channels retain correlations that PCA scores would erase.
    indices = np.argsort(x.var(0))[-min(k, x.shape[1]) :]
    data = x[:, indices]
    data = (data - data.mean(0)) / np.maximum(data.std(0), 1e-9)
    marginal = data.T @ data / len(data)
    shrink = 0.04
    for _ in range(5):
        cov = (1 - shrink) * marginal + shrink * np.eye(len(indices))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                # Ill-conditioned trial iterates can have infinite log determinants.
                # Accept only a positive-definite final precision with a finite dual gap.
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    _, precision, costs = graphical_lasso(
                        cov, alpha=alpha, max_iter=250, return_costs=True
                    )
                np.linalg.cholesky(precision)
                if (
                    not np.isfinite(precision).all()
                    or not np.isfinite(costs[-1][1])
                    or abs(costs[-1][1]) > 1e-3
                ):
                    raise FloatingPointError("Precision dual gap exceeded tolerance")
            break
        except (FloatingPointError, np.linalg.LinAlgError, ConvergenceWarning):
            shrink = min(0.85, shrink * 2.5)
    else:
        raise ArithmeticError(
            "Graphical Lasso failed to converge after covariance shrinkage"
        )
    sd = np.sqrt(np.diag(precision))
    j = -precision / np.outer(sd, sd)
    np.fill_diagonal(j, 0)
    np.fill_diagonal(marginal, 0)
    result = dict(
        indices=indices.tolist(),
        j=j.tolist(),
        marginal=marginal.tolist(),
        shrinkage=shrink,
        final_dual_gap=float(costs[-1][1]),
    )
    for key, w in [("conditional", j), ("marginal", marginal)]:
        g = nx.from_numpy_array(abs(w))
        groups = (
            nx.community.louvain_communities(g, seed=71)
            if g.size(weight="weight")
            else [{i} for i in g]
        )
        labels = np.zeros(len(w), int)
        for i, group in enumerate(groups):
            labels[list(group)] = i
        result[key + "_labels"] = labels.tolist()
        result[key + "_modularity"] = (
            nx.community.modularity(g, groups) if g.size(weight="weight") else 0.0
        )
    return result


def domain_recovery(graph: dict, holdout: np.ndarray, domains: np.ndarray) -> dict:
    """Use independent prompts to label each channel by its largest absolute domain contrast."""
    x = holdout[:, graph["indices"]]
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    preferences = np.argmax(
        abs(np.stack([x[domains == d].mean(0) for d in np.unique(domains)])), axis=0
    )
    ix = np.triu_indices(len(preferences), 1)
    same = (preferences[:, None] == preferences)[ix]
    scores = [abs(np.array(graph[k])[ix]) for k in ("j", "marginal")]
    aps = [average_precision_score(same, s) for s in scores]
    delta = aps[0] - aps[1]
    rng = np.random.default_rng(71)
    null = []
    for _ in range(199):
        perm = rng.permutation(preferences)
        y = (perm[:, None] == perm)[ix]
        null.append(
            average_precision_score(y, scores[0])
            - average_precision_score(y, scores[1])
        )
    return dict(
        conditional_ap=aps[0],
        marginal_ap=aps[1],
        delta_ap=delta,
        permutation_p=(1 + np.count_nonzero(np.array(null) >= delta)) / 200,
    )
