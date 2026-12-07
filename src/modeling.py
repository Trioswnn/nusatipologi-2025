"""Implementasi algoritma clustering lintas paradigma (Hard, Density-Based, dan Fuzzy/Possibilistic)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, OPTICS, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.config import RANDOM_STATE


@dataclass
class FuzzyModelResult:
    """Hasil terstruktur dari algoritma FCM, PCM, atau FPCM."""

    method: str
    n_clusters: int
    membership: np.ndarray | None
    typicality: np.ndarray | None
    centroids: np.ndarray
    objective_history: np.ndarray
    labels: np.ndarray
    n_iter: int
    elapsed_sec: float
    eta: np.ndarray | None = None


def compute_pca_2d(Xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hitung proyeksi PCA 2D khusus untuk visualisasi (bukan untuk pelatihan model)."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(Xz)
    return Xp, pca.explained_variance_ratio_


def run_kmeans(
    Xz: np.ndarray,
    n_clusters: int = 3,
    random_state: int = RANDOM_STATE,
    n_init: int = 20,
) -> tuple[np.ndarray, float, float]:
    """Jalankan K-Means pada fitur terstandardisasi; kembalikan label (1..K), inertia, waktu."""
    t0 = time.perf_counter()
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(Xz) + 1
    elapsed = time.perf_counter() - t0
    return labels, float(model.inertia_), elapsed


def run_hierarchical(
    Xz: np.ndarray,
    n_clusters: int = 3,
    linkage_method: str = "ward",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Jalankan Agglomerative Clustering dan hitung matriks linkage untuk dendrogram."""
    t0 = time.perf_counter()
    Z = linkage(Xz, method=linkage_method)
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    labels = model.fit_predict(Xz) + 1
    elapsed = time.perf_counter() - t0
    return labels, Z, elapsed


def compute_k_distances(Xz: np.ndarray, min_samples: int = 5) -> np.ndarray:
    """Hitung jarak tetangga ke-k terurut untuk menentukan kandidat epsilon DBSCAN."""
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(Xz)
    distances, _ = nn.kneighbors(Xz)
    return np.sort(distances[:, -1])


def run_dbscan(
    Xz: np.ndarray,
    eps: float = 1.1,
    min_samples: int = 5,
) -> tuple[np.ndarray, float]:
    """Jalankan DBSCAN; label -1 menandai noise (wilayah ekstrem/terisolasi)."""
    t0 = time.perf_counter()
    raw_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Xz)
    # Pertahankan -1 sebagai noise; geser cluster 0..c menjadi 1..c+1 agar konsisten
    labels = np.where(raw_labels == -1, -1, raw_labels + 1)
    elapsed = time.perf_counter() - t0
    return labels, elapsed


def run_optics(
    Xz: np.ndarray,
    min_samples: int = 5,
    xi: float = 0.05,
    min_cluster_size: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Jalankan OPTICS dan kembalikan label, reachability distance, serta urutan ordering."""
    t0 = time.perf_counter()
    model = OPTICS(min_samples=min_samples, xi=xi, min_cluster_size=min_cluster_size)
    raw_labels = model.fit_predict(Xz)
    labels = np.where(raw_labels == -1, -1, raw_labels + 1)
    ordering = model.ordering_
    reachability = model.reachability_[ordering]
    elapsed = time.perf_counter() - t0
    return labels, reachability, ordering, elapsed


def run_multistage_dbscan_kmeans(
    Xz: np.ndarray,
    dbscan_labels: np.ndarray,
    noise_k: int = 2,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Stage-2 K-Means hanya pada observasi noise (-1) hasil DBSCAN (Bab 5 Percobaan 8b)."""
    labels = dbscan_labels.copy()
    mask_noise = labels == -1
    if not np.any(mask_noise):
        return labels

    valid_clusters = labels[~mask_noise]
    offset = int(valid_clusters.max()) + 1 if len(valid_clusters) > 0 else 1
    X_noise = Xz[mask_noise]

    if len(X_noise) >= 2 and noise_k >= 2 and len(X_noise) > noise_k:
        km = KMeans(n_clusters=noise_k, random_state=random_state, n_init=20)
        noise_sub = km.fit_predict(X_noise)
    else:
        noise_sub = np.zeros(len(X_noise), dtype=int)

    labels[mask_noise] = noise_sub + offset
    return labels


def _squared_euclidean(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Hitung matriks jarak kuadrat Euclidean antara n objek (n, p) dan K centroid (p, K)."""
    diff = X[:, None, :] - V.T[None, :, :]
    return np.sum(diff ** 2, axis=2)


def run_fcm(
    Xz: np.ndarray,
    n_clusters: int = 3,
    w: float = 1.5,
    max_iter: int = 1000,
    tol: float = 1e-5,
    random_state: int = RANDOM_STATE,
) -> FuzzyModelResult:
    """Implementasi Fuzzy C-Means (FCM) berbasis optimasi iteratif."""
    t0 = time.perf_counter()
    X = np.asarray(Xz, dtype=float)
    n, p = X.shape
    rng = np.random.default_rng(random_state)

    mu = rng.random((n, n_clusters))
    mu = mu / mu.sum(axis=1, keepdims=True)
    V = np.zeros((p, n_clusters), dtype=float)
    obj_hist: list[float] = []

    for t in range(max_iter):
        weights = mu ** w
        V = (X.T @ weights) / np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
        d2 = _squared_euclidean(X, V)
        obj = float(np.sum(weights * d2))
        obj_hist.append(obj)

        if t > 0 and abs(obj_hist[t] - obj_hist[t - 1]) < tol:
            break

        d2_safe = np.maximum(d2, 1e-12)
        inv_dist = d2_safe ** (-1.0 / (w - 1.0))
        mu = inv_dist / inv_dist.sum(axis=1, keepdims=True)

    labels = np.argmax(mu, axis=1) + 1
    elapsed = time.perf_counter() - t0
    return FuzzyModelResult(
        method="FCM",
        n_clusters=n_clusters,
        membership=mu,
        typicality=None,
        centroids=V,
        objective_history=np.array(obj_hist),
        labels=labels,
        n_iter=len(obj_hist),
        elapsed_sec=elapsed,
    )


def run_pcm(
    Xz: np.ndarray,
    u_init: np.ndarray,
    v_init: np.ndarray,
    w: float = 1.5,
    ka: float = 1.2,
    max_iter: int = 1000,
    tol: float = 1e-5,
) -> FuzzyModelResult:
    """Implementasi Possibilistic C-Means (PCM) diinisialisasi dari solusi FCM (Bab 6)."""
    t0 = time.perf_counter()
    X = np.asarray(Xz, dtype=float)
    U0 = np.asarray(u_init, dtype=float)
    V = np.asarray(v_init, dtype=float).copy()
    n_clusters = V.shape[1]

    d2_init = _squared_euclidean(X, V)
    w0 = U0 ** w
    eta = ka * np.sum(w0 * d2_init, axis=0) / np.maximum(np.sum(w0, axis=0), 1e-12)
    eta = np.maximum(eta, 1e-12)

    T = U0.copy()
    obj_hist: list[float] = []

    for t in range(max_iter):
        d2 = _squared_euclidean(X, V)
        T = 1.0 / (1.0 + (d2 / eta[None, :]) ** (1.0 / (w - 1.0)))

        tw = T ** w
        V = (X.T @ tw) / np.maximum(tw.sum(axis=0, keepdims=True), 1e-12)
        d2 = _squared_euclidean(X, V)

        obj = float(np.sum(tw * d2) + np.sum(eta[None, :] * ((1.0 - T) ** w)))
        obj_hist.append(obj)

        if t > 0 and abs(obj_hist[t] - obj_hist[t - 1]) < tol:
            break

    labels = np.argmax(T, axis=1) + 1
    elapsed = time.perf_counter() - t0
    return FuzzyModelResult(
        method="PCM",
        n_clusters=n_clusters,
        membership=None,
        typicality=T,
        centroids=V,
        objective_history=np.array(obj_hist),
        labels=labels,
        n_iter=len(obj_hist),
        elapsed_sec=elapsed,
        eta=eta,
    )


def run_fpcm(
    Xz: np.ndarray,
    n_clusters: int = 3,
    w: float = 1.5,
    ta: float = 1.8,
    max_iter: int = 1000,
    tol: float = 1e-5,
    random_state: int = RANDOM_STATE,
) -> FuzzyModelResult:
    """Implementasi Fuzzy Possibilistic C-Means (FPCM) berbasis optimasi iteratif."""
    t0 = time.perf_counter()
    X = np.asarray(Xz, dtype=float)
    n, _ = X.shape
    rng = np.random.default_rng(random_state)

    U = rng.random((n, n_clusters))
    U = U / U.sum(axis=1, keepdims=True)
    uw = U ** w
    V = (X.T @ uw) / np.maximum(uw.sum(axis=0, keepdims=True), 1e-12)
    T = np.zeros_like(U)
    obj_hist: list[float] = []

    for t in range(max_iter):
        d2 = np.maximum(_squared_euclidean(X, V), 1e-12)
        t_raw = d2 ** (-1.0 / (ta - 1.0))
        T = t_raw / t_raw.sum(axis=0, keepdims=True)

        combined_w = (U ** w) + (T ** ta)
        V = (X.T @ combined_w) / np.maximum(combined_w.sum(axis=0, keepdims=True), 1e-12)
        d2 = np.maximum(_squared_euclidean(X, V), 1e-12)

        obj = float(np.sum(d2 * combined_w))
        obj_hist.append(obj)

        if t > 0 and abs(obj_hist[t] - obj_hist[t - 1]) < tol:
            break

        inv_dist = d2 ** (-1.0 / (w - 1.0))
        U = inv_dist / inv_dist.sum(axis=1, keepdims=True)

    labels = np.argmax(U, axis=1) + 1
    elapsed = time.perf_counter() - t0
    return FuzzyModelResult(
        method="FPCM",
        n_clusters=n_clusters,
        membership=U,
        typicality=T,
        centroids=V,
        objective_history=np.array(obj_hist),
        labels=labels,
        n_iter=len(obj_hist),
        elapsed_sec=elapsed,
    )
