"""Functions for step 1 of scDIAGRAM: 2D change-point detection by MCMC.

Extracted from MCMC_parallel.py. The computation is unchanged: every
function receives explicitly what used to be read from global variables.

Pipeline for one cell (see `process_cell`):
    1. load the contact matrix            -> load_matrix_v1 / load_matrix_v2
    2. O/E normalisation, clipping, etc.  -> preprocess
    3. centromere / arm cropping          -> crop
    4. cumulative sums                    -> cumulative_sums
    5. Metropolis-Hastings sampling       -> run_mcmc
"""

import os
import time
from dataclasses import dataclass

import numpy as np
from cooltools.lib import numutils


@dataclass
class MCMCConfig:
    """Parameters shared by all cells (built from the command-line arguments)."""
    input_version: str          # "v1" (.npy) or "v2" (.pairs files)
    file: str                   # v1: .npy file ; v2: text file listing .pairs files
    cell_ls: list               # v2: list of .pairs files (empty for v1)
    L: int                      # number of bins of the chromosome
    resolution: int
    contact_thre: float
    binary: int
    species: str                # "hg" or "mm"
    before: int
    before_pos: int             # hg only: centromere start bin
    end_pos: int                # hg only: centromere end bin
    start: int                  # range of K (number of change points)
    end: int
    step: int
    terminate: int              # number of MCMC iterations
    out_file: str
    chr: int


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #

def load_matrix_v2(file, L, resolution):
    """Build an L x L contact matrix from a .pairs file (diagonal set to 0)."""
    Mat = np.zeros((L, L))
    with open(file, 'rt') as f:
        for line in f:
            line = line.strip()
            # Ignore empty lines and comments
            if not line or line.startswith('#'):
                continue
            bb = line.split("\t")
            source = int(bb[1]) // resolution
            target = int(bb[3]) // resolution
            if source >= L or target >= L:
                continue
            Mat[source, target] += 1
            Mat[target, source] += 1
    row, col = np.diag_indices_from(Mat)
    Mat[row, col] = 0
    return Mat


def load_matrix_v1(file, index):
    """Load a matrix from a .npy file (2D, or 3D = one matrix per cell)."""
    Mat = np.load(file)
    if len(Mat.shape) != 2:
        Mat = Mat[index, :, :]
    row, col = np.diag_indices_from(Mat)
    Mat[row, col] = 0
    return Mat


# --------------------------------------------------------------------------- #
# 2-3. Preprocessing and cropping
# --------------------------------------------------------------------------- #

def preprocess(Mat, contact_thre, binary):
    """O/E normalisation, percentile clipping, removal of the diagonal and
    first off-diagonal, optional binarisation."""
    X = Mat
    A = X
    mask = A.sum(axis=0) > 0
    OE, _, _, _ = numutils.observed_over_expected(A, mask)
    clip_percentile = contact_thre
    if np.quantile(X, contact_thre / 100) == 0:
        OE[OE > 0] = 1
    else:
        OE = np.clip(OE, 0, np.percentile(OE[mask, :][:, mask], clip_percentile))
    OE[~mask, :] = 0
    OE[:, ~mask] = 0
    X = OE.copy()

    row, col = np.diag_indices_from(X)
    X[row, col] = 0
    row = row[:-1]
    col = col[1:]
    X[row, col] = 0

    if binary == True:
        X[X > 0] = 1
    return X


def crop(X, species, before, before_pos, end_pos, resolution):
    """Keep one chromosome arm (hg) or drop the first 3 Mb (mm).

    Returns None when the requested arm does not exist.
    """
    if species == "hg":
        if before == True and before_pos != 0:
            X = X[:before_pos, :before_pos]
        elif before == True and before_pos == 0:
            print('Centromere is on the end, no small arms before centromere.')
            return None
        else:
            X = X[end_pos:, end_pos:]
    elif species == "mm":
        end_pos = 3000000 // resolution
        X = X[end_pos:, end_pos:]
    return X


# --------------------------------------------------------------------------- #
# 4. Score of a segmentation
# --------------------------------------------------------------------------- #

def cross_entropy(k, N):
    if k == 0 or k == N:
        return 0
    return k * np.log(k / N) + (N - k) * np.log(1 - k / N)


def cumulative_sums(X):
    """Tables S and S_square used to get block sums in O(1).

    X must be upper triangular.
    """
    n = X.shape[0]
    S_square = np.zeros((n + 1, n + 1))
    S = np.zeros((n + 1, n + 1))
    score1 = 0
    score2 = 0
    X_square = X ** 2
    for t in range(1, n + 1):
        if t == 1:
            score1 += X[0, 0]
            score2 += X_square[0, 0]
            S[1, 1] = score1
            S_square[1, 1] = score2
            for s in range(2, n + 1):
                inc1 = np.sum(X[:s, s - 1])
                inc2 = np.sum(X_square[:s, s - 1])
                score1 += inc1
                score2 += inc2
                S[1, s] = score1
                S_square[1, s] = score2
        else:
            score1 = X[t - 2, t - 2]
            score2 = X_square[t - 2, t - 2]
            for s in range(t, n + 1):
                score1 += X[t - 2, s - 1]
                score2 += X_square[t - 2, s - 1]
                S[t, s] = S[t - 1, s] - score1
                S_square[t, s] = S_square[t - 1, s] - score2
    return S, S_square


def logphi1(t, s, X, S, S_square, T):
    """Log-likelihood of the diagonal block [t, s]."""
    Nk = np.sum(X[t - 1:s, t - 1:s] != 0)
    N = (s - t + 1) * (s - t + 2) / 2
    if Nk == 0:
        return 0
    V1 = S_square[t, s] / Nk - (S[t, s] / Nk) ** 2
    if T > 0:
        res = -Nk * V1 / T + cross_entropy(Nk, N)
    else:
        res = cross_entropy(S[t, s], N)
    return res


def logphi2(t1, s1, t2, s2, X, S, S_square, T):
    """Log-likelihood of the off-diagonal block [t1, s1] x [t2, s2]."""
    Nk = np.sum(X[t1 - 1:s1, t2 - 1:s2] > 0)
    N = (s1 - t1 + 1) * (s2 - t2 + 1)
    if Nk == 0:
        return 0
    S1 = S[s1 + 1, t2 - 1] - S[t1, t2 - 1] - S[s1 + 1, s2] + S[t1, s2]
    S2 = S_square[s1 + 1, t2 - 1] - S_square[t1, t2 - 1] - S_square[s1 + 1, s2] + S_square[t1, s2]
    V1 = S2 / Nk - (S1 / Nk) ** 2
    if T > 0:
        res = -Nk * V1 / T + cross_entropy(Nk, N)
    else:
        res = cross_entropy(S1, N)
    return res


def comp_score(m_ls, N, X, S, S_square, T):
    """Total log-likelihood of the segmentation defined by change points m_ls."""
    m_ls = [0] + m_ls + [N]
    kT = len(m_ls)
    score = 0
    for i in range(kT - 1):
        source = m_ls[i]
        end = m_ls[i + 1]
        score += logphi1(source + 1, end, X, S, S_square, T)

    for i in range(kT - 1):
        source1 = m_ls[i]
        end1 = m_ls[i + 1]
        for j in range(i + 1, kT - 1):
            source2 = m_ls[j]
            end2 = m_ls[j + 1]
            score += logphi2(source1 + 1, end1, source2 + 1, end2, X, S, S_square, T)

    return score


# --------------------------------------------------------------------------- #
# 5. MCMC
# --------------------------------------------------------------------------- #

def run_mcmc(X, cfg, index):
    """Metropolis-Hastings search of the best change points for each K in
    range(cfg.start, cfg.end, cfg.step).

    Returns a dict {K: (change_points, log_likelihood)}. A K for which no
    proposal was ever accepted is missing from the dict.
    """
    n = X.shape[0]
    print(n)

    X = np.triu(X)
    Var = np.var(X[X != 0])
    print('var: ', Var)
    T = Var * 2  # T for variance*2.

    time0 = time.time()
    S, S_square = cumulative_sums(X)
    time1 = time.time()
    print('used time: ', time1 - time0)

    N = X.shape[0]
    Ind = np.arange(1, N)

    k_ls = np.arange(cfg.start, cfg.end, cfg.step)
    results = {}

    for k in k_ls:
        count = 0

        np.random.seed(1234)
        m_ls = np.random.choice(N - 1, size=k) + 1
        m_ls.sort()
        m_ls = list(m_ls)
        m_res = list(set(Ind) - set(m_ls))

        score = comp_score(m_ls, N, X, S, S_square, T)

        logp = 0

        res_ls = {}
        Likelih_ls = {}
        np.random.seed(1234)
        for t in range(cfg.end + 1):
            Likelih_ls[t] = -np.inf
        while True:
            m_ls_cand = m_ls.copy()

            k = len(m_ls)
            flip1 = np.random.randint(N - k - 1)
            flip2 = np.random.randint(k)
            m_ls_cand.pop(flip2)
            m_ls_cand.append(m_res[flip1])
            m_ls_cand.sort()

            score2 = comp_score(m_ls_cand, N, X, S, S_square, T)

            prob_log = (score2 - score) + (len(m_ls_cand) - len(m_ls)) * logp

            accep_log = min(0, prob_log)
            trial_prob_log = np.log(np.random.rand())
            if trial_prob_log < accep_log:
                m_ls = m_ls_cand
                m_res = list(set(Ind) - set(m_ls))
                score = score2
                k = len(m_ls)
                if score > Likelih_ls[k]:
                    res_ls[k] = m_ls
                    Likelih_ls[k] = score

            if count % 100 == 0:
                print(count, m_ls, len(m_ls), accep_log, m_ls_cand, score)
            count += 1
            if count == cfg.terminate:
                break

        k_most = k
        if k_most not in res_ls:
            print('No accepted proposal for K =', k_most, 'on cell', index)
            continue
        with open(cfg.out_file, 'a') as f:
            print(res_ls[k_most], Likelih_ls[k_most], k_most, file=f)
            print('No.', index, 'cell being processed on chr', cfg.chr, file=f)
        print(res_ls[k_most], Likelih_ls[k_most], k_most)
        results[int(k_most)] = (res_ls[k_most], Likelih_ls[k_most])

    return results


# --------------------------------------------------------------------------- #
# Full pipeline for one cell (function run by each worker)
# --------------------------------------------------------------------------- #

def process_cell(index, cfg):
    """Run the whole pipeline on cell number `index`.

    Returns the dict of `run_mcmc` ({K: (change_points, log_likelihood)}),
    or an empty dict on failure.
    """
    if cfg.input_version == "v2":
        Mat = load_matrix_v2(cfg.cell_ls[index], cfg.L, cfg.resolution)
    elif cfg.input_version == "v1":
        Mat = load_matrix_v1(cfg.file, index)
    else:
        print("Undefined input version, error...")
        return {}

    X = preprocess(Mat, cfg.contact_thre, cfg.binary)

    X = crop(X, cfg.species, cfg.before, cfg.before_pos, cfg.end_pos, cfg.resolution)
    if X is None:
        return {}

    return run_mcmc(X, cfg, index)


def save_results(results, k_ls, output_dir, output_prefix):
    """Write two files per K from the list of per-cell dicts returned by
    `process_cell` (one dict per cell, in the order of the cell list):

    - <output_dir>/<output_prefix>_k<K>.npy        : (n_cells, K) change points,
                                                     -1 for a failed cell
    - <output_dir>/<output_prefix>_k<K>_loglik.npy : (n_cells,) log-likelihood,
                                                     NaN for a failed cell

    `output_dir` is created if it does not exist.
    """
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, output_prefix)
    n_cells = len(results)
    for k in k_ls:
        k = int(k)
        change_points = np.full((n_cells, k), -1, dtype=np.int64)
        loglik = np.full(n_cells, np.nan)
        for i, res in enumerate(results):
            if k in res:
                cp, ll = res[k]
                change_points[i, :] = cp
                loglik[i] = ll
        np.save(f'{base}_k{k}.npy', change_points)
        np.save(f'{base}_k{k}_loglik.npy', loglik)
        n_failed = int(np.isnan(loglik).sum())
        print(f'K = {k}: {base}_k{k}.npy {change_points.shape}, '
              f'{n_failed} failed cell(s)')
