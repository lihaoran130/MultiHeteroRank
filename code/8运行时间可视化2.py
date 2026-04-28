# -*- coding: utf-8 -*-
"""
================================================================================
多层中心性指标 —— 真正的 Scalability 实验 (可独立运行)
================================================================================
与"64 组合 × 5 ω"基准测试不同, 本脚本专门做 scalability 研究:

    - 固定异质性配置: Homogeneous 基线 (NH1 + WH1 + TH1 同质)
    - 固定 omega = 0.5
    - 系统性扫描 每层节点数 n ∈ {50, 100, 200, 400, 800}
      → 对应总节点数 N = 3n ∈ {150, 300, 600, 1200, 2400}
    - 每个 N 重复 10 次, 取均值 + 95% 置信区间
    - 只测 5 个多层指标:
        multilayer_domirank     -> MultiHeteroRank
        MultilayerPageRank      -> ML-PageRank
        MultilayerEigenvector   -> ML-Eigen
        MultilayerBetweenness   -> ML-Between
        CoupledPageRank         -> CoupledPR

产出:
    1) Table  —— 5 指标 × 5 个 N 的 mean ± std (ms)   [CSV + LaTeX]
    2) Figure —— log-log scalability 图, 含幂律拟合 β + 95% CI + R²
                 (PDF 矢量 + PNG 600 dpi)

★ 本脚本内嵌了参考基准代码 (8运行时间.py) 里网络生成 / 张量中心性 /
  MultilayerNetwork / CoupledPageRank / run_multilayer_domirank 等所有
  必要函数, 保证独立可跑, 无需额外 import。
================================================================================
"""
import os
import time
import random
import warnings
import itertools
import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.linalg import eigsh
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════════════════
# (可选) DomiRank 外部包 —— 与参考脚本一致
# ════════════════════════════════════════════════════════════════════
try:
    import domirank as dr
    _HAS_DOMIRANK_PKG = True
except Exception:
    dr = None
    _HAS_DOMIRANK_PKG = False


# ════════════════════════════════════════════════════════════════════
# 随机种子控制 —— 与参考脚本完全一致
# ════════════════════════════════════════════════════════════════════
GLOBAL_SEED = 42


def set_global_seed(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def derive_seed(*parts) -> int:
    s = GLOBAL_SEED
    for p in parts:
        s = (s * 1000003 + int(p)) & 0x7FFFFFFF
    return s


# ════════════════════════════════════════════════════════════════════
# 三层异质网络生成器 (同参考代码)
# ════════════════════════════════════════════════════════════════════
class ThreeLayerHeterogeneousNetwork:
    def __init__(self):
        self.node_configs = {
            'NH1_同质规模': (100, 100, 100),
        }
        self.weight_configs = {
            'WH1_同质权重': {
                '第一层': {'min': 1.0, 'max': 100.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 1.0, 'max': 100.0}
            },
        }
        self.topology_configs = {
            'TH1_同质拓扑': {
                '第一层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第二层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第三层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4}
            },
        }

    def calculate_kmin(self, kbar, gamma):
        return kbar * (gamma - 2.0) / (gamma - 1)

    def sample_kappa(self, N, kmin, gamma):
        kappa = []
        for _ in range(N):
            kappa.append(kmin * np.power(1.0 - np.random.random(),
                                         1.0 / (1.0 - gamma)))
        return np.array(kappa)

    def sample_theta(self, N):
        return np.array([2.0 * np.pi * np.random.random() for _ in range(N)])

    def create_layer_network(self, kappa, theta, T, kbar):
        N = len(kappa)
        twoPI = 2 * np.pi
        links = []
        invT = 1.0 / T
        for i in range(N - 1):
            for j in range(i + 1, N):
                dTheta = N / twoPI * np.abs(np.pi - np.abs(
                    np.pi - np.abs(theta[i] - theta[j])))
                mu = np.sin(T * np.pi) / (twoPI * T * kbar)
                r = dTheta / (mu * kappa[i] * kappa[j])
                if np.random.random() < (1.0 / (1.0 + np.power(r, invT))):
                    links.append((i, j))
        return links

    def generate_power_law_weights(self, edges, min_weight, max_weight, alpha=2.0):
        weights = {}
        for edge in edges:
            u = np.random.random()
            w = min_weight * np.power(max_weight / min_weight, u)
            weights[edge] = w
            weights[(edge[1], edge[0])] = w
        return weights

    def create_three_layer_network(self, node_config, weight_config, topology_config):
        nodes = self.node_configs[node_config]
        wcfg = self.weight_configs[weight_config]
        tcfg = self.topology_configs[topology_config]
        layer_names_local = ['第一层', '第二层', '第三层']
        max_nodes = max(nodes)
        result = {'layers': [], 'edge_weights': [], 'node_mappings': []}

        for idx, (lname, N) in enumerate(zip(layer_names_local, nodes)):
            tp = tcfg[lname]
            gamma, kbar, T = tp['gamma'], tp['kbar'], tp['T']
            kmin = self.calculate_kmin(kbar, gamma)
            kappa = self.sample_kappa(N, kmin, gamma)
            theta = self.sample_theta(N)
            links = self.create_layer_network(kappa, theta, T, kbar)

            G = nx.Graph()
            G.add_nodes_from(range(N))
            G.add_edges_from(links)
            wp = wcfg[lname]
            ew = self.generate_power_law_weights(links, wp['min'], wp['max'])
            for e, w in ew.items():
                if G.has_edge(*e):
                    G.edges[e[0], e[1]]['weight'] = w

            result['layers'].append(G)
            result['edge_weights'].append(ew)
            result['node_mappings'].append({i: i + idx * max_nodes for i in range(N)})
        return result


# ════════════════════════════════════════════════════════════════════
# MultilayerNetwork + CoupledPageRank (同参考代码)
# ════════════════════════════════════════════════════════════════════
class MultilayerNetwork:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layers = {}
        self.interlayer_links = {}
        self.layer_sizes = {}

    def add_layer(self, lid, A, directed=True):
        self.layers[lid] = A.copy()
        self.layer_sizes[lid] = A.shape[0]
        if not directed:
            self.layers[lid] = (A + A.T) / 2

    def add_interlayer_links(self, i, j, M):
        if (i, j) not in self.interlayer_links:
            self.interlayer_links[(i, j)] = M.copy()
        else:
            self.interlayer_links[(i, j)] += M

    def get_layer(self, lid):
        return self.layers.get(lid, np.array([]))

    def get_interlayer_links(self, i, j):
        return self.interlayer_links.get(
            (i, j),
            np.zeros((self.layer_sizes.get(j, 0), self.layer_sizes.get(i, 0))))


class CoupledPageRank:
    def __init__(self, net, damping=0.85, feedback=None, tol=1e-6, max_iter=1000):
        self.network = net
        self.damping = damping
        self.tol = tol
        self.max_iter = max_iter
        if feedback is None:
            self.feedback = {}
            for i in net.layers:
                for j in net.layers:
                    if i != j:
                        self.feedback[(j, i)] = 0.5
        else:
            self.feedback = feedback.copy()
        self.centrality = {
            lid: np.ones(net.layer_sizes[lid]) / net.layer_sizes[lid]
            for lid in net.layers
        }

    def _trans(self, A):
        out = np.sum(A, axis=1)
        out[out == 0] = 1
        return A.T / out

    def _pr_step(self, lid, c):
        A = self.network.get_layer(lid)
        if A.size == 0:
            return c
        n = self.network.layer_sizes[lid]
        T = self._trans(A)
        return self.damping * T @ c + (1 - self.damping) * np.ones(n)

    def _fb_step(self, lid, tmp):
        cur = tmp[lid].copy()
        for src in self.network.layers:
            if src == lid:
                continue
            theta = self.feedback.get((src, lid), 0.0)
            if theta == 0.0:
                continue
            M = self.network.get_interlayer_links(src, lid)
            if M.size == 0:
                continue
            for i in range(len(cur)):
                fb_sum, norm_sum = 0.0, 0.0
                for j in range(self.network.layer_sizes[src]):
                    if M[i, j] > 0:
                        fb_sum += M[i, j] * tmp[src][j]
                        for tgt in self.network.layers:
                            if tgt != src:
                                T2 = self.network.get_interlayer_links(src, tgt)
                                if T2.size > 0:
                                    norm_sum += np.sum(T2[:, j])
                if norm_sum > 0:
                    cur[i] *= (1 + fb_sum / norm_sum) ** theta
        return cur

    def _norm(self, c):
        t = np.sum(c)
        return c / t if t > 0 else np.ones_like(c) / len(c)

    def compute_centrality(self):
        for _ in range(self.max_iter):
            old = {lid: c.copy() for lid, c in self.centrality.items()}
            tmp = {lid: self._pr_step(lid, self.centrality[lid])
                   for lid in self.network.layers}
            for lid in self.network.layers:
                tmp[lid] = self._fb_step(lid, tmp)
            for lid in self.network.layers:
                self.centrality[lid] = self._norm(tmp[lid])
            chg = sum(np.sum(np.abs(self.centrality[lid] - old[lid]))
                      for lid in self.network.layers)
            if chg < self.tol:
                break
        return self.centrality


# ════════════════════════════════════════════════════════════════════
# 张量多层中心性 (同参考代码)
# ════════════════════════════════════════════════════════════════════
class TensorMultilayerCentrality:
    def __init__(self, networks, interlayer_coupling=0.5):
        self.networks = networks
        self.num_layers = len(networks)
        self.interlayer_coupling = interlayer_coupling
        self.max_nodes = max(G.number_of_nodes() for G in networks)
        self.layer_sizes = [G.number_of_nodes() for G in networks]
        self.adjacency_tensor  = self._build_adj_tensor()
        self.interlayer_tensor = self._build_interlayer_tensor()
        self.supra_matrix      = self._build_supra_matrix()

    def _build_adj_tensor(self):
        T = np.zeros((self.max_nodes, self.max_nodes, self.num_layers))
        for li, G in enumerate(self.networks):
            A = nx.adjacency_matrix(G, weight='weight').toarray()
            n = G.number_of_nodes()
            T[:n, :n, li] = A
        return T

    def _build_interlayer_tensor(self):
        T = np.zeros((self.max_nodes, self.max_nodes,
                      self.num_layers, self.num_layers))
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    mn = min(self.networks[i].number_of_nodes(),
                             self.networks[j].number_of_nodes())
                    np.fill_diagonal(T[:mn, :mn, i, j], self.interlayer_coupling)
        return T

    def _build_supra_matrix(self):
        tot = self.max_nodes * self.num_layers
        S = np.zeros((tot, tot))
        for li, G in enumerate(self.networks):
            st = li * self.max_nodes
            A = nx.adjacency_matrix(G, weight='weight').toarray()
            n = G.number_of_nodes()
            S[st:st+n, st:st+n] = A
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    si, sj = i * self.max_nodes, j * self.max_nodes
                    mn = min(self.networks[i].number_of_nodes(),
                             self.networks[j].number_of_nodes())
                    for k in range(mn):
                        S[si+k, sj+k] = self.interlayer_coupling
        return S

    def multilayer_pagerank_tensor(self, d=0.85, max_iter=1000, tol=1e-6):
        tot = self.max_nodes * self.num_layers
        pr = np.ones(tot) / tot
        out = np.sum(self.supra_matrix, axis=1)
        out[out == 0] = 1
        T = self.supra_matrix.T / out
        for _ in range(max_iter):
            old = pr.copy()
            pr = d * (T @ pr) + (1 - d) * np.ones(tot) / tot
            if np.linalg.norm(pr - old, 1) < tol:
                break
        return pr

    def multilayer_eigenvector_tensor(self, max_iter=1000, tol=1e-6, seed=None):
        try:
            if seed is not None:
                rng = np.random.RandomState(seed)
                v0 = rng.rand(self.supra_matrix.shape[0])
            else:
                v0 = None
            vals, vecs = eigsh(self.supra_matrix, k=1, which='LA',
                               maxiter=max_iter, tol=tol, v0=v0)
            ev = np.abs(vecs[:, 0])
            t = np.sum(ev)
            return ev / t if t > 0 else ev
        except Exception:
            return self._eig_power(max_iter=max_iter, tol=tol, seed=seed)

    def _eig_power(self, max_iter=1000, tol=1e-6, seed=None):
        tot = self.supra_matrix.shape[0]
        rng = np.random.RandomState(seed) if seed is not None else np.random
        v = rng.rand(tot)
        v /= np.linalg.norm(v)
        for _ in range(max_iter):
            old = v.copy()
            v = self.supra_matrix @ v
            nv = np.linalg.norm(v)
            if nv > 0:
                v = v / nv
            if np.linalg.norm(v - old) < tol:
                break
        return np.abs(v)

    def multilayer_betweenness_tensor(self, sample_ratio=0.1, seed=None):
        tot = self.max_nodes * self.num_layers
        bet = np.zeros(tot)
        total_real = sum(G.number_of_nodes() for G in self.networks)
        sample_size = max(1, int(total_real * sample_ratio))
        supra_nodes = []
        for li, G in enumerate(self.networks):
            for n in range(G.number_of_nodes()):
                supra_nodes.append(li * self.max_nodes + n)
        pairs = list(itertools.combinations(supra_nodes, 2))
        rnd = random.Random(seed) if seed is not None else random
        if len(pairs) > sample_size:
            pairs = rnd.sample(pairs, sample_size)
        G_supra = nx.from_numpy_array(self.supra_matrix)
        for a, b in pairs:
            try:
                if a != b and G_supra.has_node(a) and G_supra.has_node(b):
                    p = nx.shortest_path(G_supra, a, b)
                    for mid in p[1:-1]:
                        bet[mid] += 1
            except Exception:
                continue
        t = np.sum(bet)
        return bet / t if t > 0 else bet


# ════════════════════════════════════════════════════════════════════
# Multilayer DomiRank (同参考代码; 包装内部/外部实现)
# ════════════════════════════════════════════════════════════════════
def multilayer_domirank_simplified(adj_list, omega_12=0.5, omega_23=0.5, omega_13=0.5,
                                   analytical=True, seed=None):
    try:
        sizes = [A.shape[0] for A in adj_list]
        tot = sum(sizes)
        S = np.zeros((tot, tot))
        off = 0
        for A in adj_list:
            n = A.shape[0]
            S[off:off+n, off:off+n] = A
            off += n
        omegas = [omega_12, omega_23, omega_13]
        off1, idx = 0, 0
        for i, A1 in enumerate(adj_list):
            n1 = A1.shape[0]
            off2 = off1 + n1
            for j in range(i+1, len(adj_list)):
                n2 = adj_list[j].shape[0]
                mn = min(n1, n2)
                w = omegas[idx] if idx < len(omegas) else 0.5
                for k in range(mn):
                    S[off1+k, off2+k] = w
                    S[off2+k, off1+k] = w
                off2 += n2
                idx += 1
            off1 += n1
        rng = np.random.RandomState(seed) if seed is not None else np.random
        v = rng.rand(tot); v /= np.linalg.norm(v)
        for _ in range(1000):
            old = v.copy()
            v = S @ v
            nv = np.linalg.norm(v)
            if nv > 0:
                v = v / nv
            if np.linalg.norm(v - old) < 1e-6:
                break
        return True, np.abs(v)
    except Exception:
        return False, np.zeros(sum(A.shape[0] for A in adj_list))


def run_multilayer_domirank(adj_list, omega, seed=None):
    if _HAS_DOMIRANK_PKG and hasattr(dr, 'multilayer_domirank_simplified'):
        try:
            return dr.multilayer_domirank_simplified(
                adj_list, omega_12=omega, omega_23=omega, omega_13=omega,
                analytical=True)
        except TypeError:
            return dr.multilayer_domirank_simplified(
                adj_list, omega_12=omega, omega_23=omega, omega_13=omega)
    return multilayer_domirank_simplified(
        adj_list, omega_12=omega, omega_23=omega, omega_13=omega,
        analytical=True, seed=seed)


# ════════════════════════════════════════════════════════════════════
# 构造"同质基线"网络, 可自定义每层节点数
# ════════════════════════════════════════════════════════════════════
LAYER_NAMES = ['第一层', '第二层', '第三层']


def make_homogeneous_network(n_per_layer: int, seed: int):
    """NH1 + WH1 + TH1, 每层 n 个节点 (覆盖 NH1 的默认 100)。"""
    random.seed(seed)
    np.random.seed(seed)
    gen = ThreeLayerHeterogeneousNetwork()
    gen.node_configs['NH1_同质规模'] = (n_per_layer, n_per_layer, n_per_layer)
    data = gen.create_three_layer_network('NH1_同质规模', 'WH1_同质权重', 'TH1_同质拓扑')

    nets = {}
    N_list = []
    for i, name in enumerate(LAYER_NAMES):
        G_u = data['layers'][i]
        N_list.append(G_u.number_of_nodes())
        G = nx.DiGraph()
        G.add_nodes_from(G_u.nodes())
        for u, v, d in G_u.edges(data=True):
            w = d.get('weight', 1.0)
            G.add_edge(u, v, weight=w)
            G.add_edge(v, u, weight=w)
        nets[name] = G
    return nets, N_list


# ════════════════════════════════════════════════════════════════════
# 单次测量 (5 个多层指标)
# ════════════════════════════════════════════════════════════════════
def measure_multilayer_once(nets, omega, base_seed):
    out = {}

    # 邻接矩阵 (for DomiRank)
    adj_list = []
    for name in LAYER_NAMES:
        G = nets[name]
        ns = list(G.nodes())
        mp = {v: i for i, v in enumerate(ns)}
        Gr = nx.relabel_nodes(G, mp)
        adj_list.append(nx.to_numpy_array(Gr, weight='weight', dtype=np.float64))

    # 张量层 (无向)
    nets_tensor = []
    for name in LAYER_NAMES:
        G = nets[name]
        ns = sorted(G.nodes())
        mp = {v: i for i, v in enumerate(ns)}
        nets_tensor.append(nx.relabel_nodes(G.to_undirected(), mp))

    # 1) MultiHeteroRank
    s = derive_seed(base_seed, 1)
    t0 = time.perf_counter()
    run_multilayer_domirank(adj_list, omega, seed=s)
    out['multilayer_domirank'] = time.perf_counter() - t0

    # 2) ML-PageRank
    t0 = time.perf_counter()
    tc = TensorMultilayerCentrality(nets_tensor, interlayer_coupling=omega)
    tc.multilayer_pagerank_tensor()
    out['MultilayerPageRank'] = time.perf_counter() - t0

    # 3) ML-Eigen
    s = derive_seed(base_seed, 3)
    t0 = time.perf_counter()
    tc = TensorMultilayerCentrality(nets_tensor, interlayer_coupling=omega)
    tc.multilayer_eigenvector_tensor(seed=s)
    out['MultilayerEigenvector'] = time.perf_counter() - t0

    # 4) ML-Between
    s = derive_seed(base_seed, 4)
    t0 = time.perf_counter()
    tc = TensorMultilayerCentrality(nets_tensor, interlayer_coupling=omega)
    tc.multilayer_betweenness_tensor(seed=s)
    out['MultilayerBetweenness'] = time.perf_counter() - t0

    # 5) CoupledPR (构建 + 迭代 + 拼接 3N 向量)
    t0 = time.perf_counter()
    mlnet = MultilayerNetwork(len(nets_tensor))
    for li, G in enumerate(nets_tensor):
        A = nx.adjacency_matrix(G, weight='weight').toarray()
        mlnet.add_layer(li, A, directed=False)
    for i in range(len(nets_tensor)):
        for j in range(len(nets_tensor)):
            if i != j:
                mn = min(nets_tensor[i].number_of_nodes(),
                         nets_tensor[j].number_of_nodes())
                M = np.zeros((nets_tensor[j].number_of_nodes(),
                              nets_tensor[i].number_of_nodes()))
                np.fill_diagonal(M[:mn, :mn], omega)
                mlnet.add_interlayer_links(i, j, M)
    cpr = CoupledPageRank(mlnet)
    cs = cpr.compute_centrality()
    max_n = max(G.number_of_nodes() for G in nets_tensor)
    vec = []
    for li in range(len(nets_tensor)):
        v = np.zeros(max_n)
        if li in cs:
            v[:len(cs[li])] = cs[li]
        vec.extend(v.tolist())
    _ = np.array(vec)
    out['CoupledPageRank'] = time.perf_counter() - t0

    return out


# ════════════════════════════════════════════════════════════════════
# 实验主循环: 扫描 N
# ════════════════════════════════════════════════════════════════════
def run_scalability(
    n_per_layer_list=(50, 100, 200, 400, 800),
    n_repeats=10,
    omega=0.5,
    global_seed=42,
    out_dir='./scalability_results/',
):
    global GLOBAL_SEED
    GLOBAL_SEED = global_seed
    os.makedirs(out_dir, exist_ok=True)
    set_global_seed(global_seed)

    print('=' * 72)
    print('Multilayer Scalability Experiment')
    print('=' * 72)
    print(f'Layer sizes n        : {list(n_per_layer_list)}')
    print(f'Total nodes N = 3n   : {[3*x for x in n_per_layer_list]}')
    print(f'Repeats per N        : {n_repeats}')
    print(f'Omega                : {omega}')
    print(f'Global seed          : {global_seed}')
    print(f'Output directory     : {out_dir}')
    print(f'DomiRank pkg loaded  : {_HAS_DOMIRANK_PKG}\n')

    rows = []
    t_all = time.perf_counter()

    for n in n_per_layer_list:
        for r in range(n_repeats):
            sd = derive_seed(global_seed, n, r)
            nets, Nlist = make_homogeneous_network(n, sd)
            N = sum(Nlist)
            t0 = time.perf_counter()
            times = measure_multilayer_once(
                nets, omega, base_seed=derive_seed(sd, 777))
            dt = time.perf_counter() - t0
            print(f'  n={n:4d}  N={N:5d}  rep={r+1:2d}/{n_repeats}  '
                  f'wall={dt:8.2f}s')
            for metric, t in times.items():
                rows.append({
                    'n_per_layer': n,
                    'total_nodes': N,
                    'rep': r,
                    'omega': omega,
                    'metric': metric,
                    'time_s': t,
                    'time_ms': t * 1000.0,
                })

    print(f'\nTotal wall time : {(time.perf_counter()-t_all)/60:.2f} min')
    df = pd.DataFrame(rows)
    raw_csv = os.path.join(out_dir, 'scalability_raw.csv')
    df.to_csv(raw_csv, index=False, encoding='utf-8-sig')
    print(f'Raw data saved  : {raw_csv}')
    return df


# ════════════════════════════════════════════════════════════════════
# 期刊排版
# ════════════════════════════════════════════════════════════════════
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Times'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'axes.linewidth': 0.8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'legend.frameon': False,
    'figure.dpi': 120,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.fontset': 'stix',
})

METRIC_DISPLAY = {
    'multilayer_domirank':   'MultiHeteroRank',
    'MultilayerPageRank':    'ML-PageRank',
    'MultilayerEigenvector': 'ML-Eigen',
    'MultilayerBetweenness': 'ML-Between',
    'CoupledPageRank':       'CoupledPR',
}
METRIC_ORDER = ['MultiHeteroRank', 'ML-PageRank', 'ML-Eigen',
                'ML-Between', 'CoupledPR']
METRIC_COLOR = {
    'MultiHeteroRank': '#e41a1c',
    'ML-PageRank':     '#66c2a5',
    'ML-Eigen':        '#fc8d62',
    'ML-Between':      '#8da0cb',
    'CoupledPR':       '#e78ac3',
}
METRIC_MARKER = {
    'MultiHeteroRank': 'o',
    'ML-PageRank':     's',
    'ML-Eigen':        '^',
    'ML-Between':      'D',
    'CoupledPR':       'v',
}


# ════════════════════════════════════════════════════════════════════
# 表: 5 指标 × 5 N (mean ± std, ms)
# ════════════════════════════════════════════════════════════════════
def build_table(df: pd.DataFrame, out_dir: str):
    df['metric_display'] = df['metric'].map(METRIC_DISPLAY)
    Ns = sorted(df['total_nodes'].unique())

    grp = df.groupby(['metric_display', 'total_nodes'])['time_ms']
    mean = grp.mean().unstack('total_nodes').reindex(METRIC_ORDER)
    std  = grp.std().unstack('total_nodes').reindex(METRIC_ORDER)

    # CSV (mean ± std)
    disp = pd.DataFrame(index=METRIC_ORDER)
    for N in Ns:
        disp[f'N={N}'] = [
            f'{mean.loc[m, N]:.3f} ± {std.loc[m, N]:.3f}' for m in METRIC_ORDER
        ]
    disp.index.name = 'Metric'
    csv_path = os.path.join(out_dir, 'Table_scalability.csv')
    disp.to_csv(csv_path, encoding='utf-8-sig')

    # mean only CSV (便于再绘图)
    mean_csv = os.path.join(out_dir, 'Table_scalability_mean.csv')
    mean.to_csv(mean_csv, encoding='utf-8-sig')

    # LaTeX booktabs
    lines = [
        r'\begin{table}[!t]',
        r'\centering',
        r'\caption{Running time (ms, mean $\pm$ std over 10 independent '
        r'replicates) of the five multilayer centrality metrics as the '
        r'total number of nodes $N$ scales from 150 to 2400. '
        r'The homogeneous baseline network is used (NH1+WH1+TH1) and '
        r'inter-layer coupling is fixed at $\omega=0.5$.}',
        r'\label{tab:scalability}',
        r'\small',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{l ' + 'r ' * len(Ns) + '}',
        r'\toprule',
        'Centrality metric & ' + ' & '.join([rf'$N={N}$' for N in Ns]) + r' \\',
        r'\midrule',
    ]
    for m in METRIC_ORDER:
        cells = [f'{mean.loc[m, N]:.2f}$\\pm${std.loc[m, N]:.2f}' for N in Ns]
        lines.append(f'{m} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    tex = os.path.join(out_dir, 'Table_scalability.tex')
    with open(tex, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print('\n--- Table ---')
    print(disp.to_string())
    print(f'\n[Table] CSV   : {csv_path}')
    print(f'[Table] LaTeX : {tex}')
    return mean, std


# ════════════════════════════════════════════════════════════════════
# 图: log-log scalability + 幂律拟合
# ════════════════════════════════════════════════════════════════════
def plot_scalability(df: pd.DataFrame, out_dir: str):
    df['metric_display'] = df['metric'].map(METRIC_DISPLAY)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    fit_rows = []

    for m in METRIC_ORDER:
        sub = df[df['metric_display'] == m]
        if sub.empty:
            continue
        g = sub.groupby('total_nodes')['time_ms'].agg(
            ['mean', 'std', 'count']).reset_index()
        g['sem']  = g['std'] / np.sqrt(g['count'])
        g['ci95'] = 1.96 * g['sem']

        x = g['total_nodes'].values.astype(float)
        y = g['mean'].values.astype(float)
        ye = g['ci95'].values.astype(float)

        c, mk = METRIC_COLOR[m], METRIC_MARKER[m]

        # 数据点 + 误差棒
        ax.errorbar(x, y, yerr=ye, fmt=mk, color=c,
                    markersize=7, linewidth=0, capsize=3,
                    markerfacecolor='white', markeredgewidth=1.4,
                    zorder=3)

        # 幂律拟合 + 拟合线
        mask = (x > 0) & (y > 0)
        lx, ly = np.log(x[mask]), np.log(y[mask])
        slope, intercept, r, _, se = stats.linregress(lx, ly)
        xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 60)
        yy = np.exp(intercept) * xx ** slope
        ax.plot(xx, yy, '-', color=c, linewidth=1.6, zorder=2,
                label=rf'{m}: $\beta={slope:.2f}\pm{1.96*se:.2f}$, '
                      rf'$R^2={r**2:.3f}$')

        fit_rows.append({
            'metric': m,
            'beta': slope, 'beta_se': se,
            'beta_ci95_low':  slope - 1.96 * se,
            'beta_ci95_high': slope + 1.96 * se,
            'intercept_log_a': intercept, 'a': np.exp(intercept),
            'R2': r ** 2,
        })

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'Total number of nodes $N = 3n$')
    ax.set_ylabel('Running time (ms)')
    ax.grid(True, which='both', linestyle=':', alpha=0.45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', fontsize=8.2,
              title=r'Empirical scaling  $t \propto N^{\beta}$',
              title_fontsize=9, labelspacing=0.35)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'Figure_scalability.{ext}'))
    plt.close(fig)

    fit_df = pd.DataFrame(fit_rows).sort_values('beta')
    fit_df.to_csv(os.path.join(out_dir, 'Figure_scalability_fit.csv'),
                  index=False, encoding='utf-8-sig')

    print('\n--- Empirical scaling exponents  t ∝ N^β ---')
    print(fit_df[['metric', 'beta', 'beta_se', 'R2']].round(3).to_string(index=False))
    print(f'\n[Figure] PDF/PNG  : {out_dir}/Figure_scalability.(pdf|png)')
    print(f'[Figure] Fit CSV  : {out_dir}/Figure_scalability_fit.csv')


# ════════════════════════════════════════════════════════════════════
# 主函数
# ════════════════════════════════════════════════════════════════════
def main():
    OUT = r'E:/traderank/钴产业链/结果3/scalability/'

    df = run_scalability(
        n_per_layer_list=(50, 100, 200, 400, 800),   # N = 150, 300, 600, 1200, 2400
        n_repeats=100,
        omega=0.5,
        global_seed=42,
        out_dir=OUT,
    )
    build_table(df, OUT)
    plot_scalability(df, OUT)

    print('\n' + '=' * 72)
    print('All done.')
    print('=' * 72)


if __name__ == '__main__':
    main()