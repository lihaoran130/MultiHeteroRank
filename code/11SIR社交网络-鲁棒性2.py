import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import sys
from scipy import sparse
from scipy.sparse.linalg import eigsh, norm
from sklearn.preprocessing import normalize
import pandas as pd
import os
import itertools
import warnings

warnings.filterwarnings('ignore')

# 设置matplotlib参数以符合学术期刊标准 - 统一增大字体
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 16,              # 基础字体大小（从10增大到14）
    'axes.labelsize': 16,         # 坐标轴标签（从11增大到16）
    'axes.titlesize': 18,         # 子图标题（从12增大到18）
    'xtick.labelsize': 16,        # x轴刻度（从10增大到14）
    'ytick.labelsize': 16,        # y轴刻度（从10增大到14）
    'legend.fontsize': 16,        # 图例字体（从9增大到12）
    'legend.title_fontsize': 16,  # 图例标题字体
    'figure.titlesize': 20,       # 总标题（从13增大到20）
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'pdf.fonttype': 42,           # 使PDF中的文字可编辑
    'ps.fonttype': 42,            # 使EPS中的文字可编辑
})

# 导入domirank模块
try:
    sys.path.append('E:/网络/python/traderank/单进程domirank/')
    import domirank as dr
except ImportError:
    print("警告: domirank模块未找到，MultiLayer DomiRank将不可用")
    dr = None

# 设置随机种子
random.seed(42)
np.random.seed(42)

# ⭐ 全局层间耦合参数
INTERLAYER_COUPLING = 0.5  # 层间耦合强度 omega
BETA_INTER = 0.5  # SIR模型层间传播概率

# ⭐ 新增：初始感染比例参数
INITIAL_INFECTION_RATIO = 0.01  # 初始感染1%的节点

# ⭐ 新增：Y轴范围参数
Y_AXIS_MIN = 0
Y_AXIS_MAX = 0.8

# 创建输出目录
output_dir = 'E:/traderank/钴产业链/结果3/社交网络sir/fb-tw'
os.makedirs(output_dir, exist_ok=True)


# ========================================================================
# 张量方法多层网络中心性计算类 - ⭐ 修改为返回2N维向量
# ========================================================================

class MultilayerNetwork:
    """
    Class to represent a multilayer network structure
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layers = {}
        self.interlayer_links = {}
        self.layer_sizes = {}

    def add_layer(self, layer_id: int, adjacency_matrix: np.ndarray, directed: bool = True):
        self.layers[layer_id] = adjacency_matrix.copy()
        self.layer_sizes[layer_id] = adjacency_matrix.shape[0]
        if not directed:
            self.layers[layer_id] = (adjacency_matrix + adjacency_matrix.T) / 2

    def add_interlayer_links(self, layer_from: int, layer_to: int, link_matrix: np.ndarray):
        if (layer_from, layer_to) not in self.interlayer_links:
            self.interlayer_links[(layer_from, layer_to)] = link_matrix.copy()
        else:
            self.interlayer_links[(layer_from, layer_to)] += link_matrix

    def get_layer(self, layer_id: int) -> np.ndarray:
        return self.layers.get(layer_id, np.array([]))

    def get_interlayer_links(self, layer_from: int, layer_to: int) -> np.ndarray:
        return self.interlayer_links.get((layer_from, layer_to),
                                         np.zeros((self.layer_sizes.get(layer_to, 0),
                                                   self.layer_sizes.get(layer_from, 0))))


class CoupledPageRank:
    """
    Implementation of the Coupled PageRank algorithm for multilayer networks
    ⭐ 修改：新增返回2N维向量的方法，支持自定义层间耦合强度
    """

    def __init__(self, multilayer_network: MultilayerNetwork,
                 damping_factor: float = 0.85,
                 feedback_strength=None,
                 tolerance: float = 1e-6,
                 max_iterations: int = 1000):
        self.network = multilayer_network
        self.damping_factor = damping_factor
        self.tolerance = tolerance
        self.max_iterations = max_iterations

        if feedback_strength is None:
            self.feedback_strength = {}
            for layer_i in self.network.layers.keys():
                for layer_j in self.network.layers.keys():
                    if layer_i != layer_j:
                        # ⭐ 使用全局层间耦合参数
                        self.feedback_strength[(layer_j, layer_i)] = INTERLAYER_COUPLING
        else:
            self.feedback_strength = feedback_strength.copy()

        self.centrality = {}
        for layer_id in self.network.layers.keys():
            n_nodes = self.network.layer_sizes[layer_id]
            self.centrality[layer_id] = np.ones(n_nodes) / n_nodes

        self.convergence_history = []

    def _compute_transition_matrix(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        n = adjacency_matrix.shape[0]
        out_degrees = np.sum(adjacency_matrix, axis=1)
        out_degrees[out_degrees == 0] = 1
        transition_matrix = adjacency_matrix.T / out_degrees
        return transition_matrix

    def _pagerank_step(self, layer_id: int, centrality: np.ndarray) -> np.ndarray:
        adj_matrix = self.network.get_layer(layer_id)
        if adj_matrix.size == 0:
            return centrality
        n_nodes = self.network.layer_sizes[layer_id]
        transition_matrix = self._compute_transition_matrix(adj_matrix)
        new_centrality = (self.damping_factor * transition_matrix @ centrality +
                          (1 - self.damping_factor) * np.ones(n_nodes))
        return new_centrality

    def _feedback_step(self, layer_id: int, temp_centrality) -> np.ndarray:
        current_centrality = temp_centrality[layer_id].copy()
        for source_layer in self.network.layers.keys():
            if source_layer == layer_id:
                continue
            theta = self.feedback_strength.get((source_layer, layer_id), 0.0)
            if theta == 0.0:
                continue
            interlayer_matrix = self.network.get_interlayer_links(source_layer, layer_id)
            if interlayer_matrix.size == 0:
                continue
            for i in range(len(current_centrality)):
                feedback_sum = 0.0
                normalization_sum = 0.0
                for j in range(self.network.layer_sizes[source_layer]):
                    if interlayer_matrix[i, j] > 0:
                        feedback_sum += interlayer_matrix[i, j] * temp_centrality[source_layer][j]
                        for target_layer in self.network.layers.keys():
                            if target_layer != source_layer:
                                target_interlayer = self.network.get_interlayer_links(source_layer, target_layer)
                                if target_interlayer.size > 0:
                                    normalization_sum += np.sum(target_interlayer[:, j])
                if normalization_sum > 0:
                    feedback_factor = (1 + feedback_sum / normalization_sum) ** theta
                    current_centrality[i] *= feedback_factor
        return current_centrality

    def _normalize_centrality(self, centrality: np.ndarray) -> np.ndarray:
        total = np.sum(centrality)
        if total > 0:
            return centrality / total
        else:
            return np.ones(len(centrality)) / len(centrality)

    def compute_centrality(self) -> dict:
        for iteration in range(self.max_iterations):
            temp_centrality = {}
            old_centrality = {}
            for layer_id in self.network.layers.keys():
                old_centrality[layer_id] = self.centrality[layer_id].copy()
            for layer_id in self.network.layers.keys():
                temp_centrality[layer_id] = self._pagerank_step(layer_id, self.centrality[layer_id])
            for layer_id in self.network.layers.keys():
                self.centrality[layer_id] = self._feedback_step(layer_id, temp_centrality)
                self.centrality[layer_id] = self._normalize_centrality(self.centrality[layer_id])
            total_change = 0
            for layer_id in self.network.layers.keys():
                layer_change = np.sum(np.abs(self.centrality[layer_id] - old_centrality[layer_id]))
                total_change += layer_change
            self.convergence_history.append(total_change)
            if total_change < self.tolerance:
                print(f"CoupledPageRank converged at iteration {iteration + 1}")
                break
        return self.centrality

    def compute_centrality_2n_vector(self, num_nodes: int) -> np.ndarray:
        """
        ⭐ 新增：计算并返回完整的2N维向量
        """
        self.compute_centrality()

        # 构建2N维向量: [layer0的N个节点, layer1的N个节点]
        vector_2n = np.zeros(num_nodes * 2)

        layer_ids = sorted(self.network.layers.keys())
        for layer_idx, layer_id in enumerate(layer_ids):
            layer_centrality = self.centrality[layer_id]
            start_idx = layer_idx * num_nodes
            for i in range(min(num_nodes, len(layer_centrality))):
                vector_2n[start_idx + i] = layer_centrality[i]

        return vector_2n


class TensorMultilayerCentrality:
    """
    Implementation of tensor-based multilayer network centrality measures
    ⭐ 修改：所有方法返回完整的2N维向量而不是聚合结果
    ⭐ 修改：显式使用interlayer_coupling参数
    ⭐ 修改：移除了MultilayerBetweenness方法
    """

    def __init__(self, networks, interlayer_coupling=None):
        self.networks = networks
        self.num_layers = len(networks)
        # ⭐ 使用传入的参数或全局参数
        self.interlayer_coupling = interlayer_coupling if interlayer_coupling is not None else INTERLAYER_COUPLING
        self.max_nodes = max(G.number_of_nodes() for G in networks)
        self.adjacency_tensor = self._create_adjacency_tensor()
        self.interlayer_tensor = self._create_interlayer_tensor()
        self.supra_matrix = self._create_supra_adjacency_matrix()

    def _create_adjacency_tensor(self):
        tensor = np.zeros((self.max_nodes, self.max_nodes, self.num_layers))
        for layer_idx, G in enumerate(self.networks):
            adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
            n_nodes = G.number_of_nodes()
            tensor[:n_nodes, :n_nodes, layer_idx] = adj_matrix
        return tensor

    def _create_interlayer_tensor(self):
        interlayer = np.zeros((self.max_nodes, self.max_nodes, self.num_layers, self.num_layers))
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    min_nodes = min(self.networks[i].number_of_nodes(),
                                    self.networks[j].number_of_nodes())
                    # ⭐ 使用self.interlayer_coupling
                    np.fill_diagonal(interlayer[:min_nodes, :min_nodes, i, j],
                                     self.interlayer_coupling)
        return interlayer

    def _create_supra_adjacency_matrix(self):
        total_nodes = self.max_nodes * self.num_layers
        supra_matrix = np.zeros((total_nodes, total_nodes))
        for layer_idx, G in enumerate(self.networks):
            start_idx = layer_idx * self.max_nodes
            adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
            n_nodes = G.number_of_nodes()
            supra_matrix[start_idx:start_idx + n_nodes,
            start_idx:start_idx + n_nodes] = adj_matrix
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    start_i = i * self.max_nodes
                    start_j = j * self.max_nodes
                    min_nodes = min(self.networks[i].number_of_nodes(),
                                    self.networks[j].number_of_nodes())
                    for k in range(min_nodes):
                        # ⭐ 使用self.interlayer_coupling
                        supra_matrix[start_i + k, start_j + k] = self.interlayer_coupling
        return supra_matrix

    def multilayer_pagerank_tensor_2n_vector(self, damping_factor=0.85, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改：返回完整的2N维PageRank向量
        """
        total_nodes = self.max_nodes * self.num_layers
        pagerank_vector = np.ones(total_nodes) / total_nodes
        out_degrees = np.sum(self.supra_matrix, axis=1)
        out_degrees[out_degrees == 0] = 1
        transition_matrix = self.supra_matrix.T / out_degrees

        for iteration in range(max_iter):
            old_vector = pagerank_vector.copy()
            pagerank_vector = (damping_factor * (transition_matrix @ pagerank_vector) +
                               (1 - damping_factor) * np.ones(total_nodes) / total_nodes)
            if np.linalg.norm(pagerank_vector - old_vector, ord=1) < tolerance:
                break

        # ⭐ 直接返回2N维向量，不做聚合
        return pagerank_vector

    def multilayer_eigenvector_tensor_2n_vector(self, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改：返回完整的2N维特征向量
        """
        try:
            eigenvalues, eigenvectors = eigsh(self.supra_matrix, k=1, which='LA',
                                              maxiter=max_iter, tol=tolerance)
            principal_eigenvector = np.abs(eigenvectors[:, 0])
            principal_eigenvector = principal_eigenvector / np.sum(principal_eigenvector)
            # ⭐ 直接返回2N维向量
            return principal_eigenvector
        except Exception as e:
            return self._eigenvector_power_iteration_2n_vector()

    def _eigenvector_power_iteration_2n_vector(self, max_iter=1000, tolerance=1e-6):
        """⭐ Fallback: 返回2N维向量"""
        total_nodes = self.supra_matrix.shape[0]
        eigenvector = np.random.rand(total_nodes)
        eigenvector = eigenvector / np.linalg.norm(eigenvector)

        for iteration in range(max_iter):
            old_vector = eigenvector.copy()
            eigenvector = self.supra_matrix @ eigenvector
            norm_val = np.linalg.norm(eigenvector)
            if norm_val > 0:
                eigenvector = eigenvector / norm_val
            else:
                break
            if np.linalg.norm(eigenvector - old_vector) < tolerance:
                break

        # ⭐ 直接返回2N维向量
        return np.abs(eigenvector)


# ========================================================================
# 原始代码的函数
# ========================================================================

def read_multiplex(path, N):
    """读取多层网络数据"""
    graphs = []
    g = nx.Graph()
    for i in range(N):
        g.add_node(i)

    with open(path, "r") as lines:
        cur_id = 1
        for l in lines:
            elems = l.strip().split()
            if len(elems) < 3:
                continue
            layer_id = int(elems[0])
            if cur_id != layer_id:
                graphs.append(g)
                g = nx.Graph()
                for i in range(N):
                    g.add_node(i)
                cur_id = layer_id
            node_id_1 = int(elems[1]) - 1
            node_id_2 = int(elems[2]) - 1
            if node_id_1 == node_id_2:
                continue
            weight = float(elems[3]) if len(elems) > 3 else 1.0
            g.add_edge(node_id_1, node_id_2, weight=weight)
    graphs.append(g)
    return graphs


def merge_two_layers(G1, G2):
    """合并两层网络 - 边权重相加"""
    all_nodes = set(G1.nodes()) | set(G2.nodes())
    merged_graph = nx.Graph()
    merged_graph.add_nodes_from(all_nodes)
    edge_weights = {}
    for G in [G1, G2]:
        for u, v, data in G.edges(data=True):
            edge = (u, v) if u < v else (v, u)
            weight = data.get('weight', 1.0)
            edge_weights[edge] = edge_weights.get(edge, 0) + weight
    for (u, v), total_weight in edge_weights.items():
        merged_graph.add_edge(u, v, weight=total_weight)
    return merged_graph


def nx_to_sparse_matrix(G, nodelist=None, weight='weight'):
    """将NetworkX图转换为scipy稀疏矩阵"""
    try:
        sparse_adj = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight,
                                              dtype=np.float64, format='csr')
        return sparse_adj
    except Exception as e:
        print(f"稀疏矩阵转换失败: {e}")
        if nodelist is None:
            nodelist = list(G.nodes())
        n = len(nodelist)
        node_to_idx = {node: i for i, node in enumerate(nodelist)}
        rows, cols, data = [], [], []
        for u, v, d in G.edges(data=True):
            if u in node_to_idx and v in node_to_idx:
                i, j = node_to_idx[u], node_to_idx[v]
                w = d.get(weight, 1.0)
                rows.append(i)
                cols.append(j)
                data.append(w)
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)


def ensure_complete_centrality(centrality_dict, all_nodes, default_value=0.0):
    """确保中心性字典包含所有节点"""
    complete_dict = {}
    for node in all_nodes:
        if node in centrality_dict:
            complete_dict[node] = centrality_dict[node]
        else:
            complete_dict[node] = default_value
    return complete_dict


def compute_tensor_centralities_2n_vector(G1, G2, all_nodes):
    """
    ⭐ 修改：计算张量方法的多层网络中心性指标，返回2N维向量
    ⭐ 显式使用INTERLAYER_COUPLING参数
    ⭐ 移除了MultilayerBetweenness
    """
    print(f"  计算张量方法中心性指标（2N维向量版本, omega={INTERLAYER_COUPLING}）...")

    # 节点重映射
    node_mapping = {original_id: new_id for new_id, original_id in enumerate(all_nodes)}
    reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

    G1_remapped = nx.relabel_nodes(G1, node_mapping)
    G2_remapped = nx.relabel_nodes(G2, node_mapping)

    networks = [G1_remapped, G2_remapped]
    num_nodes = len(all_nodes)

    tensor_centralities = {}

    # ⭐ 保存公共信息
    tensor_centralities['tensor_reverse_mapping'] = reverse_mapping
    tensor_centralities['tensor_num_nodes'] = num_nodes

    # 1. MultilayerPageRank - ⭐ 返回2N维向量，使用omega=0.5
    try:
        print(f"    计算 MultilayerPageRank (2N维向量, omega={INTERLAYER_COUPLING})...")
        tensor_calc = TensorMultilayerCentrality(networks, interlayer_coupling=INTERLAYER_COUPLING)
        pagerank_vector = tensor_calc.multilayer_pagerank_tensor_2n_vector()

        tensor_centralities['MultilayerPageRank_vector'] = pagerank_vector
        tensor_centralities['MultilayerPageRank'] = {node: 0.0 for node in all_nodes}  # dummy
        print(f"      ✓ MultilayerPageRank计算成功 (2N={len(pagerank_vector)}维)")
    except Exception as e:
        print(f"      MultilayerPageRank计算失败: {e}")
        tensor_centralities['MultilayerPageRank'] = {node: 0.0 for node in all_nodes}

    # 2. MultilayerEigenvector - ⭐ 返回2N维向量，使用omega=0.5
    try:
        print(f"    计算 MultilayerEigenvector (2N维向量, omega={INTERLAYER_COUPLING})...")
        tensor_calc = TensorMultilayerCentrality(networks, interlayer_coupling=INTERLAYER_COUPLING)
        eigenvector_vector = tensor_calc.multilayer_eigenvector_tensor_2n_vector()

        tensor_centralities['MultilayerEigenvector_vector'] = eigenvector_vector
        tensor_centralities['MultilayerEigenvector'] = {node: 0.0 for node in all_nodes}  # dummy
        print(f"      ✓ MultilayerEigenvector计算成功 (2N={len(eigenvector_vector)}维)")
    except Exception as e:
        print(f"      MultilayerEigenvector计算失败: {e}")
        tensor_centralities['MultilayerEigenvector'] = {node: 0.0 for node in all_nodes}

    # 3. CoupledPageRank - ⭐ 返回2N维向量，使用omega=0.5
    try:
        print(f"    计算 CoupledPageRank (2N维向量, omega={INTERLAYER_COUPLING})...")
        multilayer_net = MultilayerNetwork(len(networks))
        for layer_idx, G in enumerate(networks):
            adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
            multilayer_net.add_layer(layer_idx, adj_matrix, directed=False)
        for i in range(len(networks)):
            for j in range(len(networks)):
                if i != j:
                    min_nodes = min(networks[i].number_of_nodes(),
                                    networks[j].number_of_nodes())
                    interlayer_matrix = np.zeros((networks[j].number_of_nodes(),
                                                  networks[i].number_of_nodes()))
                    # ⭐ 使用全局INTERLAYER_COUPLING参数
                    np.fill_diagonal(interlayer_matrix[:min_nodes, :min_nodes], INTERLAYER_COUPLING)
                    multilayer_net.add_interlayer_links(i, j, interlayer_matrix)

        coupled_pr = CoupledPageRank(multilayer_net)
        coupled_vector = coupled_pr.compute_centrality_2n_vector(num_nodes)

        tensor_centralities['CoupledPageRank_vector'] = coupled_vector
        tensor_centralities['CoupledPageRank'] = {node: 0.0 for node in all_nodes}  # dummy
        print(f"      ✓ CoupledPageRank计算成功 (2N={len(coupled_vector)}维)")
    except Exception as e:
        print(f"      CoupledPageRank计算失败: {e}")
        tensor_centralities['CoupledPageRank'] = {node: 0.0 for node in all_nodes}

    return tensor_centralities


def calculate_centralities_merged(G1, G2):
    """计算中心性指标（包含原有的和新的张量方法 - 2N维向量版本，移除了MultilayerBetweenness）"""
    all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))
    num_nodes = len(all_nodes)
    merged_graph = merge_two_layers(G1, G2)

    centralities = {}

    # 节点重映射
    node_mapping = {original_id: new_id for new_id, original_id in enumerate(all_nodes)}
    reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

    G1_remapped = nx.relabel_nodes(G1, node_mapping)
    G2_remapped = nx.relabel_nodes(G2, node_mapping)
    merged_remapped = nx.relabel_nodes(merged_graph, node_mapping)

    # ========== 1. MultiLayer DomiRank (已是2N维向量) ==========
    if dr is not None:
        try:
            print(f"  计算 MultiHeteroRank (2N维向量直接排序, omega_12={INTERLAYER_COUPLING})...")
            nodelist_sequential = list(range(num_nodes))
            sparse_adj1 = nx_to_sparse_matrix(G1_remapped, nodelist=nodelist_sequential, weight='weight')
            sparse_adj2 = nx_to_sparse_matrix(G2_remapped, nodelist=nodelist_sequential, weight='weight')
            adjacency_matrices = [sparse_adj1, sparse_adj2]

            # ⭐ 使用omega_12=0.5（全局参数）
            success, multilayer_centrality = dr.multilayer_domirank_simplified(
                adjacency_matrices,
                omega_12=INTERLAYER_COUPLING,  # ⭐ 修改：从1改为0.5
                omega_23=0,
                omega_13=0,
                analytical=True
            )

            if success:
                centralities['DomiRank_vector'] = multilayer_centrality
                centralities['DomiRank_reverse_mapping'] = reverse_mapping
                centralities['DomiRank_num_nodes'] = num_nodes
                centralities['DomiRank'] = {node: 0.0 for node in all_nodes}
                print(f"    ✓ MultiHeteroRank计算成功 (2N={len(multilayer_centrality)}维)")
            else:
                print("  MultiHeteroRank计算失败")
                centralities['DomiRank'] = {node: 0.0 for node in all_nodes}
        except Exception as e:
            print(f"  MultiHeteroRank计算出错: {e}")
            centralities['DomiRank'] = {node: 0.0 for node in all_nodes}
    else:
        print("  DomiRank模块未加载")
        centralities['DomiRank'] = {node: 0.0 for node in all_nodes}

    # ========== 2-8. 其他中心性指标（基于合并网络）==========
    print("  在合并网络上计算其他中心性指标...")

    centralities['Degree'] = nx.degree_centrality(merged_graph)

    # Weighted Degree
    weighted_degree = {}
    for node in all_nodes:
        if merged_graph.has_node(node):
            wd = sum(data.get('weight', 1.0)
                     for _, _, data in merged_graph.edges(node, data=True))
            weighted_degree[node] = wd
        else:
            weighted_degree[node] = 0.0
    max_wd = max(weighted_degree.values()) if weighted_degree else 1
    if max_wd > 0:
        weighted_degree = {k: v / max_wd for k, v in weighted_degree.items()}
    centralities['Weighted_Degree'] = weighted_degree

    centralities['PageRank'] = nx.pagerank(merged_graph, weight='weight', max_iter=100)
    centralities['Betweenness'] = nx.betweenness_centrality(merged_graph, weight='weight')

    # Closeness
    cc_dict = {}
    for component in nx.connected_components(merged_graph):
        if len(component) > 1:
            subgraph = merged_graph.subgraph(component)
            cc_component = nx.closeness_centrality(subgraph)
            cc_dict.update(cc_component)
        else:
            for node in component:
                cc_dict[node] = 0.0
    centralities['Closeness'] = cc_dict

    # Eigenvector
    try:
        ec = nx.eigenvector_centrality(merged_graph, weight='weight', max_iter=1000)
    except:
        ec = {node: 0.0 for node in all_nodes}
    centralities['Eigenvector'] = ec

    # Collective Influence
    ci = {}
    for node in all_nodes:
        k_i = merged_graph.degree(node)
        if k_i <= 1:
            ci[node] = 0.0
        else:
            try:
                distances = nx.single_source_shortest_path_length(merged_graph, node, cutoff=2)
                nodes_at_distance_2 = [n for n, d in distances.items() if d == 2]
                sum_kj = sum(merged_graph.degree(j) - 1 for j in nodes_at_distance_2)
                ci[node] = (k_i - 1) * sum_kj
            except:
                ci[node] = 0.0
    max_ci = max(ci.values()) if ci else 1
    if max_ci > 0:
        ci = {k: v / max_ci for k, v in ci.items()}
    centralities['Collective_Influence'] = ci

    # ========== 9-11. 张量方法中心性指标 (2N维向量版本，移除了MultilayerBetweenness) ==========
    tensor_centralities = compute_tensor_centralities_2n_vector(G1, G2, all_nodes)
    centralities.update(tensor_centralities)

    return centralities


def select_immunization_nodes_2n_vector(method_name, centrality_dict, n_immunize, num_nodes,
                                        centralities_all):
    """
    ⭐ 修改：选择要免疫的节点 - 支持所有2N维向量方法
    ⭐ 移除了MultilayerBetweenness
    """
    # 定义使用2N维向量的方法列表（移除了MultilayerBetweenness）
    methods_with_2n_vector = ['DomiRank', 'MultilayerPageRank', 'MultilayerEigenvector',
                              'CoupledPageRank']

    vector_key = f'{method_name}_vector'

    # ⭐ 检查是否有2N维向量
    if method_name in methods_with_2n_vector and vector_key in centralities_all:
        centrality_vector = centralities_all[vector_key]

        # 获取映射信息
        if method_name == 'DomiRank':
            reverse_mapping = centralities_all.get('DomiRank_reverse_mapping', {})
            num_nodes_actual = centralities_all.get('DomiRank_num_nodes', num_nodes)
        else:
            reverse_mapping = centralities_all.get('tensor_reverse_mapping', {})
            num_nodes_actual = centralities_all.get('tensor_num_nodes', num_nodes)

        total_positions = len(centrality_vector)
        n_top_positions = int(total_positions * (n_immunize / num_nodes))  # 按比例选择
        n_top_positions = max(n_top_positions, 1)  # 至少选1个

        sorted_indices = np.argsort(centrality_vector)[::-1]
        top_2n_indices = sorted_indices[:n_top_positions]

        layer1_immunized = set()
        layer2_immunized = set()

        for idx in top_2n_indices:
            if idx < num_nodes_actual:
                # Layer 1
                if idx in reverse_mapping:
                    original_node_id = reverse_mapping[idx]
                else:
                    original_node_id = idx
                layer1_immunized.add(original_node_id)
            else:
                # Layer 2
                remapped_idx = idx - num_nodes_actual
                if remapped_idx in reverse_mapping:
                    original_node_id = reverse_mapping[remapped_idx]
                else:
                    original_node_id = remapped_idx
                layer2_immunized.add(original_node_id)

        total_immunized = len(layer1_immunized) + len(layer2_immunized)

        print(f"    {method_name}: 从2N维向量选择前{n_top_positions}个位置")
        print(f"      Layer1免疫: {len(layer1_immunized)}个节点")
        print(f"      Layer2免疫: {len(layer2_immunized)}个节点")
        print(f"      总免疫位置: {total_immunized}")

        return layer1_immunized, layer2_immunized, total_immunized
    else:
        # 传统方法：基于字典排序
        sorted_nodes = sorted(centrality_dict.items(), key=lambda x: -x[1])
        immunized_nodes = set([node for node, _ in sorted_nodes[:n_immunize]])
        total_immunized = len(immunized_nodes) * 2
        print(f"    {method_name}: 传统排序，免疫{len(immunized_nodes)}个节点")
        return immunized_nodes, immunized_nodes, total_immunized


def sir_simulation(G1, G2, layer1_immunized, layer2_immunized,
                   beta=0.15, gamma=0.1, beta_inter=None,
                   initial_infection_ratio=None,  # ⭐ 新增参数
                   max_time=100, n_runs=100):
    """
    SIR模型模拟

    ⭐ 修改：支持初始感染比例参数

    参数:
    - beta: 层内传播概率
    - gamma: 恢复概率
    - beta_inter: 层间传播概率（默认使用全局BETA_INTER=0.5）
    - initial_infection_ratio: 初始感染节点比例（默认使用全局INITIAL_INFECTION_RATIO=0.01）
    - max_time: 最大模拟时间步
    - n_runs: 模拟运行次数
    """
    # ⭐ 使用全局参数或传入参数
    if beta_inter is None:
        beta_inter = BETA_INTER

    # ⭐ 使用全局参数或传入参数
    if initial_infection_ratio is None:
        initial_infection_ratio = INITIAL_INFECTION_RATIO

    all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

    susceptible_layer1 = [n for n in G1.nodes() if n not in layer1_immunized]
    susceptible_layer2 = [n for n in G2.nodes() if n not in layer2_immunized]
    all_susceptible = list(set(susceptible_layer1) | set(susceptible_layer2))

    if not all_susceptible:
        print("      警告：没有可感染的节点！")
        return np.zeros(max_time)

    # ⭐ 计算初始感染节点数量（按比例）
    n_initial_infected = max(1, int(len(all_nodes) * initial_infection_ratio))
    # 确保不超过可感染节点数
    n_initial_infected = min(n_initial_infected, len(all_susceptible))

    infection_curves = []

    for run in range(n_runs):
        state = {node: 'S' for node in all_nodes}

        for node in layer1_immunized:
            if node in state:
                state[node] = 'R'
        for node in layer2_immunized:
            if node in state:
                state[node] = 'R'

        # ⭐ 修改：随机选择多个初始感染节点（按比例）
        initial_infected_nodes = random.sample(all_susceptible, n_initial_infected)
        for node in initial_infected_nodes:
            state[node] = 'I'

        infection_counts = []

        for t in range(max_time):
            infected = [n for n in state if state[n] == 'I']
            infection_counts.append(len(infected) / len(all_nodes))

            if not infected:
                infection_counts.extend([0.0] * (max_time - t - 1))
                break

            new_infections = set()
            new_recoveries = set()

            for infected_node in infected:
                # ⭐ 判断该节点是否在两层都存在（用于层间传播）
                in_layer1 = G1.has_node(infected_node)
                in_layer2 = G2.has_node(infected_node)
                in_both_layers = in_layer1 and in_layer2

                # ========== Layer 1 层内传播 ==========
                if in_layer1:
                    for neighbor in G1.neighbors(infected_node):
                        if state.get(neighbor) == 'S' and neighbor not in layer1_immunized:
                            if random.random() < beta:
                                new_infections.add(neighbor)

                # ========== Layer 2 层内传播 ==========
                if in_layer2:
                    for neighbor in G2.neighbors(infected_node):
                        if state.get(neighbor) == 'S' and neighbor not in layer2_immunized:
                            if random.random() < beta:
                                new_infections.add(neighbor)

                # ========== ⭐ 层间传播（新增）==========
                # 如果感染节点在两层都存在，则通过层间耦合进行额外传播
                if in_both_layers:
                    # 通过层间耦合，在Layer1中的感染可以以beta_inter概率影响Layer2邻居
                    for neighbor in G2.neighbors(infected_node):
                        if state.get(neighbor) == 'S' and neighbor not in layer2_immunized:
                            if random.random() < beta_inter:
                                new_infections.add(neighbor)

                    # 通过层间耦合，在Layer2中的感染可以以beta_inter概率影响Layer1邻居
                    for neighbor in G1.neighbors(infected_node):
                        if state.get(neighbor) == 'S' and neighbor not in layer1_immunized:
                            if random.random() < beta_inter:
                                new_infections.add(neighbor)

                # ========== 恢复 ==========
                if random.random() < gamma:
                    new_recoveries.add(infected_node)

            for node in new_infections:
                state[node] = 'I'
            for node in new_recoveries:
                state[node] = 'R'

        infection_curves.append(infection_counts)

    avg_curve = np.mean(infection_curves, axis=0)
    return avg_curve


def main():
    network_config = {
        'name': 'Fb&Tw',
        'nodes': 1043,
        'layers': (1, 2),
        'data_path': 'E:/traderank/Multi-network/多层网络数据集/multiplex_edges/fb-tw.edges'
    }

    print(f"加载网络: {network_config['name']}")
    print("=" * 70)
    print(f"⭐ 全局参数设置:")
    print(f"   层间耦合强度 (omega): {INTERLAYER_COUPLING}")
    print(f"   SIR层间传播概率 (beta_inter): {BETA_INTER}")
    print(f"   初始感染比例 (initial_infection_ratio): {INITIAL_INFECTION_RATIO * 100}%")  # ⭐ 新增
    print(f"   Y轴范围: {Y_AXIS_MIN} - {Y_AXIS_MAX}")  # ⭐ 新增
    print("=" * 70)

    # 读取网络
    try:
        graphs = read_multiplex(network_config['data_path'], network_config['nodes'])
        G1 = graphs[network_config['layers'][0] - 1]
        G2 = graphs[network_config['layers'][1] - 1]
    except FileNotFoundError:
        print("网络数据文件未找到，使用合成网络")
        N = 500
        G1 = nx.barabasi_albert_graph(N, 3, seed=0)
        G2 = nx.barabasi_albert_graph(N, 3, seed=1)

    print(f"Layer 1: {G1.number_of_nodes()} 节点, {G1.number_of_edges()} 边")
    print(f"Layer 2: {G2.number_of_nodes()} 节点, {G2.number_of_edges()} 边")

    # ⭐ 显示初始感染节点数量
    all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))
    num_nodes = len(all_nodes)
    n_initial_infected = max(1, int(num_nodes * INITIAL_INFECTION_RATIO))
    print(f"初始感染节点数量: {n_initial_infected} ({INITIAL_INFECTION_RATIO * 100}% of {num_nodes})")

    # 计算中心性（现在包含11种方法，张量方法使用2N维向量，移除了MultilayerBetweenness）
    print("\n【计算中心性指标】")
    print(f"⭐ 所有多层方法均使用2N维向量直接排序 (omega={INTERLAYER_COUPLING})")
    centralities = calculate_centralities_merged(G1, G2)

    # SIR参数
    avg_degree = (sum(dict(G1.degree()).values()) + sum(dict(G2.degree()).values())) / (2 * len(all_nodes))
    avg_degree_sq = (sum(d ** 2 for d in dict(G1.degree()).values()) +
                     sum(d ** 2 for d in dict(G2.degree()).values())) / (2 * len(all_nodes))
    beta = avg_degree / avg_degree_sq + 0.02
    gamma = 0.1

    print(f"\n【SIR参数】")
    print(f"β (层内传染率): {beta:.4f}")
    print(f"β_inter (层间传播概率): {BETA_INTER}")
    print(f"γ (恢复率): {gamma:.4f}")
    print(f"初始感染比例: {INITIAL_INFECTION_RATIO * 100}% ({n_initial_infected}个节点)")  # ⭐ 新增
    print(f"攻击策略: 随机攻击 (1%初始感染)")
    print("=" * 70)

    # 定义免疫比例
    immunization_fractions = [0.05, 0.1, 0.2, 0.30]

    # 显示名称映射（移除了MultilayerBetweenness）
    display_names = {
        'DomiRank': 'MultiHeteroRank',
        'Degree': 'Degree',
        'Weighted_Degree': 'Weighted Degree',
        'PageRank': 'PageRank',
        'Betweenness': 'Betweenness',
        'Closeness': 'Closeness',
        'Eigenvector': 'Eigenvector',
        'Collective_Influence': 'CI',
        'MultilayerPageRank': 'ML-PageRank',
        'MultilayerEigenvector': 'ML-Eigenvector',
        'CoupledPageRank': 'Coupled-PageRank'
    }

    # 扩展的学术期刊配色方案 (11种颜色，移除了MultilayerBetweenness)
    colors = {
        'DomiRank': '#E41A1C',
        'Degree': '#377EB8',
        'Weighted_Degree': '#FF7F00',
        'PageRank': '#4DAF4A',
        'Betweenness': '#984EA3',
        'Closeness': '#A65628',
        'Eigenvector': '#F781BF',
        'Collective_Influence': '#999999',
        'MultilayerPageRank': '#1B9E77',
        'MultilayerEigenvector': '#D95F02',
        'CoupledPageRank': '#E7298A'
    }

    # 线型样式（移除了MultilayerBetweenness）
    linestyles = {
        'DomiRank': '-',
        'Degree': '--',
        'Weighted_Degree': '-.',
        'PageRank': ':',
        'Betweenness': '--',
        'Closeness': '-.',
        'Eigenvector': ':',
        'Collective_Influence': '--',
        'MultilayerPageRank': '-',
        'MultilayerEigenvector': '--',
        'CoupledPageRank': ':'
    }

    all_results = {}
    all_statistics = []

    # 需要跳过的键（不是中心性方法，移除了MultilayerBetweenness_vector）
    skip_keys = ['DomiRank_vector', 'DomiRank_reverse_mapping', 'DomiRank_num_nodes',
                 'tensor_reverse_mapping', 'tensor_num_nodes',
                 'MultilayerPageRank_vector', 'MultilayerEigenvector_vector',
                 'CoupledPageRank_vector']

    # 为每个免疫比例运行模拟
    for fraction in immunization_fractions:
        print(f"\n\n{'=' * 70}")
        print(f"免疫比例: {fraction * 100}%")
        print(f"{'=' * 70}")

        n_immunize = int(num_nodes * fraction)
        results = {}

        for method_name, centrality_dict in centralities.items():
            if method_name in skip_keys:
                continue

            print(f"正在模拟 {display_names.get(method_name, method_name)}...", end=" ")

            # ⭐ 使用统一的2N维向量选择函数
            layer1_imm, layer2_imm, total_imm = select_immunization_nodes_2n_vector(
                method_name, centrality_dict, n_immunize, num_nodes, centralities
            )

            # ⭐ 传入层间传播概率和初始感染比例
            infection_curve = sir_simulation(G1, G2, layer1_imm, layer2_imm,
                                             beta=beta, gamma=gamma,
                                             beta_inter=BETA_INTER,
                                             initial_infection_ratio=INITIAL_INFECTION_RATIO,  # ⭐ 新增
                                             max_time=100, n_runs=100)
            results[method_name] = infection_curve

            peak_infection = max(infection_curve)
            auc = np.trapz(infection_curve)
            print(f"峰值: {peak_infection:.3f}, AUC: {auc:.4f}")

            all_statistics.append({
                'Immunization_Fraction': f"{fraction * 100}%",
                'Method': display_names.get(method_name, method_name),
                'Peak_Infection': peak_infection,
                'AUC': auc,
                'Layer1_Immunized': len(layer1_imm),
                'Layer2_Immunized': len(layer2_imm),
                'Attack_Strategy': f'Random_{int(INITIAL_INFECTION_RATIO * 100)}percent',  # ⭐ 更新
                'Omega': INTERLAYER_COUPLING,
                'Beta_Inter': BETA_INTER,
                'Initial_Infection_Ratio': INITIAL_INFECTION_RATIO  # ⭐ 新增
            })

        all_results[fraction] = results

        # 为每个免疫比例绘制单独的图 - ⭐ 增大图例字体
        fig, ax = plt.subplots(figsize=(10, 7))  # 稍微增大图形尺寸

        for method_name, curve in results.items():
            color = colors.get(method_name, 'black')
            linestyle = linestyles.get(method_name, '-')
            linewidth = 2.5 if method_name == 'DomiRank' else 1.8
            alpha = 1.0 if method_name == 'DomiRank' else 0.85

            ax.plot(curve, label=display_names.get(method_name, method_name),
                    linewidth=linewidth, color=color,
                    linestyle=linestyle, alpha=alpha)

        ax.set_xlabel('Time Steps', fontweight='bold', fontsize=16)
        ax.set_ylabel('Fraction of Infected Nodes', fontweight='bold', fontsize=16)
        # ⭐ 更新标题显示omega、beta_inter和初始感染比例
        ax.set_title(
            f'{network_config["name"]} Network (Immunization: {fraction * 100}%)\n'
            f'ω={INTERLAYER_COUPLING}, β_inter={BETA_INTER}, Initial Infection={INITIAL_INFECTION_RATIO * 100}%',
            fontweight='bold', fontsize=18, pad=10)

        # ⭐ 设置Y轴范围为0-0.8
        ax.set_ylim(Y_AXIS_MIN, Y_AXIS_MAX)

        # ⭐ 增大图例字体
        legend = ax.legend(loc='best', frameon=True, fancybox=False,
                           edgecolor='black', framealpha=0.9, ncol=2,
                           fontsize=12)  # 明确设置图例字体大小
        legend.get_frame().set_linewidth(1.2)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)

        # ⭐ 设置刻度标签字体大小
        ax.tick_params(axis='both', which='major', labelsize=14)

        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

        plt.tight_layout()

        # ⭐ 文件名包含omega和初始感染比例信息
        base_filename = f'sir_comparison_omega{INTERLAYER_COUPLING}_init{int(INITIAL_INFECTION_RATIO * 100)}pct_{int(fraction * 100)}percent_random'
        plt.savefig(os.path.join(output_dir, f'{base_filename}.pdf'),
                    dpi=300, bbox_inches='tight', format='pdf')
        plt.savefig(os.path.join(output_dir, f'{base_filename}.png'),
                    dpi=300, bbox_inches='tight', format='png')
        plt.close()
        print(f"已保存图表: {base_filename}")

    # 创建综合对比图 - ⭐ 增大图例字体
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))  # 增大图形尺寸
    axes = axes.flatten()

    for idx, fraction in enumerate(immunization_fractions):
        ax = axes[idx]
        results = all_results[fraction]

        for method_name, curve in results.items():
            color = colors.get(method_name, 'black')
            linestyle = linestyles.get(method_name, '-')
            linewidth = 2.5 if method_name == 'DomiRank' else 1.8
            alpha = 1.0 if method_name == 'DomiRank' else 0.85

            ax.plot(curve, label=display_names.get(method_name, method_name),
                    linewidth=linewidth, color=color,
                    linestyle=linestyle, alpha=alpha)

        ax.set_xlabel('Time Steps', fontweight='bold', fontsize=14)
        ax.set_ylabel('Fraction of Infected Nodes', fontweight='bold', fontsize=14)
        ax.set_title(f'Immunization: {fraction * 100}%', fontweight='bold', fontsize=16, pad=8)

        # ⭐ 设置Y轴范围为0-0.8
        ax.set_ylim(Y_AXIS_MIN, Y_AXIS_MAX)

        # ⭐ 增大子图图例字体
        legend = ax.legend(loc='best', frameon=True, fancybox=False,
                           edgecolor='black', framealpha=0.9, fontsize=10, ncol=2)
        legend.get_frame().set_linewidth(1.0)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)

        # ⭐ 设置刻度标签字体大小
        ax.tick_params(axis='both', which='major', labelsize=12)

        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

    # ⭐ 更新总标题
    plt.suptitle(
        f'SIR Dynamics - {network_config["name"]} Network\n'
        f'ω={INTERLAYER_COUPLING}, β_inter={BETA_INTER}, Initial Infection={INITIAL_INFECTION_RATIO * 100}%',
        fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()

    base_filename = f'sir_comparison_omega{INTERLAYER_COUPLING}_init{int(INITIAL_INFECTION_RATIO * 100)}pct_all_fractions_random'
    plt.savefig(os.path.join(output_dir, f'{base_filename}.pdf'),
                dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(os.path.join(output_dir, f'{base_filename}.png'),
                dpi=300, bbox_inches='tight', format='png')
    plt.close()
    print(f"\n已保存综合对比图: {base_filename}")

    # 保存统计数据到Excel
    df_stats = pd.DataFrame(all_statistics)

    # ⭐ 文件名包含omega和初始感染比例信息
    excel_path = os.path.join(output_dir,
                              f'sir_simulation_results_omega{INTERLAYER_COUPLING}_init{int(INITIAL_INFECTION_RATIO * 100)}pct_random_attack.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_stats.to_excel(writer, sheet_name='Overall_Statistics', index=False)

        for fraction in immunization_fractions:
            results = all_results[fraction]
            time_series_data = {'Time_Step': list(range(len(next(iter(results.values())))))}

            for method_name, curve in results.items():
                time_series_data[display_names.get(method_name, method_name)] = curve

            df_time = pd.DataFrame(time_series_data)
            sheet_name = f'TimeSeries_{int(fraction * 100)}percent'
            df_time.to_excel(writer, sheet_name=sheet_name, index=False)

        summary_data = []
        for fraction in immunization_fractions:
            fraction_stats = df_stats[df_stats['Immunization_Fraction'] == f"{fraction * 100}%"]
            fraction_stats_sorted = fraction_stats.sort_values('AUC')

            for rank, row in enumerate(fraction_stats_sorted.itertuples(), 1):
                summary_data.append({
                    'Immunization_Fraction': row.Immunization_Fraction,
                    'Rank': rank,
                    'Method': row.Method,
                    'AUC': row.AUC,
                    'Peak_Infection': row.Peak_Infection,
                    'Omega': INTERLAYER_COUPLING,
                    'Beta_Inter': BETA_INTER,
                    'Initial_Infection_Ratio': INITIAL_INFECTION_RATIO
                })

        df_summary = pd.DataFrame(summary_data)
        df_summary.to_excel(writer, sheet_name='Ranking_Summary', index=False)

    print(f"已保存Excel文件: {excel_path}")

    # 打印最终总结
    print("\n" + "=" * 70)
    print(f"【实验总结 - 参数设置】")
    print(f"  ω (层间耦合强度): {INTERLAYER_COUPLING}")
    print(f"  β_inter (SIR层间传播概率): {BETA_INTER}")
    print(f"  初始感染比例: {INITIAL_INFECTION_RATIO * 100}% ({n_initial_infected}个节点)")  # ⭐ 新增
    print(f"  Y轴范围: {Y_AXIS_MIN} - {Y_AXIS_MAX}")  # ⭐ 新增
    print("=" * 70)
    for fraction in immunization_fractions:
        print(f"\n免疫比例: {fraction * 100}%")
        print("-" * 70)
        fraction_stats = df_stats[df_stats['Immunization_Fraction'] == f"{fraction * 100}%"]
        fraction_stats_sorted = fraction_stats.sort_values('AUC')

        for rank, row in enumerate(fraction_stats_sorted.itertuples(), 1):
            star = " ★" if rank == 1 else ""
            print(f"  {rank}. {row.Method:<25} AUC: {row.AUC:.4f}  峰值: {row.Peak_Infection:.3f}{star}")

    print("\n" + "=" * 70)
    print(f"所有结果已保存至: {output_dir}")
    print("\n⭐ 参数修改说明:")
    print(f"  1. DomiRank: omega_12 = {INTERLAYER_COUPLING} (原为1)")
    print(f"  2. 张量中心性方法: interlayer_coupling = {INTERLAYER_COUPLING}")
    print(f"  3. SIR模型: beta_inter = {BETA_INTER} (新增层间传播)")
    print(f"  4. ⭐ 初始感染: {INITIAL_INFECTION_RATIO * 100}%的节点 ({n_initial_infected}个)")  # ⭐ 新增
    print(f"  5. ⭐ Y轴范围: {Y_AXIS_MIN} - {Y_AXIS_MAX}")  # ⭐ 新增
    print("\n⭐ 使用2N维向量直接排序的方法:")
    print("  - MultiHeteroRank (DomiRank)")
    print("  - ML-PageRank (MultilayerPageRank)")
    print("  - ML-Eigenvector (MultilayerEigenvector)")
    print("  - Coupled-PageRank (CoupledPageRank)")
    print("\n其他方法使用传统的合并网络+字典排序")
    print("=" * 70)


if __name__ == "__main__":
    main()