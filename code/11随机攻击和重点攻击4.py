import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
import logging
from scipy import sparse
from scipy.sparse import csr_matrix, lil_matrix, diags, eye, bmat, vstack, hstack
from scipy.sparse.linalg import eigsh, norm, spsolve, eigs
from sklearn.preprocessing import normalize
import sys
import traceback
import itertools
import warnings
import random
import json
import pickle
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# 导入domirank模块
try:
    sys.path.append('E:/网络/python/traderank/单进程domirank/')
    import domirank as dr
except ImportError:
    print("警告: domirank模块未找到,MultiLayer DomiRank将不可用")
    dr = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========================================================================
# 数据保存和加载函数
# ========================================================================

def save_centrality_results(centralities, save_path, network_name):
    """
    保存中心性计算结果

    Args:
        centralities: 中心性结果字典
        save_path: 保存目录
        network_name: 网络名称
    """
    # 创建保存目录
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 分离numpy数组和普通字典数据
    json_data = {}
    numpy_data = {}

    for key, value in centralities.items():
        if isinstance(value, np.ndarray):
            numpy_data[key] = value
            json_data[key] = value.tolist()  # 也保存为JSON格式
        elif isinstance(value, dict):
            # 确保字典的键是字符串类型（JSON要求）
            json_data[key] = {str(k): v for k, v in value.items()}
        else:
            json_data[key] = value

    # 保存JSON格式（便于查看和跨平台使用）
    json_path = os.path.join(save_path, f'{network_name}_centralities.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    logger.info(f"中心性结果已保存(JSON): {json_path}")

    # 保存pickle格式（保留完整数据类型）
    pickle_path = os.path.join(save_path, f'{network_name}_centralities.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(centralities, f)
    logger.info(f"中心性结果已保存(Pickle): {pickle_path}")

    return json_path, pickle_path


def load_centrality_results(file_path):
    """
    加载中心性计算结果

    Args:
        file_path: 文件路径（支持.json和.pkl格式）

    Returns:
        centralities: 中心性结果字典
    """
    if file_path.endswith('.pkl'):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    elif file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # 将字符串键转回整数
            processed_data = {}
            for key, value in data.items():
                if isinstance(value, dict):
                    processed_data[key] = {int(k) if k.isdigit() else k: v for k, v in value.items()}
                elif isinstance(value, list) and 'vector' in key:
                    processed_data[key] = np.array(value)
                else:
                    processed_data[key] = value
            return processed_data
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")


def save_experiment_results(results_targeted, results_random, save_path, network_name, ratio):
    """
    保存实验结果数据

    Args:
        results_targeted: 目标攻击实验结果
        results_random: 随机失效实验结果
        save_path: 保存目录
        network_name: 网络名称
        ratio: 保护/攻击比例
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 构建完整的结果数据结构
    results_all = {
        'metadata': {
            'network_name': network_name,
            'ratio': ratio,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_strategies': len(results_targeted)
        },
        'targeted': {},
        'random': {}
    }

    # 处理目标攻击结果
    for strategy_name, result in results_targeted.items():
        results_all['targeted'][strategy_name] = {
            'cost': result['cost'] if isinstance(result['cost'], list) else result['cost'].tolist(),
            'lmcc': result['lmcc'] if isinstance(result['lmcc'], list) else result['lmcc'].tolist(),
            'audc': float(result['audc'])
        }
        if 'lmcc_std' in result:
            results_all['targeted'][strategy_name]['lmcc_std'] = (
                result['lmcc_std'] if isinstance(result['lmcc_std'], list)
                else result['lmcc_std'].tolist()
            )

    # 处理随机失效结果
    for strategy_name, result in results_random.items():
        results_all['random'][strategy_name] = {
            'cost': result['cost'] if isinstance(result['cost'], list) else result['cost'].tolist(),
            'lmcc': result['lmcc'] if isinstance(result['lmcc'], list) else result['lmcc'].tolist(),
            'audc': float(result['audc'])
        }
        if 'lmcc_std' in result:
            results_all['random'][strategy_name]['lmcc_std'] = (
                result['lmcc_std'] if isinstance(result['lmcc_std'], list)
                else result['lmcc_std'].tolist()
            )

    # 保存JSON格式
    json_path = os.path.join(save_path, f'{network_name}_ratio{ratio:.2f}_experiment_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_all, f, indent=2, ensure_ascii=False)
    logger.info(f"实验结果已保存(JSON): {json_path}")

    # 保存pickle格式
    pickle_path = os.path.join(save_path, f'{network_name}_ratio{ratio:.2f}_experiment_results.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(results_all, f)
    logger.info(f"实验结果已保存(Pickle): {pickle_path}")

    # 额外保存AUDC汇总表（CSV格式，便于Excel查看）
    audc_summary = []
    for strategy_name in results_targeted.keys():
        audc_summary.append({
            'strategy': strategy_name,
            'audc_targeted': results_all['targeted'][strategy_name]['audc'],
            'audc_random': results_all['random'][strategy_name]['audc']
        })

    csv_path = os.path.join(save_path, f'{network_name}_ratio{ratio:.2f}_audc_summary.csv')
    import csv
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['strategy', 'audc_targeted', 'audc_random'])
        writer.writeheader()
        writer.writerows(audc_summary)
    logger.info(f"AUDC汇总表已保存(CSV): {csv_path}")

    return json_path, pickle_path, csv_path


def load_experiment_results(file_path):
    """
    加载实验结果数据

    Args:
        file_path: 文件路径（支持.json和.pkl格式）

    Returns:
        results_all: 完整的实验结果字典
    """
    if file_path.endswith('.pkl'):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    elif file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")


def save_strategies(strategies_dict, save_path, network_name):
    """
    保存策略排序结果

    Args:
        strategies_dict: 策略字典 {策略名: 节点排序列表}
        save_path: 保存目录
        network_name: 网络名称
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 保存JSON格式
    json_path = os.path.join(save_path, f'{network_name}_strategies.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(strategies_dict, f, indent=2)
    logger.info(f"策略排序已保存(JSON): {json_path}")

    return json_path


# ========================================================================
# 张量方法多层网络中心性计算类 (稀疏矩阵版本)
# ========================================================================

class MultilayerNetwork:
    """
    Class to represent a multilayer network structure
    """

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layers = {}  # Dictionary to store adjacency matrices for each layer
        self.interlayer_links = {}  # Dictionary to store interlayer connections
        self.layer_sizes = {}  # Number of nodes in each layer

    def add_layer(self, layer_id: int, adjacency_matrix, directed: bool = True):
        """
        Add a layer to the multilayer network
        支持稀疏矩阵输入
        """
        if sparse.issparse(adjacency_matrix):
            self.layers[layer_id] = adjacency_matrix.copy()
        else:
            self.layers[layer_id] = csr_matrix(adjacency_matrix)

        self.layer_sizes[layer_id] = adjacency_matrix.shape[0]

        if not directed:
            self.layers[layer_id] = (self.layers[layer_id] + self.layers[layer_id].T) / 2

    def add_interlayer_links(self, layer_from: int, layer_to: int, link_matrix):
        """
        Add interlayer connections between two layers
        支持稀疏矩阵输入
        """
        if sparse.issparse(link_matrix):
            link_sparse = link_matrix.copy()
        else:
            link_sparse = csr_matrix(link_matrix)

        if (layer_from, layer_to) not in self.interlayer_links:
            self.interlayer_links[(layer_from, layer_to)] = link_sparse
        else:
            self.interlayer_links[(layer_from, layer_to)] += link_sparse

    def get_layer(self, layer_id: int):
        """Get adjacency matrix for a specific layer (sparse)"""
        return self.layers.get(layer_id, csr_matrix((0, 0)))

    def get_interlayer_links(self, layer_from: int, layer_to: int):
        """Get interlayer connection matrix between two layers (sparse)"""
        if (layer_from, layer_to) in self.interlayer_links:
            return self.interlayer_links[(layer_from, layer_to)]
        else:
            n_to = self.layer_sizes.get(layer_to, 0)
            n_from = self.layer_sizes.get(layer_from, 0)
            return csr_matrix((n_to, n_from))


class CoupledPageRankSparse:
    """
    Implementation of the Coupled PageRank algorithm for multilayer networks
    ⭐ 稀疏矩阵版本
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
                        self.feedback_strength[(layer_j, layer_i)] = 0.5
        else:
            self.feedback_strength = feedback_strength.copy()

        self.centrality = {}
        for layer_id in self.network.layers.keys():
            n_nodes = self.network.layer_sizes[layer_id]
            self.centrality[layer_id] = np.ones(n_nodes) / n_nodes

        self.convergence_history = []

    def _compute_transition_matrix_sparse(self, adjacency_matrix):
        """计算转移矩阵 (稀疏版本)"""
        n = adjacency_matrix.shape[0]
        out_degrees = np.array(adjacency_matrix.sum(axis=1)).flatten()
        out_degrees[out_degrees == 0] = 1

        # 创建对角矩阵的逆
        inv_out_degrees = 1.0 / out_degrees
        D_inv = diags(inv_out_degrees)

        # 转移矩阵 = A^T * D^{-1}
        transition_matrix = adjacency_matrix.T.dot(D_inv)
        return transition_matrix.tocsr()

    def _pagerank_step(self, layer_id: int, centrality: np.ndarray) -> np.ndarray:
        adj_matrix = self.network.get_layer(layer_id)
        if adj_matrix.shape[0] == 0:
            return centrality

        n_nodes = self.network.layer_sizes[layer_id]
        transition_matrix = self._compute_transition_matrix_sparse(adj_matrix)
        new_centrality = (self.damping_factor * transition_matrix.dot(centrality) +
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
            if interlayer_matrix.shape[0] == 0:
                continue

            # 使用稀疏矩阵运算
            interlayer_csr = interlayer_matrix.tocsr()

            for i in range(len(current_centrality)):
                row = interlayer_csr.getrow(i)
                if row.nnz == 0:
                    continue

                feedback_sum = 0.0
                normalization_sum = 0.0

                # 获取非零元素
                _, cols, data = sparse.find(row)

                for j_idx, j in enumerate(cols):
                    weight = data[j_idx]
                    feedback_sum += weight * temp_centrality[source_layer][j]

                    for target_layer in self.network.layers.keys():
                        if target_layer != source_layer:
                            target_interlayer = self.network.get_interlayer_links(source_layer, target_layer)
                            if target_interlayer.shape[0] > 0:
                                col_j = target_interlayer.getcol(j)
                                normalization_sum += col_j.sum()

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
                logger.info(f"CoupledPageRank converged at iteration {iteration + 1}")
                break

        return self.centrality

    def compute_centrality_2n_vector(self, num_nodes: int) -> np.ndarray:
        """
        ⭐ 计算并返回完整的2N维向量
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


class TensorMultilayerCentralitySparse:
    """
    Implementation of tensor-based multilayer network centrality measures
    ⭐ 稀疏矩阵版本 - 所有方法返回完整的2N维向量
    """

    def __init__(self, networks, interlayer_coupling=0.5):
        self.networks = networks
        self.num_layers = len(networks)
        self.interlayer_coupling = interlayer_coupling
        self.max_nodes = max(G.number_of_nodes() for G in networks)

        # 使用稀疏矩阵存储
        self.adjacency_matrices = self._create_adjacency_matrices_sparse()
        self.supra_matrix = self._create_supra_adjacency_matrix_sparse()

    def _create_adjacency_matrices_sparse(self):
        """创建每层的稀疏邻接矩阵列表"""
        matrices = []
        for G in self.networks:
            # 使用networkx转换为稀疏矩阵
            adj_sparse = nx.adjacency_matrix(G, weight='weight')
            # 扩展到max_nodes大小
            n_nodes = G.number_of_nodes()
            if n_nodes < self.max_nodes:
                # 创建扩展的稀疏矩阵
                extended = lil_matrix((self.max_nodes, self.max_nodes))
                extended[:n_nodes, :n_nodes] = adj_sparse
                matrices.append(extended.tocsr())
            else:
                matrices.append(adj_sparse.tocsr())
        return matrices

    def _create_supra_adjacency_matrix_sparse(self):
        """
        创建超邻接矩阵 (稀疏版本)
        结构: 块对角矩阵 + 层间连接
        """
        total_nodes = self.max_nodes * self.num_layers

        # 使用lil_matrix构建，然后转换为csr
        supra_matrix = lil_matrix((total_nodes, total_nodes))

        # 添加层内连接
        for layer_idx, adj_matrix in enumerate(self.adjacency_matrices):
            start_idx = layer_idx * self.max_nodes
            end_idx = start_idx + self.max_nodes
            supra_matrix[start_idx:end_idx, start_idx:end_idx] = adj_matrix

        # 添加层间连接 (对角身份映射)
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    start_i = i * self.max_nodes
                    start_j = j * self.max_nodes
                    min_nodes = min(self.networks[i].number_of_nodes(),
                                    self.networks[j].number_of_nodes())
                    for k in range(min_nodes):
                        supra_matrix[start_i + k, start_j + k] = self.interlayer_coupling

        return supra_matrix.tocsr()

    def multilayer_pagerank_tensor_2n_vector(self, damping_factor=0.85, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 稀疏矩阵版本: 返回完整的2N维PageRank向量
        """
        total_nodes = self.max_nodes * self.num_layers
        pagerank_vector = np.ones(total_nodes) / total_nodes

        # 计算出度 (稀疏)
        out_degrees = np.array(self.supra_matrix.sum(axis=1)).flatten()
        out_degrees[out_degrees == 0] = 1

        # 创建转移矩阵 (稀疏): T = A^T * D^{-1}
        inv_out_degrees = 1.0 / out_degrees
        D_inv = diags(inv_out_degrees)
        transition_matrix = self.supra_matrix.T.dot(D_inv).tocsr()

        teleport = (1 - damping_factor) * np.ones(total_nodes) / total_nodes

        for iteration in range(max_iter):
            old_vector = pagerank_vector.copy()
            pagerank_vector = damping_factor * transition_matrix.dot(pagerank_vector) + teleport

            diff = np.linalg.norm(pagerank_vector - old_vector, ord=1)
            if diff < tolerance:
                logger.info(f"      PageRank converged at iteration {iteration + 1}")
                break

        return pagerank_vector

    def multilayer_eigenvector_tensor_2n_vector(self, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 稀疏矩阵版本: 返回完整的2N维特征向量
        """
        try:
            # 使用稀疏特征值求解器
            eigenvalues, eigenvectors = eigsh(self.supra_matrix.astype(float), k=1, which='LA',
                                              maxiter=max_iter, tol=tolerance)
            principal_eigenvector = np.abs(eigenvectors[:, 0])
            total = np.sum(principal_eigenvector)
            if total > 0:
                principal_eigenvector = principal_eigenvector / total
            return principal_eigenvector
        except Exception as e:
            logger.warning(f"      eigsh failed: {e}, using power iteration")
            return self._eigenvector_power_iteration_sparse(max_iter, tolerance)

    def _eigenvector_power_iteration_sparse(self, max_iter=1000, tolerance=1e-6):
        """稀疏矩阵的幂迭代法"""
        total_nodes = self.supra_matrix.shape[0]
        eigenvector = np.random.rand(total_nodes)
        eigenvector = eigenvector / np.linalg.norm(eigenvector)

        for iteration in range(max_iter):
            old_vector = eigenvector.copy()
            eigenvector = self.supra_matrix.dot(eigenvector)
            norm_val = np.linalg.norm(eigenvector)
            if norm_val > 0:
                eigenvector = eigenvector / norm_val
            else:
                break
            if np.linalg.norm(eigenvector - old_vector) < tolerance:
                logger.info(f"      Eigenvector converged at iteration {iteration + 1}")
                break

        return np.abs(eigenvector)

    # def multilayer_betweenness_tensor_2n_vector(self, sample_ratio=0.1):
    #     """
    #     ⭐ 稀疏矩阵版本: 返回完整的2N维介数中心性向量
    #     使用NetworkX的稀疏图表示
    #     """
    #     total_nodes = self.max_nodes * self.num_layers
    #     betweenness = np.zeros(total_nodes)
    #
    #     # 找出有效节点
    #     valid_supra_nodes = []
    #     for layer_idx in range(self.num_layers):
    #         n_nodes_in_layer = self.networks[layer_idx].number_of_nodes()
    #         for node in range(n_nodes_in_layer):
    #             valid_supra_nodes.append(layer_idx * self.max_nodes + node)
    #
    #     sample_size = max(1, int(len(valid_supra_nodes) * sample_ratio))
    #
    #     if len(valid_supra_nodes) > 2:
    #         all_pairs = list(itertools.combinations(valid_supra_nodes, 2))
    #         if len(all_pairs) > sample_size:
    #             sampled_pairs = random.sample(all_pairs, sample_size)
    #         else:
    #             sampled_pairs = all_pairs
    #     else:
    #         sampled_pairs = []
    #
    #     # 从稀疏矩阵创建图
    #     supra_graph = nx.from_scipy_sparse_array(self.supra_matrix)
    #
    #     for supra_node1, supra_node2 in sampled_pairs:
    #         try:
    #             if supra_node1 == supra_node2:
    #                 continue
    #             if supra_graph.has_node(supra_node1) and supra_graph.has_node(supra_node2):
    #                 try:
    #                     path = nx.shortest_path(supra_graph, supra_node1, supra_node2)
    #                     for intermediate_supra_node in path[1:-1]:
    #                         betweenness[intermediate_supra_node] += 1
    #                 except nx.NetworkXNoPath:
    #                     continue
    #         except Exception as e:
    #             continue
    #
    #     total = np.sum(betweenness)
    #     if total > 0:
    #         betweenness = betweenness / total
    #
    #     return betweenness


# ========================================================================
# 级联失效相关函数 (来自Mcc.py)
# ========================================================================

def find_connected_components(graph):
    """找到图的所有连通分量"""
    connected_components = [set(component) for component in nx.connected_components(graph)]
    index_map = {}
    for i, component in enumerate(connected_components):
        for node in component:
            index_map[node] = i
    return connected_components, index_map


def deledge(graph, index_map, remove_edge):
    """删除不在同一连通分量中的边"""
    edges_to_remove = []
    for (u, v) in list(graph.edges()):
        if u in index_map and v in index_map and index_map[u] == index_map[v]:
            continue
        else:
            edges_to_remove.append((u, v))
            remove_edge.add((u, v))
            remove_edge.add((v, u))
    graph.remove_edges_from(edges_to_remove)


def MCC(G1, G2, remove_edge):
    """计算最大互联连通分量 (Buldyrev级联失效模型)"""
    connected_components1, index_map1 = find_connected_components(G1)
    connected_components2, index_map2 = find_connected_components(G2)

    iteration = 0
    max_iterations = 1000

    while connected_components1 != connected_components2 and iteration < max_iterations:
        deledge(G2, index_map1, remove_edge[1])
        connected_components2, index_map2 = find_connected_components(G2)

        deledge(G1, index_map2, remove_edge[0])
        connected_components1, index_map1 = find_connected_components(G1)

        iteration += 1

    return connected_components1


def find_max_set_length(set_list):
    """返回最大连通分量的大小"""
    return len(max(set_list, key=len, default=set()))


# ========================================================================
# 网络加载函数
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


# ========================================================================
# 中心性计算函数
# ========================================================================

def nx_to_sparse_matrix(G, nodelist=None, weight='weight'):
    """将NetworkX图转换为scipy稀疏矩阵"""
    try:
        sparse_adj = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight,
                                              dtype=np.float64, format='csr')
        return sparse_adj
    except Exception as e:
        logger.warning(f"稀疏矩阵转换失败: {e}")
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


def calculate_collective_influence_v2(G, l=2):
    """计算集体影响力"""
    ci_values = {}
    try:
        G_undirected = G.to_undirected() if G.is_directed() else G

        for node in G.nodes():
            if not G_undirected.has_node(node):
                ci_values[node] = 0.0
                continue

            k_i = G_undirected.degree(node)
            if k_i <= 1:
                ci_values[node] = 0.0
                continue

            try:
                distances = nx.single_source_shortest_path_length(G_undirected, node, cutoff=l)
                nodes_at_distance_l = [n for n, d in distances.items() if d == l]
                sum_kj_minus_1 = sum(G_undirected.degree(j) - 1 for j in nodes_at_distance_l)
                ci_values[node] = (k_i - 1) * sum_kj_minus_1
            except:
                ci_values[node] = 0.0

        return ci_values
    except Exception as e:
        logger.warning(f"CI计算失败: {e}")
        return {node: 0.0 for node in G.nodes()}


def merge_two_layers(G1, G2):
    """合并两层网络为单层网络(边权重相加)"""
    try:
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
    except Exception as e:
        logger.error(f"网络合并失败: {e}")
        return nx.Graph()


def ensure_complete_centrality(centrality_dict, all_nodes, default_value=0.0):
    """确保中心性字典包含所有节点"""
    complete_dict = {}
    for node in all_nodes:
        if node in centrality_dict:
            complete_dict[node] = centrality_dict[node]
        else:
            complete_dict[node] = default_value
    return complete_dict


# ========================================================================
# ⭐ 从2N维向量创建解决方案 (核心修改)
# ========================================================================

def create_solution_from_2n_vector(centrality_vector, reverse_mapping, num_nodes):
    """
    ⭐ 从2N维向量直接创建排序解决方案

    Args:
        centrality_vector: 2N维中心性向量
        reverse_mapping: 节点ID映射 {remapped_id: original_id}
        num_nodes: 每层节点数

    Returns:
        solution: 按中心性排序的唯一节点列表
    """
    position_data = []

    for idx in range(len(centrality_vector)):
        centrality_value = centrality_vector[idx]

        if idx < num_nodes:
            # 第一层的节点
            remapped_node_id = idx
            layer = 1
        else:
            # 第二层的节点
            remapped_node_id = idx - num_nodes
            layer = 2

        # 映射回原始节点ID
        if remapped_node_id in reverse_mapping:
            original_node_id = reverse_mapping[remapped_node_id]
        else:
            original_node_id = remapped_node_id

        position_data.append({
            'position': idx,
            'centrality': centrality_value,
            'node_id': original_node_id,
            'layer': layer
        })

    # 按中心性值降序排序
    position_data.sort(key=lambda x: (-x['centrality'], x['position']))

    # 提取排序后的唯一节点序列
    solution = []
    seen_nodes = set()

    for data in position_data:
        node_id = data['node_id']
        if node_id not in seen_nodes:
            solution.append(node_id)
            seen_nodes.add(node_id)

    logger.info(f"    从2N维向量生成解决方案: {len(solution)}个唯一节点")

    return solution


def compute_tensor_centralities_2n_sparse(G1, G2, all_nodes):
    """
    ⭐ 稀疏矩阵版本：计算张量方法的多层网络中心性指标，保存完整的2N维向量
    """
    logger.info("  计算张量方法中心性指标（稀疏矩阵+2N维向量版本）...")

    # 节点重映射
    node_mapping = {original_id: new_id for new_id, original_id in enumerate(all_nodes)}
    reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

    G1_remapped = nx.relabel_nodes(G1, node_mapping)
    G2_remapped = nx.relabel_nodes(G2, node_mapping)

    # 创建网络列表
    networks = [G1_remapped, G2_remapped]
    num_nodes = len(all_nodes)

    tensor_centralities = {}

    # ⭐ 保存公共信息
    tensor_centralities['tensor_reverse_mapping'] = reverse_mapping
    tensor_centralities['tensor_num_nodes'] = num_nodes

    # 1. MultilayerPageRank (张量方法) - ⭐ 稀疏矩阵版本
    try:
        logger.info("    计算 MultilayerPageRank (稀疏矩阵+2N维向量)...")
        tensor_calc = TensorMultilayerCentralitySparse(networks)
        pagerank_vector = tensor_calc.multilayer_pagerank_tensor_2n_vector()

        tensor_centralities['multilayer_pagerank_vector'] = pagerank_vector
        # 为兼容性创建dummy字典
        tensor_centralities['multilayer_pagerank'] = {node: 0.0 for node in all_nodes}
        logger.info(f"      ✓ MultilayerPageRank计算成功，保存2N={len(pagerank_vector)}维向量")
    except Exception as e:
        logger.error(f"      MultilayerPageRank计算失败: {e}")
        traceback.print_exc()
        tensor_centralities['multilayer_pagerank'] = {node: 0.0 for node in all_nodes}

    # 2. MultilayerEigenvector (张量方法) - ⭐ 稀疏矩阵版本
    try:
        logger.info("    计算 MultilayerEigenvector (稀疏矩阵+2N维向量)...")
        tensor_calc = TensorMultilayerCentralitySparse(networks)
        eigenvector_vector = tensor_calc.multilayer_eigenvector_tensor_2n_vector()

        tensor_centralities['multilayer_eigenvector_vector'] = eigenvector_vector
        # 为兼容性创建dummy字典
        tensor_centralities['multilayer_eigenvector'] = {node: 0.0 for node in all_nodes}
        logger.info(f"      ✓ MultilayerEigenvector计算成功，保存2N={len(eigenvector_vector)}维向量")
    except Exception as e:
        logger.error(f"      MultilayerEigenvector计算失败: {e}")
        traceback.print_exc()
        tensor_centralities['multilayer_eigenvector'] = {node: 0.0 for node in all_nodes}

    # # 3. MultilayerBetweenness (张量方法) - ⭐ 稀疏矩阵版本
    # try:
    #     logger.info("    计算 MultilayerBetweenness (稀疏矩阵+2N维向量)...")
    #     tensor_calc = TensorMultilayerCentralitySparse(networks)
    #     betweenness_vector = tensor_calc.multilayer_betweenness_tensor_2n_vector()
    #
    #     tensor_centralities['multilayer_betweenness_vector'] = betweenness_vector
    #     # 为兼容性创建dummy字典
    #     tensor_centralities['multilayer_betweenness'] = {node: 0.0 for node in all_nodes}
    #     logger.info(f"      ✓ MultilayerBetweenness计算成功，保存2N={len(betweenness_vector)}维向量")
    # except Exception as e:
    #     logger.error(f"      MultilayerBetweenness计算失败: {e}")
    #     traceback.print_exc()
    #     tensor_centralities['multilayer_betweenness'] = {node: 0.0 for node in all_nodes}

    # 4. CoupledPageRank - ⭐ 稀疏矩阵版本
    try:
        logger.info("    计算 CoupledPageRank (稀疏矩阵+2N维向量)...")
        # 创建多层网络结构
        multilayer_net = MultilayerNetwork(len(networks))

        # 添加层 (使用稀疏矩阵)
        for layer_idx, G in enumerate(networks):
            adj_matrix = nx.adjacency_matrix(G, weight='weight')
            multilayer_net.add_layer(layer_idx, adj_matrix, directed=False)

        # 添加层间连接 (简单的身份映射，使用稀疏矩阵)
        for i in range(len(networks)):
            for j in range(len(networks)):
                if i != j:
                    n_i = networks[i].number_of_nodes()
                    n_j = networks[j].number_of_nodes()
                    min_nodes_ij = min(n_i, n_j)

                    # 创建稀疏的层间连接矩阵
                    interlayer_matrix = lil_matrix((n_j, n_i))
                    for k in range(min_nodes_ij):
                        interlayer_matrix[k, k] = 0.5
                    multilayer_net.add_interlayer_links(i, j, interlayer_matrix.tocsr())

        # 计算Coupled PageRank - ⭐ 使用稀疏版本
        coupled_pr = CoupledPageRankSparse(multilayer_net)
        coupled_vector = coupled_pr.compute_centrality_2n_vector(num_nodes)

        tensor_centralities['coupled_pagerank_vector'] = coupled_vector
        # 为兼容性创建dummy字典
        tensor_centralities['coupled_pagerank'] = {node: 0.0 for node in all_nodes}
        logger.info(f"      ✓ CoupledPageRank计算成功，保存2N={len(coupled_vector)}维向量")
    except Exception as e:
        logger.error(f"      CoupledPageRank计算失败: {e}")
        traceback.print_exc()
        tensor_centralities['coupled_pagerank'] = {node: 0.0 for node in all_nodes}

    return tensor_centralities


def compute_all_centralities(G1, G2, omega_val=1, original_nodes=None):
    """
    计算所有12种中心性指标（原8种+新4种张量方法）
    ⭐ 修改：张量方法和DomiRank都使用2N维向量，张量方法使用稀疏矩阵
    """
    try:
        if original_nodes is None:
            original_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

        num_nodes = len(original_nodes)
        centrality_results = {}

        node_mapping = {original_id: new_id for new_id, original_id in enumerate(original_nodes)}
        reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

        G1_remapped = nx.relabel_nodes(G1, node_mapping)
        G2_remapped = nx.relabel_nodes(G2, node_mapping)

        merged_graph = merge_two_layers(G1_remapped, G2_remapped)

        logger.info("开始计算各种中心性指标...")

        # ========== 原有8种中心性指标 ==========
        # 1. MultiLayer DomiRank - ⭐ 保存2N维向量
        if dr is not None:
            try:
                logger.info("  计算 MultiHeteroRank (2N维向量)...")
                nodelist_sequential = list(range(num_nodes))
                sparse_adj1 = nx_to_sparse_matrix(G1_remapped, nodelist=nodelist_sequential, weight='weight')
                sparse_adj2 = nx_to_sparse_matrix(G2_remapped, nodelist=nodelist_sequential, weight='weight')
                adjacency_matrices = [sparse_adj1, sparse_adj2]

                success, multilayer_centrality = dr.multilayer_domirank_simplified(
                    adjacency_matrices, omega_12=omega_val, omega_23=0, omega_13=0, analytical=True
                )

                if success:
                    centrality_results['multiheterorank_vector'] = multilayer_centrality
                    centrality_results['multiheterorank_reverse_mapping'] = reverse_mapping
                    centrality_results['multiheterorank_num_nodes'] = num_nodes
                    centrality_results['multiheterorank'] = {i: 0.0 for i in range(num_nodes)}
                    logger.info(f"    ✓ MultiHeteroRank计算成功，保存2N={len(multilayer_centrality)}维向量")
                else:
                    centrality_results['multiheterorank'] = {i: 0.0 for i in range(num_nodes)}
            except Exception as e:
                logger.error(f"MultiHeteroRank计算失败: {e}")
                centrality_results['multiheterorank'] = {i: 0.0 for i in range(num_nodes)}
        else:
            logger.warning("DomiRank模块未加载,跳过MultiHeteroRank")
            centrality_results['multiheterorank'] = {i: 0.0 for i in range(num_nodes)}

        # 2-8. 其他中心性指标（代码与原版相同）
        try:
            logger.info("  计算 Degree Centrality...")
            dc = nx.degree_centrality(merged_graph)
            centrality_results['degree_centrality'] = ensure_complete_centrality(
                dc, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"度中心性失败: {e}")
            centrality_results['degree_centrality'] = {i: 0.0 for i in range(num_nodes)}

        try:
            logger.info("  计算 Weighted Degree Centrality...")
            weighted_degree_cent = {}
            for node in range(num_nodes):
                if merged_graph.has_node(node):
                    weighted_degree = sum(
                        data.get('weight', 1.0)
                        for _, _, data in merged_graph.edges(node, data=True)
                    )
                    weighted_degree_cent[node] = weighted_degree
                else:
                    weighted_degree_cent[node] = 0.0

            max_wd = max(weighted_degree_cent.values()) if weighted_degree_cent else 1
            if max_wd > 0:
                weighted_degree_cent = {k: v / max_wd for k, v in weighted_degree_cent.items()}

            centrality_results['weighted_degree_centrality'] = weighted_degree_cent
        except Exception as e:
            logger.error(f"加权度中心性失败: {e}")
            centrality_results['weighted_degree_centrality'] = {i: 0.0 for i in range(num_nodes)}

        try:
            logger.info("  计算 PageRank...")
            pr = nx.pagerank(merged_graph, weight='weight', max_iter=100)
            centrality_results['pagerank'] = ensure_complete_centrality(
                pr, range(num_nodes), default_value=1.0 / num_nodes
            )
        except Exception as e:
            logger.error(f"PageRank失败: {e}")
            centrality_results['pagerank'] = {i: 1.0 / num_nodes for i in range(num_nodes)}

        try:
            logger.info("  计算 Betweenness Centrality...")
            if num_nodes > 5000:
                k_sample = min(500, num_nodes // 10)
                bc = nx.betweenness_centrality(merged_graph, k=k_sample, weight='weight')
            else:
                bc = nx.betweenness_centrality(merged_graph, weight='weight')

            centrality_results['betweenness'] = ensure_complete_centrality(
                bc, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"中介中心性失败: {e}")
            centrality_results['betweenness'] = {i: 0.0 for i in range(num_nodes)}

        try:
            logger.info("  计算 Closeness Centrality...")
            if num_nodes > 5000:
                centrality_results['closeness'] = {i: 0.0 for i in range(num_nodes)}
            else:
                cc_dict = {}
                G_undirected = merged_graph.to_undirected()
                for component in nx.connected_components(G_undirected):
                    if len(component) > 1:
                        subgraph = G_undirected.subgraph(component)
                        cc_component = nx.closeness_centrality(subgraph)
                        cc_dict.update(cc_component)
                    else:
                        for node in component:
                            cc_dict[node] = 0.0

                centrality_results['closeness'] = ensure_complete_centrality(
                    cc_dict, range(num_nodes), default_value=0.0
                )
        except Exception as e:
            logger.error(f"接近中心性失败: {e}")
            centrality_results['closeness'] = {i: 0.0 for i in range(num_nodes)}

        try:
            logger.info("  计算 Eigenvector Centrality...")
            try:
                ec = nx.eigenvector_centrality(
                    merged_graph, weight='weight', max_iter=1000, tol=1e-4
                )
            except nx.PowerIterationFailedConvergence as e:
                logger.warning(f"特征向量中心性未完全收敛")
                ec = e.args[1] if len(e.args) > 1 else {}

            centrality_results['eigenvector_centrality'] = ensure_complete_centrality(
                ec, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"特征向量中心性失败: {e}")
            centrality_results['eigenvector_centrality'] = {i: 0.0 for i in range(num_nodes)}

        try:
            logger.info("  计算 Collective Influence...")
            ci = calculate_collective_influence_v2(merged_graph, l=2)
            centrality_results['collective_influence'] = ensure_complete_centrality(
                ci, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"集体影响力失败: {e}")
            centrality_results['collective_influence'] = {i: 0.0 for i in range(num_nodes)}

        # ========== 新增4种张量方法中心性指标（稀疏矩阵+2N维向量版本）==========
        tensor_centralities = compute_tensor_centralities_2n_sparse(G1, G2, original_nodes)

        # 反向映射到原始节点ID
        centrality_results_original = {}
        for metric, values_remapped in centrality_results.items():
            if metric in ['multiheterorank_vector', 'multiheterorank_reverse_mapping',
                          'multiheterorank_num_nodes']:
                centrality_results_original[metric] = values_remapped
            else:
                centrality_results_original[metric] = {}
                for remapped_id in range(num_nodes):
                    if remapped_id in reverse_mapping:
                        original_id = reverse_mapping[remapped_id]
                        centrality_results_original[metric][original_id] = values_remapped.get(remapped_id, 0.0)

        # 添加张量方法结果（包括2N维向量和映射信息）
        centrality_results_original.update(tensor_centralities)

        logger.info("所有12种中心性指标计算完成!")
        logger.info("⭐ 5种多层方法使用2N维向量: MultiHeteroRank, ML-PageRank, ML-Eigenvector, ML-Betweenness, Coupled-PageRank")
        logger.info("⭐ 4种张量方法使用稀疏矩阵计算")
        return centrality_results_original

    except Exception as e:
        logger.error(f"中心性计算失败: {e}\n{traceback.format_exc()}")
        return {}


# ========================================================================
# 攻击-保护实验核心函数
# ========================================================================

def attack_protect_experiment(G1, G2, protection_strategy, attack_type='targeted',
                              protection_ratio=0.1, attack_ratio=0.05,
                              max_iterations=100):
    """攻击-保护实验"""

    remove_edge = [set(), set()]
    G1_temp = G1.copy()
    G2_temp = G2.copy()
    connected_components = MCC(G1_temp, G2_temp, remove_edge)
    initial_lmcc = find_max_set_length(connected_components)

    N = len(set(G1.nodes()) | set(G2.nodes()))

    protect_num = max(1, int(N * protection_ratio))
    attack_num = max(1, int(N * attack_ratio))

    G1_work = G1.copy()
    G2_work = G2.copy()

    removed_nodes = set()
    protected_nodes = set()

    cost_fractions = [0.0]
    normalized_lmcc = [1.0]

    total_removed_cost = 0

    logger.info(f"开始攻击-保护实验: {attack_type}, 每次保护{protect_num}个节点, 攻击{attack_num}个节点")

    for iteration in range(max_iterations):
        remaining_nodes = [n for n in G1_work.nodes() if n not in removed_nodes and n not in protected_nodes]

        if len(remaining_nodes) == 0:
            logger.info(f"所有节点已被移除或保护,实验结束于第{iteration}次迭代")
            break

        nodes_to_protect = []
        for node in protection_strategy:
            if node not in removed_nodes and node not in protected_nodes:
                nodes_to_protect.append(node)
                if len(nodes_to_protect) >= protect_num:
                    break

        protected_nodes.update(nodes_to_protect)

        attackable_nodes = [n for n in G1_work.nodes()
                            if n not in removed_nodes and n not in protected_nodes]

        if len(attackable_nodes) == 0:
            logger.info(f"没有可攻击节点,实验结束于第{iteration}次迭代")
            break

        nodes_to_remove = []
        if attack_type == 'targeted':
            for node in protection_strategy:
                if node in attackable_nodes:
                    nodes_to_remove.append(node)
                    if len(nodes_to_remove) >= attack_num:
                        break
        else:
            if len(attackable_nodes) >= attack_num:
                nodes_to_remove = np.random.choice(attackable_nodes,
                                                   size=attack_num,
                                                   replace=False).tolist()
            else:
                nodes_to_remove = attackable_nodes

        for node in nodes_to_remove:
            removed_nodes.add(node)
            if G1_work.has_node(node):
                G1_work.remove_node(node)
            if G2_work.has_node(node):
                G2_work.remove_node(node)

        remove_edge_temp = [set(), set()]
        G1_temp = G1_work.copy()
        G2_temp = G2_work.copy()
        connected_components = MCC(G1_temp, G2_temp, remove_edge_temp)
        current_lmcc = find_max_set_length(connected_components)

        total_removed_cost += len(nodes_to_remove)
        cost_fraction = total_removed_cost / N
        norm_lmcc = current_lmcc / initial_lmcc if initial_lmcc > 0 else 0

        cost_fractions.append(cost_fraction)
        normalized_lmcc.append(norm_lmcc)

        if (iteration + 1) % 10 == 0 or iteration < 5:
            logger.info(f"  迭代 {iteration + 1}: 移除成本={cost_fraction:.4f}, "
                        f"LMCC={norm_lmcc:.4f}, 保护={len(protected_nodes)}, "
                        f"移除={len(removed_nodes)}")

        if current_lmcc <= 1:
            logger.info(f"网络已完全破碎,实验结束于第{iteration + 1}次迭代")
            break

        if len(removed_nodes) >= N * 0.9:
            logger.info(f"90%节点已被移除,实验结束")
            break

    audc = np.trapz(normalized_lmcc, cost_fractions)
    logger.info(f"  最终AUDC = {audc:.6f}")

    return cost_fractions, normalized_lmcc, audc


def run_multiple_strategies_experiment(G1, G2, strategies_dict, attack_type,
                                       protection_ratio=0.01, attack_ratio=0.01,
                                       num_repeats=1):
    """对多种保护策略运行实验"""
    results = {}

    for strategy_name, node_ranking in strategies_dict.items():
        logger.info(f"\n{'=' * 60}")
        logger.info(f"测试策略: {strategy_name}, 攻击类型: {attack_type}")
        logger.info(f"保护比例: {protection_ratio}, 攻击比例: {attack_ratio}")
        logger.info(f"{'=' * 60}")

        if attack_type == 'random':
            all_costs = []
            all_lmccs = []
            all_audcs = []

            for repeat in range(num_repeats):
                logger.info(f"  重复实验 {repeat + 1}/{num_repeats}")
                np.random.seed(repeat)

                cost_fractions, normalized_lmcc, audc = attack_protect_experiment(
                    G1, G2, node_ranking,
                    attack_type='random',
                    protection_ratio=protection_ratio,
                    attack_ratio=attack_ratio
                )

                all_costs.append(cost_fractions)
                all_lmccs.append(normalized_lmcc)
                all_audcs.append(audc)

            max_len = max(len(c) for c in all_costs)
            cost_grid = np.linspace(0, max([c[-1] for c in all_costs if len(c) > 0]), 100)

            interpolated_lmccs = []
            for costs, lmccs in zip(all_costs, all_lmccs):
                if len(costs) > 1:
                    interp_lmcc = np.interp(cost_grid, costs, lmccs)
                    interpolated_lmccs.append(interp_lmcc)

            mean_lmcc = np.mean(interpolated_lmccs, axis=0)
            std_lmcc = np.std(interpolated_lmccs, axis=0)
            mean_audc = np.mean(all_audcs)

            results[strategy_name] = {
                'cost': cost_grid.tolist(),
                'lmcc': mean_lmcc.tolist(),
                'lmcc_std': std_lmcc.tolist(),
                'audc': mean_audc
            }

            logger.info(f"  平均AUDC = {mean_audc:.6f} ± {np.std(all_audcs):.6f}")

        else:
            cost_fractions, normalized_lmcc, audc = attack_protect_experiment(
                G1, G2, node_ranking,
                attack_type='targeted',
                protection_ratio=protection_ratio,
                attack_ratio=attack_ratio
            )

            results[strategy_name] = {
                'cost': cost_fractions,
                'lmcc': normalized_lmcc,
                'audc': audc
            }

    return results


# ========================================================================
# 主函数 - 多网络分析 (更新为12种方法，使用2N维向量和稀疏矩阵)
# ========================================================================

def main_multi_networks():
    """
    主函数: 分析三个不同网络，只测试ratio=0.01的情况
    ⭐ 修改：5种多层方法使用2N维向量排序，4种张量方法使用稀疏矩阵
    ⭐ 新增：保存所有中间数据和结果数据，方便后续修改图形
    """

    # 网络配置
    networks_config = [
        # {
        #     'name': 'C.elegans',
        #     'file': 'celegans_connectome_multiplex',
        #     'num_nodes': 279
        # },
        {
            'name': 'S.pombe',
            'file': 'sacchpomb_genetic_multiplex',
            'num_nodes': 2559
        },
    ]

    base_path = "E:/traderank/Multi-network/多层网络数据集/multiplex_edges/"
    save_dir = "E:/traderank/钴产业链/结果3/robustness_results_with_tensor_2N_sparse"

    # 只测试一个比例
    test_ratio = 0.01
    layers = (1, 2)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 对每个网络单独进行分析
    for net_config in networks_config:
        network_name = net_config['name']
        network_file = net_config['file']
        num_nodes = net_config['num_nodes']

        logger.info(f"\n{'#' * 80}")
        logger.info(f"# 开始分析网络: {network_name}")
        logger.info(f"# ⭐ 5种多层方法使用2N维向量排序")
        logger.info(f"# ⭐ 4种张量方法使用稀疏矩阵计算")
        logger.info(f"{'#' * 80}\n")

        # 1. 加载网络
        data_path = f"{base_path}/{network_file}.edges"
        logger.info(f"加载网络文件: {data_path}")

        try:
            graphs = read_multiplex(data_path, num_nodes)
            G1 = graphs[layers[0] - 1]
            G2 = graphs[layers[1] - 1]

            logger.info(f"Layer {layers[0]}: {G1.number_of_nodes()} 节点, {G1.number_of_edges()} 边")
            logger.info(f"Layer {layers[1]}: {G2.number_of_nodes()} 节点, {G2.number_of_edges()} 边")
        except Exception as e:
            logger.error(f"加载网络失败: {e}")
            continue

        # 2. 计算中心性
        all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))
        centralities = compute_all_centralities(G1, G2, omega_val=1, original_nodes=all_nodes)

        # ⭐ 保存中心性结果
        save_centrality_results(centralities, save_dir, network_name)

        # 3. 生成策略 (现在包含12种方法)
        strategies_dict = {}

        # ⭐ 使用2N维向量排序的方法列表
        methods_using_2n_vector = [
            'multiheterorank',
            'multilayer_pagerank',
            'multilayer_eigenvector',
            # 'multilayer_betweenness',
            'coupled_pagerank'
        ]

        # 传统方法列表
        traditional_methods = [
            'degree_centrality',
            'weighted_degree_centrality',
            'pagerank',
            'betweenness',
            'closeness',
            'eigenvector_centrality',
            'collective_influence'
        ]

        # 获取映射信息
        reverse_mapping_tensor = centralities.get('tensor_reverse_mapping', {})
        num_nodes_tensor = centralities.get('tensor_num_nodes', len(all_nodes))
        reverse_mapping_domirank = centralities.get('multiheterorank_reverse_mapping', {})
        num_nodes_domirank = centralities.get('multiheterorank_num_nodes', len(all_nodes))

        # ⭐ 处理使用2N维向量的方法
        for method_name in methods_using_2n_vector:
            vector_key = f'{method_name}_vector'

            if vector_key in centralities:
                centrality_vector = centralities[vector_key]

                # 选择正确的映射
                if method_name == 'multiheterorank':
                    reverse_mapping = reverse_mapping_domirank
                    num_nodes_method = num_nodes_domirank
                else:
                    reverse_mapping = reverse_mapping_tensor
                    num_nodes_method = num_nodes_tensor

                logger.info(f"  策略 {method_name}: 使用2N维向量排序 (向量长度: {len(centrality_vector)})")
                solution = create_solution_from_2n_vector(
                    centrality_vector, reverse_mapping, num_nodes_method
                )
                strategies_dict[method_name] = solution
            elif method_name in centralities:
                # 回退到传统方法
                logger.info(f"  策略 {method_name}: 未找到2N维向量，使用传统字典排序")
                centrality_dict = centralities[method_name]
                sorted_nodes = sorted(centrality_dict.items(), key=lambda x: (-x[1], x[0]))
                solution = [node for node, _ in sorted_nodes]
                strategies_dict[method_name] = solution
            else:
                logger.warning(f"跳过未计算的方法: {method_name}")

        # 处理传统方法
        for method_name in traditional_methods:
            if method_name not in centralities:
                logger.warning(f"跳过未计算的方法: {method_name}")
                continue

            centrality_dict = centralities[method_name]
            sorted_nodes = sorted(centrality_dict.items(), key=lambda x: (-x[1], x[0]))
            solution = [node for node, _ in sorted_nodes]
            strategies_dict[method_name] = solution

            logger.info(f"  策略 {method_name}: {len(solution)} 个节点 (传统排序)")

        # ⭐ 保存策略排序
        save_strategies(strategies_dict, save_dir, network_name)

        # 4. 运行实验 - 目标攻击
        logger.info(f"\n{'=' * 80}")
        logger.info(f"开始目标攻击实验 - 比例: {test_ratio:.0%}")
        logger.info(f"{'=' * 80}")

        results_targeted = run_multiple_strategies_experiment(
            G1, G2, strategies_dict,
            attack_type='targeted',
            protection_ratio=test_ratio,
            attack_ratio=test_ratio,
            num_repeats=1
        )

        # 5. 运行实验 - 随机失效
        logger.info(f"\n{'=' * 80}")
        logger.info(f"开始随机失效实验 - 比例: {test_ratio:.0%}")
        logger.info(f"{'=' * 80}")

        results_random = run_multiple_strategies_experiment(
            G1, G2, strategies_dict,
            attack_type='random',
            protection_ratio=test_ratio,
            attack_ratio=test_ratio,
            num_repeats=1
        )

        # ⭐ 保存实验结果数据
        save_experiment_results(results_targeted, results_random, save_dir, network_name, test_ratio)

        # # 6. 绘制独立图形（从独立绘图模块导入）
        # from plot_results import plot_single_network_separate
        # plot_single_network_separate(
        #     results_targeted, results_random,
        #     network_name, test_ratio, save_dir
        # )

        logger.info(f"\n{'#' * 80}")
        logger.info(f"# 网络 {network_name} 分析完成!")
        logger.info(f"{'#' * 80}\n")

    logger.info("\n" + "=" * 80)
    logger.info("所有网络分析完成!")
    logger.info("=" * 80)
    logger.info("⭐ 12种中心性方法:")
    logger.info("  传统7种: Degree, Weighted Degree, PageRank, Betweenness, Closeness, Eigenvector, CI")
    logger.info("  多层5种(2N维向量排序): MultiHeteroRank, ML-PageRank, ML-Eigenvector, ML-Betweenness, Coupled-PageRank")
    logger.info("  ⭐ 4种张量方法使用稀疏矩阵计算，大幅减少内存使用")
    logger.info("=" * 80)
    logger.info("⭐ 数据输出文件:")
    logger.info("  - *_centralities.json/pkl: 中心性计算结果")
    logger.info("  - *_strategies.json: 策略排序结果")
    logger.info("  - *_experiment_results.json/pkl: 实验结果数据")
    logger.info("  - *_audc_summary.csv: AUDC汇总表")
    logger.info("=" * 80)


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)
    main_multi_networks()