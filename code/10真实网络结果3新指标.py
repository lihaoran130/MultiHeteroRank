import numpy as np
import time
import os
import pandas as pd
import random
import argparse
import networkx as nx
from scipy import sparse
import sys
import logging
import traceback
import warnings
from collections import defaultdict
from scipy.sparse.linalg import eigsh, norm
from sklearn.preprocessing import normalize
import itertools

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========================================================================
# 真实网络数据配置
# ========================================================================

REAL_NETWORK_CONFIGS = {
    'fao_trade': {
        'nodes': 214,
        'layers': (1, 2),
        'description': '联合国粮农组织贸易网络'
    },
    'celegans_connectome': {
        'nodes': 279,
        'layers': (2, 3),
        'description': '秀丽隐杆线虫神经连接网络'
    },
    'Brain': {
        'nodes': 242,
        'layers': (1, 2),
        'description': '脑网络连接组'
    },
    'Krackhardt-High-Tech': {
        'nodes': 21,
        'layers': (2, 3),
        'description': '克拉克哈特高科技公司组织网络'
    },
    'london_transport': {
        'nodes': 369,
        'layers': (2, 3),
        'description': '伦敦公共交通多层网络'
    },
    'Phys': {
        'nodes': 246,
        'layers': (2, 3),
        'description': '物理学家合作网络(多层)'
    },
    'fb-tw': {
        'nodes': 1043,
        'layers': (1, 2),
        'description': 'Facebook-Twitter社交网络'
    },
    'netsci_co-authorship': {
        'nodes': 1400,
        'layers': (1, 2),
        'description': '网络科学合作者网络'
    },
    'sacchpomb_genetic': {
        'nodes': 4092,
        'layers': (4, 6),
        'description': '酵母基因相互作用网络'
    },
    'homo_genetic': {
        'nodes': 18222,
        'layers': (1, 2),
        'description': '人类基因相互作用网络'
    },
    'Sanremo2016_final': {
        'nodes': 56562,
        'layers': (1, 2),
        'description': '2016圣雷莫音乐节社交网络'
    },
    'AirTrain': {
        'nodes': 84,
        'layers': (1, 2),
        'description': '航空列车运输网络'
    },
    'EUAirTransportation': {
        'nodes': 450,
        'layers': (1, 2),
        'description': '欧盟航空运输网络'
    },
}


def get_network_info(network_name):
    """获取网络信息"""
    if network_name in REAL_NETWORK_CONFIGS:
        config = REAL_NETWORK_CONFIGS[network_name]
        return config['nodes'], config['layers'], config['description']
    else:
        logger.warning(f"未知网络: {network_name}")
        return None, None, None


def list_available_networks():
    """列出所有可用的网络及其信息"""
    logger.info("\n" + "=" * 80)
    logger.info("可用的真实网络数据集:")
    logger.info("=" * 80)

    categories = {
        '小规模网络 (< 300节点)': [],
        '中等规模网络 (300-1500节点)': [],
        '大规模网络 (> 1500节点)': []
    }

    for name, config in REAL_NETWORK_CONFIGS.items():
        nodes = config['nodes']
        if nodes < 300:
            categories['小规模网络 (< 300节点)'].append((name, config))
        elif nodes < 1500:
            categories['中等规模网络 (300-1500节点)'].append((name, config))
        else:
            categories['大规模网络 (> 1500节点)'].append((name, config))

    for category, networks in categories.items():
        if networks:
            logger.info(f"\n{category}:")
            for name, config in sorted(networks, key=lambda x: x[1]['nodes']):
                logger.info(f"  - {name}")
                logger.info(f"    节点数: {config['nodes']}, "
                            f"层: {config['layers']}, "
                            f"说明: {config['description']}")


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ========================================================================
# MCC计算函数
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
    """计算2层网络的多层连通分量"""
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

    if iteration >= max_iterations:
        logger.warning(f"MCC达到最大迭代次数: {max_iterations}")

    return connected_components1


def find_max_set_length(set_list):
    """返回集合列表中最大集合的长度"""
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
# 张量方法多层网络中心性计算类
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

    def add_layer(self, layer_id: int, adjacency_matrix: np.ndarray, directed: bool = True):
        """
        Add a layer to the multilayer network

        Args:
            layer_id: Identifier for the layer
            adjacency_matrix: Adjacency matrix for the layer
            directed: Whether the layer is directed
        """
        self.layers[layer_id] = adjacency_matrix.copy()
        self.layer_sizes[layer_id] = adjacency_matrix.shape[0]

        if not directed:
            # Make symmetric for undirected networks
            self.layers[layer_id] = (adjacency_matrix + adjacency_matrix.T) / 2

    def add_interlayer_links(self, layer_from: int, layer_to: int, link_matrix: np.ndarray):
        """
        Add interlayer connections between two layers

        Args:
            layer_from: Source layer
            layer_to: Target layer
            link_matrix: Matrix representing interlayer connections
                       Shape: (nodes_in_layer_to, nodes_in_layer_from)
        """
        if (layer_from, layer_to) not in self.interlayer_links:
            self.interlayer_links[(layer_from, layer_to)] = link_matrix.copy()
        else:
            self.interlayer_links[(layer_from, layer_to)] += link_matrix

    def get_layer(self, layer_id: int) -> np.ndarray:
        """Get adjacency matrix for a specific layer"""
        return self.layers.get(layer_id, np.array([]))

    def get_interlayer_links(self, layer_from: int, layer_to: int) -> np.ndarray:
        """Get interlayer connection matrix between two layers"""
        return self.interlayer_links.get((layer_from, layer_to),
                                         np.zeros((self.layer_sizes.get(layer_to, 0),
                                                   self.layer_sizes.get(layer_from, 0))))


class CoupledPageRank:
    """
    Implementation of the Coupled PageRank algorithm for multilayer networks
    ⭐ 修改：返回完整的2N维向量而不是聚合结果
    """

    def __init__(self, multilayer_network: MultilayerNetwork,
                 damping_factor: float = 0.85,
                 feedback_strength=None,
                 tolerance: float = 1e-6,
                 max_iterations: int = 1000):
        """
        Initialize the Coupled PageRank algorithm
        """
        self.network = multilayer_network
        self.damping_factor = damping_factor
        self.tolerance = tolerance
        self.max_iterations = max_iterations

        # Initialize feedback strength parameters
        if feedback_strength is None:
            self.feedback_strength = {}
            # Set default feedback strength of 0.5 for all layer pairs
            for layer_i in self.network.layers.keys():
                for layer_j in self.network.layers.keys():
                    if layer_i != layer_j:
                        self.feedback_strength[(layer_j, layer_i)] = 0.5
        else:
            self.feedback_strength = feedback_strength.copy()

        # Initialize centrality vectors
        self.centrality = {}
        for layer_id in self.network.layers.keys():
            n_nodes = self.network.layer_sizes[layer_id]
            self.centrality[layer_id] = np.ones(n_nodes) / n_nodes

        self.convergence_history = []

    def _compute_transition_matrix(self, adjacency_matrix: np.ndarray) -> np.ndarray:
        """
        Compute the transition matrix for PageRank from adjacency matrix
        """
        n = adjacency_matrix.shape[0]

        # Handle nodes with zero out-degree
        out_degrees = np.sum(adjacency_matrix, axis=1)
        out_degrees[out_degrees == 0] = 1  # Avoid division by zero

        # Create transition matrix (column-normalized adjacency matrix)
        transition_matrix = adjacency_matrix.T / out_degrees

        return transition_matrix

    def _pagerank_step(self, layer_id: int, centrality: np.ndarray) -> np.ndarray:
        """
        Perform one PageRank iteration for a single layer
        """
        adj_matrix = self.network.get_layer(layer_id)
        if adj_matrix.size == 0:
            return centrality

        n_nodes = self.network.layer_sizes[layer_id]
        transition_matrix = self._compute_transition_matrix(adj_matrix)

        # PageRank update
        new_centrality = (self.damping_factor * transition_matrix @ centrality +
                          (1 - self.damping_factor) * np.ones(n_nodes))

        return new_centrality

    def _feedback_step(self, layer_id: int, temp_centrality) -> np.ndarray:
        """
        Apply information feedback mechanism
        """
        current_centrality = temp_centrality[layer_id].copy()

        # Apply feedback from other layers
        for source_layer in self.network.layers.keys():
            if source_layer == layer_id:
                continue

            theta = self.feedback_strength.get((source_layer, layer_id), 0.0)

            if theta == 0.0:
                continue

            interlayer_matrix = self.network.get_interlayer_links(source_layer, layer_id)

            if interlayer_matrix.size == 0:
                continue

            # Calculate feedback influence for each node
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
        """
        Normalize centrality vector to sum to 1
        """
        total = np.sum(centrality)
        if total > 0:
            return centrality / total
        else:
            # Return uniform distribution if all centralities are zero
            return np.ones(len(centrality)) / len(centrality)

    def compute_centrality(self) -> dict:
        """
        Compute the multilayer centrality using the coupled PageRank algorithm
        """
        for iteration in range(self.max_iterations):
            temp_centrality = {}
            old_centrality = {}

            # Store old centralities for convergence check
            for layer_id in self.network.layers.keys():
                old_centrality[layer_id] = self.centrality[layer_id].copy()

            # Step 1: Compute individual PageRank for each layer
            for layer_id in self.network.layers.keys():
                temp_centrality[layer_id] = self._pagerank_step(layer_id, self.centrality[layer_id])

            # Step 2: Apply feedback mechanism
            for layer_id in self.network.layers.keys():
                self.centrality[layer_id] = self._feedback_step(layer_id, temp_centrality)
                self.centrality[layer_id] = self._normalize_centrality(self.centrality[layer_id])

            # Check convergence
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
    """

    def __init__(self, networks, interlayer_coupling=0.5):
        """
        Initialize with list of network layers

        Args:
            networks: List of NetworkX graphs representing different layers
            interlayer_coupling: Strength of coupling between layers
        """
        self.networks = networks
        self.num_layers = len(networks)
        self.interlayer_coupling = interlayer_coupling

        # Get the maximum number of nodes across all layers
        self.max_nodes = max(G.number_of_nodes() for G in networks)

        # Create adjacency tensor
        self.adjacency_tensor = self._create_adjacency_tensor()

        # Create interlayer connection matrices
        self.interlayer_tensor = self._create_interlayer_tensor()

        # Create supra-adjacency matrix
        self.supra_matrix = self._create_supra_adjacency_matrix()

    def _create_adjacency_tensor(self):
        """Create 3D adjacency tensor from network layers"""
        tensor = np.zeros((self.max_nodes, self.max_nodes, self.num_layers))

        for layer_idx, G in enumerate(self.networks):
            adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
            n_nodes = G.number_of_nodes()
            tensor[:n_nodes, :n_nodes, layer_idx] = adj_matrix

        return tensor

    def _create_interlayer_tensor(self):
        """Create interlayer coupling tensor"""
        # Simple identity coupling between layers
        interlayer = np.zeros((self.max_nodes, self.max_nodes, self.num_layers, self.num_layers))

        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    # Create identity matrix for interlayer connections
                    min_nodes = min(self.networks[i].number_of_nodes(),
                                    self.networks[j].number_of_nodes())
                    np.fill_diagonal(interlayer[:min_nodes, :min_nodes, i, j],
                                     self.interlayer_coupling)

        return interlayer

    def _create_supra_adjacency_matrix(self):
        """Create supra-adjacency matrix for tensor operations"""
        total_nodes = self.max_nodes * self.num_layers
        supra_matrix = np.zeros((total_nodes, total_nodes))

        # Fill intralayer blocks
        for layer_idx, G in enumerate(self.networks):
            start_idx = layer_idx * self.max_nodes
            end_idx = start_idx + self.max_nodes

            adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
            n_nodes = G.number_of_nodes()

            supra_matrix[start_idx:start_idx + n_nodes,
            start_idx:start_idx + n_nodes] = adj_matrix

        # Fill interlayer blocks
        for i in range(self.num_layers):
            for j in range(self.num_layers):
                if i != j:
                    start_i = i * self.max_nodes
                    start_j = j * self.max_nodes
                    min_nodes = min(self.networks[i].number_of_nodes(),
                                    self.networks[j].number_of_nodes())

                    # Identity coupling between corresponding nodes
                    for k in range(min_nodes):
                        supra_matrix[start_i + k, start_j + k] = self.interlayer_coupling

        return supra_matrix

    def multilayer_pagerank_tensor_2n_vector(self, damping_factor=0.85, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改：返回完整的2N维PageRank向量而不是聚合结果
        """
        total_nodes = self.max_nodes * self.num_layers

        # Initialize PageRank vector
        pagerank_vector = np.ones(total_nodes) / total_nodes

        # Create transition matrix from supra-adjacency matrix
        out_degrees = np.sum(self.supra_matrix, axis=1)
        out_degrees[out_degrees == 0] = 1  # Avoid division by zero

        # Normalize to create transition matrix
        transition_matrix = self.supra_matrix.T / out_degrees

        # Power iteration
        for iteration in range(max_iter):
            old_vector = pagerank_vector.copy()

            # PageRank update equation
            pagerank_vector = (damping_factor * (transition_matrix @ pagerank_vector) +
                               (1 - damping_factor) * np.ones(total_nodes) / total_nodes)

            # Check convergence
            if np.linalg.norm(pagerank_vector - old_vector, ord=1) < tolerance:
                break

        # ⭐ 直接返回2N维向量，不做聚合
        return pagerank_vector

    def multilayer_eigenvector_tensor_2n_vector(self, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改：返回完整的2N维特征向量而不是聚合结果
        """
        # Use largest eigenvalue and eigenvector of supra-adjacency matrix
        try:
            eigenvalues, eigenvectors = eigsh(self.supra_matrix, k=1, which='LA',
                                              maxiter=max_iter, tol=tolerance)

            # Get the principal eigenvector
            principal_eigenvector = np.abs(eigenvectors[:, 0])

            # Normalize
            principal_eigenvector = principal_eigenvector / np.sum(principal_eigenvector)

            # ⭐ 直接返回2N维向量，不做聚合
            return principal_eigenvector

        except Exception as e:
            # Fallback to power iteration if sparse solver fails
            return self._eigenvector_power_iteration_2n_vector()

    def _eigenvector_power_iteration_2n_vector(self, max_iter=1000, tolerance=1e-6):
        """⭐ Fallback eigenvector centrality - 返回2N维向量"""
        total_nodes = self.supra_matrix.shape[0]
        eigenvector = np.random.rand(total_nodes)
        eigenvector = eigenvector / np.linalg.norm(eigenvector)

        for iteration in range(max_iter):
            old_vector = eigenvector.copy()

            # Power iteration step
            eigenvector = self.supra_matrix @ eigenvector

            # Normalize
            norm_val = np.linalg.norm(eigenvector)
            if norm_val > 0:
                eigenvector = eigenvector / norm_val
            else:
                break

            # Check convergence
            if np.linalg.norm(eigenvector - old_vector) < tolerance:
                break

        # ⭐ 直接返回2N维向量
        return np.abs(eigenvector)

    def multilayer_betweenness_tensor_2n_vector(self, sample_ratio=0.1):
        """
        ⭐ 修改：返回完整的2N维介数中心性向量而不是聚合结果
        """
        total_nodes = self.max_nodes * self.num_layers
        betweenness = np.zeros(total_nodes)

        # Sample pairs of nodes for efficiency
        all_supra_nodes = list(range(total_nodes))

        # 过滤掉实际不存在的节点位置
        valid_supra_nodes = []
        for layer_idx in range(self.num_layers):
            n_nodes_in_layer = self.networks[layer_idx].number_of_nodes()
            for node in range(n_nodes_in_layer):
                valid_supra_nodes.append(layer_idx * self.max_nodes + node)

        sample_size = max(1, int(len(valid_supra_nodes) * sample_ratio))

        # Sample pairs
        if len(valid_supra_nodes) > 2:
            all_pairs = list(itertools.combinations(valid_supra_nodes, 2))
            if len(all_pairs) > sample_size:
                sampled_pairs = random.sample(all_pairs, sample_size)
            else:
                sampled_pairs = all_pairs
        else:
            sampled_pairs = []

        # Create networkx graph from supra matrix for shortest path calculation
        supra_graph = nx.from_numpy_array(self.supra_matrix)

        # Calculate betweenness using shortest paths on supra-graph
        for supra_node1, supra_node2 in sampled_pairs:
            try:
                if supra_node1 == supra_node2:
                    continue

                if supra_graph.has_node(supra_node1) and supra_graph.has_node(supra_node2):
                    try:
                        path = nx.shortest_path(supra_graph, supra_node1, supra_node2)
                        # ⭐ 直接更新2N维向量中的位置
                        for intermediate_supra_node in path[1:-1]:
                            betweenness[intermediate_supra_node] += 1
                    except nx.NetworkXNoPath:
                        continue

            except Exception as e:
                continue

        # Normalize betweenness
        total = np.sum(betweenness)
        if total > 0:
            betweenness = betweenness / total

        # ⭐ 直接返回2N维向量
        return betweenness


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
# ⭐ 从2N维向量创建解决方案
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


def compute_multilayer_centralities(G1, G2, original_nodes=None):
    """
    ⭐ 修改：计算张量方法的多层网络中心性指标，保存完整的2N维向量
    MultilayerPageRank, MultilayerEigenvector, MultilayerBetweenness, CoupledPageRank
    """
    try:
        if original_nodes is None:
            original_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

        num_nodes = len(original_nodes)
        centrality_results = {}

        # Create node mapping to ensure consistent indexing
        node_mapping = {original_id: new_id for new_id, original_id in enumerate(original_nodes)}
        reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

        # Remap graphs to use consistent node IDs
        G1_remapped = nx.relabel_nodes(G1, node_mapping)
        G2_remapped = nx.relabel_nodes(G2, node_mapping)

        # Create network list for tensor calculations
        networks = [G1_remapped, G2_remapped]

        logger.info("开始计算张量方法的多层网络中心性指标（2N维向量版本）...")

        # ⭐ 保存公共信息
        centrality_results['reverse_mapping'] = reverse_mapping
        centrality_results['num_nodes'] = num_nodes

        # 1. MultilayerPageRank (张量方法) - ⭐ 返回2N维向量
        try:
            logger.info("  计算 MultilayerPageRank...")
            tensor_calc = TensorMultilayerCentrality(networks)
            pagerank_vector = tensor_calc.multilayer_pagerank_tensor_2n_vector()

            centrality_results['MultilayerPageRank_vector'] = pagerank_vector
            # 为兼容性创建dummy字典
            centrality_results['MultilayerPageRank'] = {i: 0.0 for i in range(num_nodes)}
            logger.info(f"    ✓ MultilayerPageRank计算成功，保存2N={len(pagerank_vector)}维向量")
        except Exception as e:
            logger.error(f"MultilayerPageRank计算失败: {e}")
            centrality_results['MultilayerPageRank'] = {i: 0.0 for i in range(num_nodes)}

        # 2. MultilayerEigenvector (张量方法) - ⭐ 返回2N维向量
        try:
            logger.info("  计算 MultilayerEigenvector...")
            tensor_calc = TensorMultilayerCentrality(networks)
            eigenvector_vector = tensor_calc.multilayer_eigenvector_tensor_2n_vector()

            centrality_results['MultilayerEigenvector_vector'] = eigenvector_vector
            # 为兼容性创建dummy字典
            centrality_results['MultilayerEigenvector'] = {i: 0.0 for i in range(num_nodes)}
            logger.info(f"    ✓ MultilayerEigenvector计算成功，保存2N={len(eigenvector_vector)}维向量")
        except Exception as e:
            logger.error(f"MultilayerEigenvector计算失败: {e}")
            centrality_results['MultilayerEigenvector'] = {i: 0.0 for i in range(num_nodes)}

        # 3. MultilayerBetweenness (张量方法) - ⭐ 返回2N维向量
        try:
            logger.info("  计算 MultilayerBetweenness...")
            tensor_calc = TensorMultilayerCentrality(networks)
            betweenness_vector = tensor_calc.multilayer_betweenness_tensor_2n_vector()

            centrality_results['MultilayerBetweenness_vector'] = betweenness_vector
            # 为兼容性创建dummy字典
            centrality_results['MultilayerBetweenness'] = {i: 0.0 for i in range(num_nodes)}
            logger.info(f"    ✓ MultilayerBetweenness计算成功，保存2N={len(betweenness_vector)}维向量")
        except Exception as e:
            logger.error(f"MultilayerBetweenness计算失败: {e}")
            centrality_results['MultilayerBetweenness'] = {i: 0.0 for i in range(num_nodes)}

        # 4. CoupledPageRank - ⭐ 返回2N维向量
        try:
            logger.info("  计算 CoupledPageRank...")
            # 创建多层网络结构
            multilayer_net = MultilayerNetwork(len(networks))

            # 添加层
            for layer_idx, G in enumerate(networks):
                adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
                multilayer_net.add_layer(layer_idx, adj_matrix, directed=False)

            # 添加层间连接 (简单的身份映射)
            for i in range(len(networks)):
                for j in range(len(networks)):
                    if i != j:
                        min_nodes_ij = min(networks[i].number_of_nodes(),
                                           networks[j].number_of_nodes())
                        interlayer_matrix = np.zeros((networks[j].number_of_nodes(),
                                                      networks[i].number_of_nodes()))
                        np.fill_diagonal(interlayer_matrix[:min_nodes_ij, :min_nodes_ij], 0.5)
                        multilayer_net.add_interlayer_links(i, j, interlayer_matrix)

            # 计算Coupled PageRank - ⭐ 使用新方法获取2N维向量
            coupled_pr = CoupledPageRank(multilayer_net)
            coupled_vector = coupled_pr.compute_centrality_2n_vector(num_nodes)

            centrality_results['CoupledPageRank_vector'] = coupled_vector
            # 为兼容性创建dummy字典
            centrality_results['CoupledPageRank'] = {i: 0.0 for i in range(num_nodes)}
            logger.info(f"    ✓ CoupledPageRank计算成功，保存2N={len(coupled_vector)}维向量")
        except Exception as e:
            logger.error(f"CoupledPageRank计算失败: {e}")
            centrality_results['CoupledPageRank'] = {i: 0.0 for i in range(num_nodes)}

        return centrality_results

    except Exception as e:
        logger.error(f"中心性计算失败: {e}")
        return {
            'MultilayerPageRank': {i: 0.0 for i in range(len(original_nodes or []))},
            'MultilayerEigenvector': {i: 0.0 for i in range(len(original_nodes or []))},
            'MultilayerBetweenness': {i: 0.0 for i in range(len(original_nodes or []))},
            'CoupledPageRank': {i: 0.0 for i in range(len(original_nodes or []))}
        }


# ========================================================================
# 权重计算函数
# ========================================================================

def calculate_node_weights(G1, G2):
    """计算每个节点的权重（基于度归一化）"""
    weights = [{}, {}]

    degree1 = dict(G1.degree())
    maxDegree1 = max(degree1.values()) if degree1 else 1

    degree2 = dict(G2.degree())
    maxDegree2 = max(degree2.values()) if degree2 else 1

    all_nodes = set(G1.nodes()) | set(G2.nodes())

    for node in all_nodes:
        weights[0][node] = degree1.get(node, 0) / maxDegree1
        weights[1][node] = degree2.get(node, 0) / maxDegree2

    return weights


# ========================================================================
# 主要计算函数
# ========================================================================

def GetSolution_with_centralities(data_test, save_dir, stepRatio, n, layers):
    """
    ⭐ 修改：主要的计算函数，使用2N维向量直接排序
    """

    try:
        logger.info(f"\n开始处理数据: {data_test}")
        logger.info(f"节点数: {n}, 层: {layers}")

        # 直接使用主输出目录，不创建子目录
        test_name = data_test.split('/')[-1].replace('.edges', '').replace('_multiplex', '')
        save_dir_local = save_dir
        mkdir(save_dir_local)

        graphs = read_multiplex(data_test, n)
        if len(graphs) < 2:
            logger.error("至少需要2层网络")
            return []

        G1, G2 = graphs[layers[0] - 1], graphs[layers[1] - 1]

        logger.info(f"第{layers[0]}层: {G1.number_of_nodes()}个节点, {G1.number_of_edges()}条边")
        logger.info(f"第{layers[1]}层: {G2.number_of_nodes()}个节点, {G2.number_of_edges()}条边")

        all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

        # 计算权重
        weights = calculate_node_weights(G1, G2)

        total_weight0 = sum(weights[0].values()) if weights[0] else 1
        total_weight1 = sum(weights[1].values()) if weights[1] else 1

        logger.info(f"层权重总和: 第{layers[0]}层={total_weight0:.2f}, 第{layers[1]}层={total_weight1:.2f}")

        # 计算初始MCC
        remove_edge_init = [set(), set()]
        G1_mcc = G1.copy()
        G2_mcc = G2.copy()
        connected_components = MCC(G1_mcc, G2_mcc, remove_edge_init)
        initial_mcc = find_max_set_length(connected_components)

        logger.info(f"初始最大连通分量: {initial_mcc}")

        # 计算所有中心性指标
        logger.info("开始计算所有中心性指标...")
        centralities = compute_multilayer_centralities(G1, G2, all_nodes)

        # 中心性方法列表
        centrality_methods = [
            'MultilayerPageRank',
            'MultilayerEigenvector',
            'MultilayerBetweenness',
            'CoupledPageRank'
        ]

        results_summary = []

        # 获取公共信息
        reverse_mapping = centralities.get('reverse_mapping', {i: i for i in range(len(all_nodes))})
        num_nodes = centralities.get('num_nodes', len(all_nodes))

        for method_name in centrality_methods:
            if method_name not in centralities:
                logger.warning(f"跳过未计算的方法: {method_name}")
                continue

            logger.info(f"\n开始测试方法: {method_name}")

            try:
                # ⭐ 检查是否有2N维向量
                vector_key = f'{method_name}_vector'
                if vector_key in centralities:
                    centrality_vector = centralities[vector_key]
                    logger.info(f"  使用2N维向量直接排序 (向量长度: {len(centrality_vector)})")
                    solution = create_solution_from_2n_vector(
                        centrality_vector, reverse_mapping, num_nodes
                    )
                else:
                    # 回退到传统方法
                    logger.info(f"  未找到2N维向量，使用传统字典排序")
                    centrality_dict = centralities[method_name]
                    sorted_nodes = sorted(centrality_dict.items(), key=lambda x: (-x[1], x[0]))
                    solution = [node for node, _ in sorted_nodes]

                # 文件命名与代码2保持一致
                result_file1 = f'{save_dir_local}/Solution_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'
                result_file2 = f'{save_dir_local}/NormalizedLMCC_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'
                result_file3 = f'{save_dir_local}/Cost_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'

                with open(result_file1, 'w') as f_out:
                    for node in solution:
                        f_out.write(f'{node}\n')

                MaxCCList = [1.0]
                cost_list = [0.0]
                total_cost = 0.0

                G1_work = G1.copy()
                G2_work = G2.copy()
                covered_set = set()

                for idx, node in enumerate(solution):
                    covered_set.add(node)
                    if G1_work.has_node(node):
                        G1_work.remove_node(node)
                    if G2_work.has_node(node):
                        G2_work.remove_node(node)

                    remove_edge_temp = [set(), set()]
                    G1_temp = G1_work.copy()
                    G2_temp = G2_work.copy()
                    connected_components = MCC(G1_temp, G2_temp, remove_edge_temp)
                    current_mcc = find_max_set_length(connected_components)
                    normalized_mcc = current_mcc / initial_mcc if initial_mcc > 0 else 0
                    MaxCCList.append(normalized_mcc)

                    node_cost = (weights[0].get(node, 0) / total_weight0 +
                                 weights[1].get(node, 0) / total_weight1) / 2.0
                    total_cost += node_cost
                    cost_list.append(total_cost)

                    if (idx + 1) % 500 == 0 or idx < 10:
                        logger.info(f"  进度: {idx + 1}/{len(solution)}, "
                                    f"节点: {node}, "
                                    f"LMCC={normalized_mcc:.4f}, "
                                    f"Cost={total_cost:.4f}")

                    if current_mcc <= 1:
                        logger.info(f"  网络已完全破碎，提前结束于第{idx + 1}步")
                        remaining_nodes = solution[idx + 1:]
                        for rem_node in remaining_nodes:
                            MaxCCList.append(1 / initial_mcc if initial_mcc > 0 else 0)
                            rem_cost = (weights[0].get(rem_node, 0) / total_weight0 +
                                        weights[1].get(rem_node, 0) / total_weight1) / 2.0
                            total_cost += rem_cost
                            cost_list.append(total_cost)
                        break

                with open(result_file2, 'w') as f_out:
                    for lmcc in MaxCCList:
                        f_out.write(f'{lmcc:.8f}\n')

                with open(result_file3, 'w') as f_out:
                    for cost in cost_list:
                        f_out.write(f'{cost:.8f}\n')

                if len(MaxCCList) > 1 and len(cost_list) >= len(MaxCCList):
                    audc = np.trapz(MaxCCList, cost_list[:len(MaxCCList)])
                else:
                    audc = 0.0

                results_summary.append({
                    'method': method_name,
                    'audc': audc,
                    'final_cost': total_cost,
                    'final_mcc': MaxCCList[-1] if MaxCCList else 0
                })

                logger.info(f"  方法 {method_name} 完成: AUDC={audc:.6f}, 最终Cost={total_cost:.4f}")

            except Exception as e:
                logger.error(f"  方法 {method_name} 失败: {e}")
                logger.error(traceback.format_exc())

        if results_summary:
            df = pd.DataFrame(results_summary)
            summary_file = f'{save_dir_local}/summary_{test_name}_{layers[0]}{layers[1]}.csv'
            df.to_csv(summary_file, index=False)
            logger.info(f"\n结果摘要已保存: {summary_file}")
            logger.info("\n各方法AUDC对比:")
            for _, row in df.iterrows():
                logger.info(f"  {row['method']}: {row['audc']:.6f}")

        return results_summary

    except Exception as e:
        logger.error(f"处理数据失败: {e}")
        logger.error(traceback.format_exc())
        return []


def main():
    ap = argparse.ArgumentParser(description='真实网络多层网络拆解实验 - 张量方法版本（2N维向量排序）')
    ap.add_argument("-o", "--output",
                    default="E:/traderank/钴产业链/结果3/真实网络/tensor_methods_2n/",
                    help="输出路径")
    ap.add_argument("-n", "--networks",
                    nargs='+',
                    help="要测试的网络名称列表")
    ap.add_argument("-l", "--list",
                    action='store_true',
                    help="列出所有可用的网络")
    args = vars(ap.parse_args())

    if args['list']:
        list_available_networks()
        return

    # 修改数据路径，移除multiplex前缀
    data_test_path = "E:/traderank/Multi-network/多层网络数据集/multiplex_edges/"

    if args['networks']:
        test_networks = args['networks']
        data_test_name = []
        date_test_n = []
        data_test_layer = []

        for net_name in test_networks:
            # 支持带或不带_multiplex后缀的网络名称
            clean_name = net_name.replace('_multiplex', '')
            if clean_name in REAL_NETWORK_CONFIGS:
                config = REAL_NETWORK_CONFIGS[clean_name]
                data_test_name.append(net_name)  # 保留原文件名
                date_test_n.append(config['nodes'])
                data_test_layer.append(config['layers'])
            else:
                logger.warning(f"未知网络: {net_name}，跳过")
    else:
        data_test_name = [
            'fao_trade_multiplex',
            'celegans_connectome_multiplex',
            'fb-tw',
            'netsci_co-authorship_multiplex',
            'EUAirTransportation_multiplex',
            'AirTrain',
            'Krackhardt-High-Tech_multiplex',
            'london_transport_multiplex',
            'Brain',
        ]
        date_test_n = []
        data_test_layer = []

        for net_name in data_test_name:
            # 处理文件名到配置名的映射
            clean_name = net_name.replace('_multiplex', '')
            if clean_name in REAL_NETWORK_CONFIGS:
                config = REAL_NETWORK_CONFIGS[clean_name]
                date_test_n.append(config['nodes'])
                data_test_layer.append(config['layers'])

    save_dir = args['output']
    mkdir(save_dir)

    all_results = []
    start_time = time.time()

    logger.info(f"\n{'=' * 80}")
    logger.info(f"开始测试 {len(data_test_name)} 个网络 (张量方法 - 2N维向量排序)")
    logger.info(f"中心性方法: MultilayerPageRank, MultilayerEigenvector, MultilayerBetweenness, CoupledPageRank")
    logger.info(f"⭐ 所有方法均使用2N维向量直接排序，不采用取平均")
    logger.info(f"{'=' * 80}")

    for j in range(len(data_test_name)):
        stepRatio = 0.0
        logger.info(f'\n{"=" * 80}')
        logger.info(f'测试网络: {data_test_name[j]}')
        logger.info(f'节点数: {date_test_n[j]}, 层: {data_test_layer[j]}')
        logger.info(f'{"=" * 80}')

        data_test = data_test_path + data_test_name[j] + '.edges'

        results = GetSolution_with_centralities(
            data_test, save_dir,
            stepRatio, date_test_n[j], data_test_layer[j]
        )

        for result in results:
            result['network'] = data_test_name[j].replace('_multiplex', '')  # 清理网络名
            result['nodes'] = date_test_n[j]
            result['layers'] = str(data_test_layer[j])

        all_results.extend(results)

    if all_results:
        df_all = pd.DataFrame(all_results)
        overall_summary = f'{save_dir}/overall_summary.csv'
        df_all.to_csv(overall_summary, index=False)
        logger.info(f"\n总体结果已保存: {overall_summary}")

        logger.info("\n" + "=" * 80)
        logger.info(f"张量方法实验完成! 总用时: {(time.time() - start_time) / 60:.2f} 分钟")
        logger.info("=" * 80)
        logger.info("\n各张量方法AUDC对比 (越小越好):")
        method_avg = df_all.groupby('method')['audc'].mean().sort_values()
        for method, avg_audc in method_avg.items():
            logger.info(f"  {method}: {avg_audc:.6f}")

        logger.info("\n各网络结果:")
        clean_data_test_name = [name.replace('_multiplex', '') for name in data_test_name]
        for network in clean_data_test_name:
            network_results = df_all[df_all['network'] == network]
            if not network_results.empty:
                logger.info(f"\n  {network}:")
                for _, row in network_results.iterrows():
                    logger.info(f"    {row['method']}: AUDC={row['audc']:.6f}")


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    main()