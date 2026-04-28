"""
修改版:使用张量方法的三层网络中心性指标单节点逐步移除实验
========================================================
主要修改:
1. [TENSOR_METHODS] 使用4个张量中心性方法
2. [THREE_LAYER] 适配三层网络：MultilayerPageRank, MultilayerEigenvector, MultilayerBetweenness, CoupledPageRank
3. [REMOVE_DOMIRANK] 移除DomiRank相关代码
4. [SINGLE_NODE] 每次移除1个节点,而非按比例批量移除
5. [RECORD_EACH_STEP] 每移除一个节点记录一次LMCC和cost
6. [COST_CUMULATIVE] 基于节点度数的累积成本计算
7. [COMPATIBLE_OUTPUT] 兼容代码2和代码3的输出格式
8. ⭐[3N_VECTOR_SORT] 4个张量中心性方法采用3N维向量直接排序,不取平均
9. ⭐[MERGED_LMCC] LMCC计算采用合并网络连通分量方法
========================================================
"""
import sys

sys.path.append('D:/pythoncode/hererorank/单进程domirank//')
import networkx as nx
import numpy as np
import pandas as pd
import random
from collections import defaultdict
import itertools
from scipy import stats
import multiprocessing as mp
from functools import partial
import time
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import pickle
import hashlib
from tqdm import tqdm, trange
import warnings
import sqlite3
import os
from pathlib import Path
import glob
import logging
import traceback
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, norm
from sklearn.preprocessing import normalize

warnings.filterwarnings('ignore')

# 配置日志系统
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('D:/traderank/钴产业链/gmm_experiment_tensor_three_layer_3N.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ════════════════ 导入代码2的张量多层网络中心性计算类 ══════════════════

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
            # If all values are zero, return uniform distribution
            return np.ones_like(centrality) / len(centrality)

    def compute_centrality(self) -> dict:
        """
        Compute Coupled PageRank centrality for all layers

        Returns:
            Dictionary mapping layer_id to centrality vector
        """
        for iteration in range(self.max_iterations):
            old_centrality = {layer_id: centrality.copy()
                              for layer_id, centrality in self.centrality.items()}

            # Temporary storage for updated centralities
            temp_centrality = {}

            # Step 1: Update PageRank for each layer
            for layer_id in self.network.layers.keys():
                temp_centrality[layer_id] = self._pagerank_step(layer_id, self.centrality[layer_id])

            # Step 2: Apply inter-layer feedback
            for layer_id in self.network.layers.keys():
                temp_centrality[layer_id] = self._feedback_step(layer_id, temp_centrality)

            # Step 3: Normalize and update
            for layer_id in self.network.layers.keys():
                self.centrality[layer_id] = self._normalize_centrality(temp_centrality[layer_id])

            # Check for convergence
            total_change = 0
            for layer_id in self.network.layers.keys():
                change = np.sum(np.abs(self.centrality[layer_id] - old_centrality[layer_id]))
                total_change += change

            self.convergence_history.append(total_change)

            if total_change < self.tolerance:
                break

        return self.centrality


class TensorMultilayerCentrality:
    """
    Implementation of tensor-based multilayer network centrality measures
    适配三层网络
    ⭐ 修改版: 返回完整的3N维向量和映射信息,不再聚合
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

        # 记录每层的实际节点数
        self.layer_sizes = [G.number_of_nodes() for G in networks]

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

    def multilayer_pagerank_tensor(self, damping_factor=0.85, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改版: 返回完整的supra向量,不聚合
        Compute multilayer PageRank using tensor methods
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

        # ⭐ 返回完整向量,不再聚合
        return pagerank_vector

    def multilayer_eigenvector_tensor(self, max_iter=1000, tolerance=1e-6):
        """
        ⭐ 修改版: 返回完整的supra向量,不聚合
        Compute multilayer eigenvector centrality using tensor methods
        """
        # Use largest eigenvalue and eigenvector of supra-adjacency matrix
        try:
            eigenvalues, eigenvectors = eigsh(self.supra_matrix, k=1, which='LA',
                                              maxiter=max_iter, tol=tolerance)

            # Get the principal eigenvector
            principal_eigenvector = np.abs(eigenvectors[:, 0])

            # Normalize
            principal_eigenvector = principal_eigenvector / np.sum(principal_eigenvector)

            # ⭐ 返回完整向量,不再聚合
            return principal_eigenvector

        except Exception as e:
            # Fallback to power iteration if sparse solver fails
            return self._eigenvector_power_iteration()

    def _eigenvector_power_iteration(self, max_iter=1000, tolerance=1e-6):
        """Fallback eigenvector centrality using power iteration"""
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

        # ⭐ 返回完整向量,不再聚合
        return np.abs(eigenvector)

    def multilayer_betweenness_tensor(self, sample_ratio=0.1):
        """
        ⭐ 修改版: 返回完整的supra维度向量,不聚合
        Compute multilayer betweenness centrality using tensor methods
        """
        total_nodes = self.max_nodes * self.num_layers
        betweenness = np.zeros(total_nodes)

        # Sample pairs of nodes for efficiency
        total_real_nodes = sum(G.number_of_nodes() for G in self.networks)
        sample_size = max(1, int(total_real_nodes * sample_ratio))

        # Generate all possible node pairs across layers (using supra indices)
        all_supra_nodes = []
        for layer_idx, G in enumerate(self.networks):
            for node in range(G.number_of_nodes()):
                supra_idx = layer_idx * self.max_nodes + node
                all_supra_nodes.append(supra_idx)

        # Sample pairs
        if len(all_supra_nodes) > sample_size:
            sampled_pairs = random.sample(list(itertools.combinations(all_supra_nodes, 2)),
                                          min(sample_size, len(list(itertools.combinations(all_supra_nodes, 2)))))
        else:
            sampled_pairs = list(itertools.combinations(all_supra_nodes, 2))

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
                        # Update betweenness for intermediate nodes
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

        # ⭐ 返回完整向量,不再聚合
        return betweenness


# ════════════════ 集成代码1的GMM网络生成器类 ══════════════════

class ThreeLayerHeterogeneousNetwork:
    def __init__(self):
        # 节点规模配置
        self.node_configs = {
            'NH1_同质规模': (100, 100, 100),
            'NH2_递增规模': (50, 100, 200),
            'NH3_递减规模': (200, 100, 50),
            'NH4_中间层大': (50, 200, 50),
            'NH5_两端大': (200, 50, 200)
        }

        # 权重配置
        self.weight_configs = {
            'WH1_同质权重': {
                '第一层': {'min': 1.0, 'max': 100.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 1.0, 'max': 100.0}
            },
            'WH2_递增权重': {
                '第一层': {'min': 0.1, 'max': 10.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 10.0, 'max': 1000.0}
            },
            'WH3_递减权重': {
                '第一层': {'min': 10.0, 'max': 1000.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 0.1, 'max': 10.0}
            },
            'WH4_中间高权重': {
                '第一层': {'min': 0.1, 'max': 10.0},
                '第二层': {'min': 10.0, 'max': 1000.0},
                '第三层': {'min': 0.1, 'max': 10.0}
            },
            'WH5_两端高权重': {
                '第一层': {'min': 10.0, 'max': 1000.0},
                '第二层': {'min': 0.1, 'max': 10.0},
                '第三层': {'min': 10.0, 'max': 1000.0}
            }
        }

        # 网络拓扑参数配置
        self.topology_configs = {
            'TH1_同质拓扑': {
                '第一层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第二层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第三层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4}
            },
            'TH2_递增度分布': {
                '第一层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第二层': {'gamma': 2.5, 'kbar': 8.0, 'T': 0.4},
                '第三层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5}
            },
            'TH3_递减度分布': {
                '第一层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5},
                '第二层': {'gamma': 2.5, 'kbar': 8.0, 'T': 0.4},
                '第三层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3}
            },
            'TH4_中间层高度': {
                '第一层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第二层': {'gamma': 2.0, 'kbar': 15.0, 'T': 0.6},
                '第三层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3}
            },
            'TH5_两端高度': {
                '第一层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5},
                '第二层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第三层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5}
            }
        }

    def calculate_kmin(self, kbar, gamma):
        return (kbar * (gamma - 2.0) / (gamma - 1))

    def calculate_c(self, kbar, T, gamma):
        return (kbar * np.sin(T * np.pi) / (2.0 * T) * np.power(((gamma - 2.0) / (gamma - 1.0)), 2.0))

    def calculate_r(self, N, C):
        return (2.0 * np.log(N / C))

    def sample_kappa(self, N, kmin, gamma):
        kappa = []
        for i in range(N):
            kappa.append(kmin * np.power(1.0 - np.random.random(), 1.0 / (1.0 - gamma)))
        return np.array(kappa)

    def sample_theta(self, N):
        theta = []
        for i in range(N):
            theta.append(2.0 * np.pi * np.random.random())
        return np.array(theta)

    def create_layer_network(self, kappa, theta, T, kbar):
        N = len(kappa)
        twoPI = 2 * np.pi
        links = []
        invT = 1.0 / T

        for i in range(N - 1):
            for j in range(i + 1, N):
                dTheta = N / (twoPI) * np.abs(np.pi - np.abs(np.pi - np.abs(theta[i] - theta[j])))
                mu = np.sin(T * np.pi) / (twoPI * T * kbar)
                r = dTheta / (mu * kappa[i] * kappa[j])
                if np.random.random() < (1.0 / (1.0 + np.power(r, invT))):
                    links.append((i, j))

        return links

    def generate_power_law_weights(self, edges, min_weight, max_weight, alpha=2.0):
        weights = {}
        for edge in edges:
            u = np.random.random()
            weight = min_weight * np.power(max_weight / min_weight, u)
            weights[edge] = weight
            weights[(edge[1], edge[0])] = weight
        return weights

    def create_three_layer_network(self, node_config_name, weight_config_name, topology_config_name):
        nodes = self.node_configs[node_config_name]
        weight_config = self.weight_configs[weight_config_name]
        topology_config = self.topology_configs[topology_config_name]

        N1, N2, N3 = nodes
        max_nodes = max(nodes)

        networks = {'layers': [], 'edge_weights': [], 'node_mappings': []}

        layer_names = ['第一层', '第二层', '第三层']
        layer_nodes = [N1, N2, N3]

        for layer_idx, (layer_name, N) in enumerate(zip(layer_names, layer_nodes)):
            topo_params = topology_config[layer_name]
            gamma = topo_params['gamma']
            kbar = topo_params['kbar']
            T = topo_params['T']

            kmin = self.calculate_kmin(kbar, gamma)
            C = self.calculate_c(kbar, T, gamma)
            R = self.calculate_r(N, C)

            kappa = self.sample_kappa(N, kmin, gamma)
            theta = self.sample_theta(N)

            links = self.create_layer_network(kappa, theta, T, kbar)

            G = nx.Graph()
            G.add_nodes_from(range(N))
            G.add_edges_from(links)

            weight_params = weight_config[layer_name]
            edge_weights = self.generate_power_law_weights(
                links, weight_params['min'], weight_params['max']
            )

            for edge, weight in edge_weights.items():
                if G.has_edge(edge[0], edge[1]):
                    G.edges[edge[0], edge[1]]['weight'] = weight

            networks['layers'].append(G)
            networks['edge_weights'].append(edge_weights)

            node_mapping = {i: i + layer_idx * max_nodes for i in range(N)}
            networks['node_mappings'].append(node_mapping)

        return networks


# ════════════════ 异质性模式定义 ══════════════════

layer_names = ['第一层', '第二层', '第三层']

node_heterogeneity_patterns = {
    'NH1_同质规模': 'NH1_同质规模',
    'NH2_递增规模': 'NH2_递增规模',
    'NH3_递减规模': 'NH3_递减规模',
    'NH4_中间层大': 'NH4_中间层大',
    'NH5_两端大': 'NH5_两端大'
}

weight_heterogeneity_patterns = {
    'WH1_同质权重': 'WH1_同质权重',
    'WH2_递增权重': 'WH2_递增权重',
    'WH3_递减权重': 'WH3_递减权重',
    'WH4_中间高权重': 'WH4_中间高权重',
    'WH5_两端高权重': 'WH5_两端高权重'
}

degree_heterogeneity_patterns = {
    'DH1_同质拓扑': 'TH1_同质拓扑',
    'DH2_递增异质性': 'TH2_递增度分布',
    'DH3_递减异质性': 'TH3_递减度分布',
    'DH4_中间高异质性': 'TH4_中间层高度',
    'DH5_两端高异质性': 'TH5_两端高度'
}

# ════════════════ 实验参数 ══════════════════
directed_opts = [True]
omega_list = [0.2, 0.4, 0.6, 0.8, 1.0]
FIXED_ALPHA = 0.01

# 批次处理参数
n_repeats_per_batch = 4
total_repeats = 100
total_batches = total_repeats // n_repeats_per_batch

# 并行处理参数
NUM_PROCESSES = max(1, mp.cpu_count() - 3)
BATCH_SIZE = 2

# 【关键修改】每次移除1个节点
SINGLE_NODE_REMOVAL = True

# 输出路径配置
OUTPUT_BASE_PATH = 'D:/traderank/钴产业链/gmm_attack_results_tensor_three_layer_3N/'


# ════════════════ 工具函数 ══════════════════

def generate_complete_125_combinations():
    """生成完整的125种组合(5×5×5)"""

    nh_patterns = list(node_heterogeneity_patterns.keys())
    wh_patterns = list(weight_heterogeneity_patterns.keys())
    dh_patterns = list(degree_heterogeneity_patterns.keys())

    assert len(nh_patterns) == 5
    assert len(wh_patterns) == 5
    assert len(dh_patterns) == 5

    combinations = []

    for nh, wh, dh in itertools.product(nh_patterns, wh_patterns, dh_patterns):
        is_nh_homo = (nh == 'NH1_同质规模')
        is_wh_homo = (wh == 'WH1_同质权重')
        is_dh_homo = (dh == 'DH1_同质拓扑')

        hetero_count = sum([not is_nh_homo, not is_wh_homo, not is_dh_homo])

        if hetero_count == 0:
            experiment_type, active_heterogeneity = '全同质基线', 'All_Homogeneous'
        elif hetero_count == 1:
            if not is_nh_homo:
                experiment_type, active_heterogeneity = '单独异质性', 'Node'
            elif not is_wh_homo:
                experiment_type, active_heterogeneity = '单独异质性', 'Weight'
            else:
                experiment_type, active_heterogeneity = '单独异质性', 'Degree'
        elif hetero_count == 2:
            if is_nh_homo:
                experiment_type, active_heterogeneity = '两两组合', 'Weight+Degree'
            elif is_wh_homo:
                experiment_type, active_heterogeneity = '两两组合', 'Node+Degree'
            else:
                experiment_type, active_heterogeneity = '两两组合', 'Node+Weight'
        elif hetero_count == 3:
            experiment_type, active_heterogeneity = '三重组合', 'Node+Weight+Degree'
        else:
            experiment_type, active_heterogeneity = '未知', 'Unknown'

        combinations.append({
            'experiment_type': experiment_type,
            'active_heterogeneity': active_heterogeneity,
            'nh_pattern': nh,
            'wh_pattern': wh,
            'dh_pattern': dh
        })

    assert len(combinations) == 125
    logger.info(f"[SUCCESS] 成功生成125种异质性组合")
    return combinations


def normalize(s: pd.Series):
    return (s - s.min()) / (s.max() - s.min()) if s.max() != s.min() else s * 0


def generate_multilayer_network_gmm_optimized(combination, seed=None):
    """使用GMM生成器的优化版多层网络生成"""

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    generator = ThreeLayerHeterogeneousNetwork()

    nh_pattern = node_heterogeneity_patterns[combination['nh_pattern']]
    wh_pattern = weight_heterogeneity_patterns[combination['wh_pattern']]
    dh_pattern = degree_heterogeneity_patterns[combination['dh_pattern']]

    try:
        network_data = generator.create_three_layer_network(nh_pattern, wh_pattern, dh_pattern)
        layers = network_data['layers']

        nets = {}
        N_list = []

        for i, layer_name in enumerate(layer_names):
            if i < len(layers):
                G_undirected = layers[i]
                N_list.append(G_undirected.number_of_nodes())

                G = nx.DiGraph()
                G.add_nodes_from(G_undirected.nodes())

                for u, v, data in G_undirected.edges(data=True):
                    weight = data.get('weight', 1.0)
                    G.add_edge(u, v, weight=weight)
                    G.add_edge(v, u, weight=weight)

                nets[layer_name] = G
            else:
                G = nx.DiGraph()
                G.add_nodes_from(range(10))
                nets[layer_name] = G
                N_list.append(10)

        return nets, N_list

    except Exception as e:
        logger.error(f"GMM网络生成失败: {e}")
        nets = {}
        N_list = [50, 50, 50]

        for i, layer_name in enumerate(layer_names):
            G = nx.DiGraph()
            n_nodes = N_list[i]
            G.add_nodes_from(range(n_nodes))

            for _ in range(n_nodes * 2):
                u, v = random.sample(range(n_nodes), 2)
                G.add_edge(u, v, weight=random.uniform(0.1, 100.0))

            nets[layer_name] = G

        return nets, N_list


# ⭐⭐⭐ 新增: 合并多层网络为单层网络 (来自代码2)
def merge_multilayer_networks(layers_dict):
    """合并多层网络为单层网络"""
    try:
        all_nodes = set()
        for G in layers_dict.values():
            all_nodes.update(G.nodes())

        merged_graph = nx.DiGraph()
        merged_graph.add_nodes_from(all_nodes)

        edge_weights = {}
        for G in layers_dict.values():
            for u, v, data in G.edges(data=True):
                edge = (u, v)
                weight = data.get('weight', 1.0)
                edge_weights[edge] = edge_weights.get(edge, 0) + weight

        for (u, v), total_weight in edge_weights.items():
            merged_graph.add_edge(u, v, weight=total_weight)

        return merged_graph

    except Exception as e:
        logger.error(f"网络合并失败: {e}")
        return nx.DiGraph()


# ⭐⭐⭐ 新增: 计算合并网络的最大连通分量大小 (来自代码2)
def get_merged_network_component_size(merged_graph):
    """计算最大连通分量大小"""
    try:
        if len(merged_graph.nodes()) == 0:
            return 0
        undirected_graph = merged_graph.to_undirected()
        connected_components = list(nx.connected_components(undirected_graph))
        return max(len(c) for c in connected_components) if connected_components else 0
    except:
        return 0


def compute_three_layer_centralities(layers_dict, omega_val):
    """
    ⭐⭐⭐ 修改版: 计算三层网络的张量中心性指标
    返回完整的3N维向量和映射信息,用于直接排序
    """
    try:
        # 获取所有节点
        all_nodes = set()
        for G in layers_dict.values():
            all_nodes.update(G.nodes())
        all_nodes = sorted(list(all_nodes))

        if not all_nodes:
            return {}

        # 创建节点映射
        node_mapping = {original_id: new_id for new_id, original_id in enumerate(all_nodes)}
        reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

        # 转换为NetworkX图列表并重新映射节点ID (三层)
        networks = []
        layer_node_mappings = {}  # 保存每层的节点映射信息

        for layer_idx, layer_name in enumerate(layer_names):
            if layer_name in layers_dict:
                G = layers_dict[layer_name]
                # 获取该层的节点列表
                layer_nodes = sorted(list(G.nodes()))
                # 创建该层的映射
                layer_mapping = {node: i for i, node in enumerate(layer_nodes)}
                layer_reverse_mapping = {i: node for i, node in enumerate(layer_nodes)}

                layer_node_mappings[layer_name] = {
                    'mapping': layer_mapping,
                    'reverse_mapping': layer_reverse_mapping,
                    'nodes': layer_nodes,
                    'size': len(layer_nodes)
                }

                # 重新映射节点ID以确保从0开始连续
                G_remapped = nx.relabel_nodes(G.to_undirected(), layer_mapping)
                networks.append(G_remapped)
            else:
                # 创建空图
                G_empty = nx.Graph()
                G_empty.add_nodes_from(range(len(all_nodes)))
                networks.append(G_empty)
                layer_node_mappings[layer_name] = {
                    'mapping': {},
                    'reverse_mapping': {},
                    'nodes': [],
                    'size': 0
                }

        centrality_results = {}

        logger.info("开始计算三层网络张量中心性指标(3N维向量版)...")

        # 创建TensorMultilayerCentrality实例
        tensor_calc = TensorMultilayerCentrality(networks, interlayer_coupling=omega_val)
        max_nodes = tensor_calc.max_nodes
        layer_sizes = tensor_calc.layer_sizes

        # 1. MultilayerPageRank (张量方法) - 返回3N维向量
        try:
            logger.info("  计算 MultilayerPageRank (3N维向量)...")
            pagerank_vector = tensor_calc.multilayer_pagerank_tensor()

            centrality_results['MultilayerPageRank_vector'] = pagerank_vector
            centrality_results['MultilayerPageRank_max_nodes'] = max_nodes
            centrality_results['MultilayerPageRank_layer_sizes'] = layer_sizes
            centrality_results['MultilayerPageRank_node_mappings'] = layer_node_mappings
            # 创建dummy字典用于兼容
            centrality_results['MultilayerPageRank'] = {node: 0.0 for node in all_nodes}
            logger.info("    ✓ MultilayerPageRank计算成功")
        except Exception as e:
            logger.error(f"MultilayerPageRank计算失败: {e}")
            centrality_results['MultilayerPageRank'] = {node: 0.0 for node in all_nodes}

        # 2. MultilayerEigenvector (张量方法) - 返回3N维向量
        try:
            logger.info("  计算 MultilayerEigenvector (3N维向量)...")
            eigenvector_vector = tensor_calc.multilayer_eigenvector_tensor()

            centrality_results['MultilayerEigenvector_vector'] = eigenvector_vector
            centrality_results['MultilayerEigenvector_max_nodes'] = max_nodes
            centrality_results['MultilayerEigenvector_layer_sizes'] = layer_sizes
            centrality_results['MultilayerEigenvector_node_mappings'] = layer_node_mappings
            # 创建dummy字典用于兼容
            centrality_results['MultilayerEigenvector'] = {node: 0.0 for node in all_nodes}
            logger.info("    ✓ MultilayerEigenvector计算成功")
        except Exception as e:
            logger.error(f"MultilayerEigenvector计算失败: {e}")
            centrality_results['MultilayerEigenvector'] = {node: 0.0 for node in all_nodes}

        # 3. MultilayerBetweenness (张量方法) - 返回3N维向量
        try:
            logger.info("  计算 MultilayerBetweenness (3N维向量)...")
            betweenness_vector = tensor_calc.multilayer_betweenness_tensor()

            centrality_results['MultilayerBetweenness_vector'] = betweenness_vector
            centrality_results['MultilayerBetweenness_max_nodes'] = max_nodes
            centrality_results['MultilayerBetweenness_layer_sizes'] = layer_sizes
            centrality_results['MultilayerBetweenness_node_mappings'] = layer_node_mappings
            # 创建dummy字典用于兼容
            centrality_results['MultilayerBetweenness'] = {node: 0.0 for node in all_nodes}
            logger.info("    ✓ MultilayerBetweenness计算成功")
        except Exception as e:
            logger.error(f"MultilayerBetweenness计算失败: {e}")
            centrality_results['MultilayerBetweenness'] = {node: 0.0 for node in all_nodes}

        # 4. CoupledPageRank - 需要特殊处理,拼接各层向量
        try:
            logger.info("  计算 CoupledPageRank (3N维向量)...")
            # 创建多层网络结构 (三层)
            multilayer_net = MultilayerNetwork(len(networks))

            # 添加层
            for layer_idx, G in enumerate(networks):
                adj_matrix = nx.adjacency_matrix(G, weight='weight').toarray()
                multilayer_net.add_layer(layer_idx, adj_matrix, directed=False)

            # 添加层间连接 (简单的身份映射，三层网络的所有层间都连接)
            for i in range(len(networks)):
                for j in range(len(networks)):
                    if i != j:
                        min_nodes = min(networks[i].number_of_nodes(),
                                        networks[j].number_of_nodes())
                        interlayer_matrix = np.zeros((networks[j].number_of_nodes(),
                                                      networks[i].number_of_nodes()))
                        np.fill_diagonal(interlayer_matrix[:min_nodes, :min_nodes], omega_val)
                        multilayer_net.add_interlayer_links(i, j, interlayer_matrix)

            # 计算Coupled PageRank
            coupled_pr = CoupledPageRank(multilayer_net)
            layer_centralities = coupled_pr.compute_centrality()

            # ⭐ 将各层中心性拼接成3N维向量
            coupled_vector = []
            for layer_idx in range(len(networks)):
                if layer_idx in layer_centralities:
                    layer_vec = layer_centralities[layer_idx]
                    # 填充到max_nodes长度
                    padded_vec = np.zeros(max_nodes)
                    padded_vec[:len(layer_vec)] = layer_vec
                    coupled_vector.extend(padded_vec.tolist())
                else:
                    coupled_vector.extend([0.0] * max_nodes)

            coupled_vector = np.array(coupled_vector)

            centrality_results['CoupledPageRank_vector'] = coupled_vector
            centrality_results['CoupledPageRank_max_nodes'] = max_nodes
            centrality_results['CoupledPageRank_layer_sizes'] = layer_sizes
            centrality_results['CoupledPageRank_node_mappings'] = layer_node_mappings
            # 创建dummy字典用于兼容
            centrality_results['CoupledPageRank'] = {node: 0.0 for node in all_nodes}
            logger.info("    ✓ CoupledPageRank计算成功")
        except Exception as e:
            logger.error(f"CoupledPageRank计算失败: {e}")
            centrality_results['CoupledPageRank'] = {node: 0.0 for node in all_nodes}

        return centrality_results

    except Exception as e:
        logger.error(f"中心性计算失败: {e}")
        return {}


def create_tensor_attack_order_from_vector(centrality_results, metric):
    """
    ⭐ 从3N维张量中心性向量直接创建攻击顺序

    Parameters:
    -----------
    centrality_results : dict
        包含{metric}_vector等信息的字典
    metric : str
        中心性指标名称

    Returns:
    --------
    attack_order : list
        按中心性值降序排列的节点列表
    """
    try:
        vector_key = f'{metric}_vector'
        max_nodes_key = f'{metric}_max_nodes'
        layer_sizes_key = f'{metric}_layer_sizes'
        node_mappings_key = f'{metric}_node_mappings'

        if vector_key not in centrality_results:
            logger.warning(f"  未找到{vector_key},跳过")
            return []

        centrality_vector = centrality_results[vector_key]
        max_nodes = centrality_results[max_nodes_key]
        layer_sizes = centrality_results[layer_sizes_key]
        node_mappings = centrality_results[node_mappings_key]

        # 创建(位置索引, 中心性值, 原始节点ID, 层名)的列表
        position_data = []

        for layer_idx, layer_name in enumerate(layer_names):
            if layer_name in node_mappings:
                layer_info = node_mappings[layer_name]
                reverse_mapping = layer_info['reverse_mapping']
                layer_size = layer_info['size']

                start_idx = layer_idx * max_nodes

                for j in range(layer_size):
                    if j in reverse_mapping:
                        original_node = reverse_mapping[j]
                        supra_idx = start_idx + j

                        if supra_idx < len(centrality_vector):
                            centrality_value = float(centrality_vector[supra_idx])
                        else:
                            centrality_value = 0.0

                        position_data.append({
                            'position': supra_idx,
                            'centrality': centrality_value,
                            'node_id': original_node,
                            'layer': layer_name
                        })

        # 按中心性值降序排序
        position_data.sort(key=lambda x: (-x['centrality'], x['position']))

        # 提取排序后的节点序列(去重)
        attack_order = []
        seen_nodes = set()

        for data in position_data:
            node_id = data['node_id']
            if node_id not in seen_nodes:
                attack_order.append(node_id)
                seen_nodes.add(node_id)

        logger.info(f"    从3N维向量生成{metric}攻击序列: {len(attack_order)}个唯一节点")

        return attack_order

    except Exception as e:
        logger.error(f"从{metric}向量创建攻击序列失败: {e}")
        return []


def single_node_attack(layers_dict, centrality_results):
    """
    ⭐⭐⭐ 修改版: 单节点逐步攻击分析
    - 4个张量中心性方法使用3N维向量直接排序
    - LMCC使用合并网络连通分量计算
    """

    attack_results = {}
    centrality_metrics = ['MultilayerPageRank', 'MultilayerEigenvector', 'MultilayerBetweenness', 'CoupledPageRank']

    # ⭐ 使用合并网络计算节点成本
    merged_graph = merge_multilayer_networks(layers_dict)
    node_costs = {node: merged_graph.degree(node) for node in merged_graph.nodes()}
    total_cost = sum(node_costs.values())

    for metric in centrality_metrics:
        try:
            if metric not in centrality_results or not centrality_results[metric]:
                continue

            # ⭐⭐⭐ 【关键】使用3N维向量直接排序
            vector_key = f'{metric}_vector'
            if vector_key in centrality_results:
                logger.info(f"  使用3N维向量直接排序{metric}攻击序列")
                attack_order = create_tensor_attack_order_from_vector(centrality_results, metric)

                if not attack_order:
                    logger.warning(f"  {metric}攻击序列为空,跳过")
                    continue
            else:
                # 回退方案:按字典排序
                attack_order = sorted(centrality_results[metric].items(),
                                      key=lambda x: (-x[1], x[0]))
                attack_order = [node for node, _ in attack_order]

            current_layers = {name: G.copy() for name, G in layers_dict.items()}

            # ⭐⭐⭐ 使用合并网络计算初始LMCC
            initial_lmcc = get_merged_network_component_size(merge_multilayer_networks(current_layers))

            if initial_lmcc == 0:
                initial_lmcc = 1

            lmcc_evolution = []
            cost_evolution = []
            cumulative_cost = 0.0

            # 记录初始状态
            lmcc_evolution.append(1.0)
            cost_evolution.append(0.0)

            # 【关键】每次移除1个节点
            for node_to_remove in attack_order:
                # 累积成本
                cumulative_cost += node_costs.get(node_to_remove, 0)

                # 从各层移除节点
                for layer_name in current_layers:
                    if current_layers[layer_name].has_node(node_to_remove):
                        current_layers[layer_name].remove_node(node_to_remove)

                # ⭐⭐⭐ 使用合并网络计算当前LMCC
                current_merged = merge_multilayer_networks(current_layers)
                current_lmcc = get_merged_network_component_size(current_merged)
                lmcc_evolution.append(current_lmcc / initial_lmcc)
                cost_evolution.append(cumulative_cost / total_cost if total_cost > 0 else 0)

            # 计算AUDC
            audc = np.trapz(lmcc_evolution, cost_evolution) if len(lmcc_evolution) > 1 else 0.0

            attack_results[metric] = {
                'lmcc_evolution': lmcc_evolution,
                'cost_evolution': cost_evolution,
                'audc': audc
            }

        except Exception as e:
            logger.warning(f"攻击分析失败 {metric}: {e}")

    return attack_results


def save_attack_results_for_plotting(combination, rep, omega_val, attack_results, output_path):
    """保存攻击结果为绘图格式,参考代码3的输出格式"""
    import os

    combo_name = f"{combination['nh_pattern']}_{combination['wh_pattern']}_{combination['dh_pattern']}"
    result_dir = f"{output_path}{combo_name}_rep{rep}/"
    os.makedirs(result_dir, exist_ok=True)

    for metric, data in attack_results.items():
        # 保存cost文件
        cost_file = f"{result_dir}cost_{metric}_omega{omega_val:.1f}.txt"
        with open(cost_file, 'w') as f:
            for cost in data['cost_evolution']:
                f.write(f"{cost:.10f}\n")

        # 保存MaxCCList文件
        lmcc_file = f"{result_dir}MaxCCList_{metric}_omega{omega_val:.1f}.txt"
        with open(lmcc_file, 'w') as f:
            for lmcc in data['lmcc_evolution']:
                f.write(f"{lmcc:.10f}\n")


def extract_heterogeneity_params(combination):
    """提取异质性参数用于记录"""
    generator = ThreeLayerHeterogeneousNetwork()

    nh_pattern = node_heterogeneity_patterns[combination['nh_pattern']]
    N_list = generator.node_configs[nh_pattern]

    wh_pattern = weight_heterogeneity_patterns[combination['wh_pattern']]
    wh_config = generator.weight_configs[wh_pattern]

    dh_pattern = degree_heterogeneity_patterns[combination['dh_pattern']]
    dh_config = generator.topology_configs[dh_pattern]

    weight_summary = {}
    for layer in layer_names:
        config = wh_config[layer]
        weight_summary[f'{layer}_权重范围'] = f"[{config['min']}-{config['max']}]"

    topo_summary = {}
    for layer in layer_names:
        config = dh_config[layer]
        topo_summary[f'{layer}_gamma值'] = config['gamma']
        topo_summary[f'{layer}_kbar值'] = config['kbar']
        topo_summary[f'{layer}_T值'] = config['T']

    return {
        '节点数配置': str(N_list),
        **weight_summary,
        **topo_summary
    }


# ════════════════ 主实验函数 ══════════════════

def process_single_experiment_single_node(args):
    """单节点移除版实验处理函数"""
    combination, rep, directed, process_id = args

    base_seed = 42 + process_id * 1000 + rep
    random.seed(base_seed)
    np.random.seed(base_seed)

    records = []
    errors = []

    try:
        hetero_params = extract_heterogeneity_params(combination)

        # 1. 网络生成阶段
        try:
            nets, N_list = generate_multilayer_network_gmm_optimized(combination, base_seed)
        except Exception as e:
            error_msg = f"GMM网络生成失败: {e}"
            errors.append(error_msg)
            return []

        # 2. 中心性计算和攻击分析(单节点移除)
        try:
            for omega in omega_list:
                try:
                    # 计算张量中心性(三层网络) - 返回3N维向量
                    centrality_results = compute_three_layer_centralities(nets, omega)

                    # 执行单节点攻击分析 - 使用3N维向量排序和合并网络LMCC
                    attack_results = single_node_attack(nets, centrality_results)

                    # 保存绘图数据
                    save_attack_results_for_plotting(
                        combination, rep, omega, attack_results, OUTPUT_BASE_PATH
                    )

                    # 记录统计结果
                    for metric, attack_data in attack_results.items():
                        try:
                            records.append({
                                'repeat': rep,
                                '组合类型': combination['experiment_type'],
                                '活跃异质性': combination['active_heterogeneity'],
                                'nh_pattern': combination['nh_pattern'],
                                'wh_pattern': combination['wh_pattern'],
                                'dh_pattern': combination['dh_pattern'],
                                **hetero_params,
                                '是否有向': directed,
                                '中心性指标': metric,
                                'omega': omega,
                                'removal_mode': 'single_node_3N_vector',
                                'AUDC': attack_data['audc'],
                                'initial_lmcc': attack_data['lmcc_evolution'][0] if attack_data[
                                    'lmcc_evolution'] else 0.0,
                                'final_lmcc': attack_data['lmcc_evolution'][-1] if attack_data[
                                    'lmcc_evolution'] else 0.0,
                                'lmcc_decline_rate': (attack_data['lmcc_evolution'][0] - attack_data['lmcc_evolution'][
                                    -1]) if len(attack_data['lmcc_evolution']) >= 2 else 0.0,
                                'total_steps': len(attack_data['lmcc_evolution']) - 1,
                            })

                        except Exception as e:
                            error_msg = f"记录生成失败 {metric}: {e}"
                            errors.append(error_msg)

                except Exception as e:
                    error_msg = f"中心性/攻击分析失败 omega={omega}: {e}"
                    errors.append(error_msg)

        except Exception as e:
            error_msg = f"多层分析整体失败: {e}"
            errors.append(error_msg)

        del nets
        gc.collect()

        return records

    except Exception as e:
        error_msg = f"实验处理意外失败: {e}"
        logger.error(
            f"组合{combination['nh_pattern']}_{combination['wh_pattern']}_{combination['dh_pattern']}: {error_msg}\n{traceback.format_exc()}")
        return []


# ════════════════ 批次管理 ══════════════════

class BatchManager:
    """批次实验管理器"""

    def __init__(self, base_path='D:/traderank/钴产业链/', total_batches=1):
        self.base_path = Path(base_path)
        self.total_batches = total_batches
        self.batch_results_dir = self.base_path / 'batch_results_tensor_three_layer_3N'
        self.batch_results_dir.mkdir(parents=True, exist_ok=True)

        self.cleanup_previous_batches()

    def cleanup_previous_batches(self):
        pattern = str(self.batch_results_dir / 'batch_*.xlsx')
        old_files = glob.glob(pattern)
        pattern_csv = str(self.batch_results_dir / 'batch_*.csv')
        old_files.extend(glob.glob(pattern_csv))

        for file in old_files:
            try:
                os.remove(file)
                logger.info(f"清理旧批次文件: {file}")
            except Exception as e:
                logger.warning(f"无法删除文件 {file}: {e}")

    def save_batch_results(self, batch_num, records):
        if len(records) == 0:
            logger.warning(f"批次 {batch_num} 没有记录可保存")
            return None

        df_batch = pd.DataFrame(records)
        batch_filename = self.batch_results_dir / f'batch_{batch_num:02d}_tensor_three_layer_3N.xlsx'

        try:
            if len(df_batch) > 1048576:
                batch_filename = batch_filename.with_suffix('.csv')
                df_batch.to_csv(batch_filename, index=False, encoding='utf-8-sig')
            else:
                df_batch.to_excel(batch_filename, index=False)

            logger.info(f"[SUCCESS] 批次 {batch_num} 结果已保存: {batch_filename}")
            return batch_filename

        except Exception as e:
            logger.error(f"批次 {batch_num} 保存失败: {e}")
            return None

    def get_batch_files(self):
        xlsx_files = list(self.batch_results_dir.glob('batch_*_tensor_three_layer_3N.xlsx'))
        csv_files = list(self.batch_results_dir.glob('batch_*_tensor_three_layer_3N.csv'))
        return sorted(xlsx_files + csv_files)

    def merge_all_batches(self):
        batch_files = self.get_batch_files()

        if len(batch_files) == 0:
            logger.error("没有找到批次结果文件")
            return None

        logger.info(f"开始合并 {len(batch_files)} 个批次文件...")

        all_data = []

        for i, file_path in enumerate(batch_files):
            try:
                logger.info(f"加载批次文件 {i + 1}/{len(batch_files)}: {file_path.name}")

                if file_path.suffix == '.csv':
                    df_batch = pd.read_csv(file_path)
                else:
                    df_batch = pd.read_excel(file_path)

                all_data.append(df_batch)

            except Exception as e:
                logger.error(f"加载批次文件失败 {file_path}: {e}")
                continue

        if not all_data:
            return None

        df_combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"[SUCCESS] 数据合并完成: {len(df_combined):,} 条记录")

        return df_combined


def run_batch_systematic_experiments(batch_num, start_repeat, end_repeat):
    """运行单个批次的系统性异质性组合实验"""

    all_combinations = generate_complete_125_combinations()

    tasks = []
    task_id = 0

    for combo_idx, combination in enumerate(all_combinations):
        for rep in range(start_repeat, end_repeat):
            for directed in directed_opts:
                tasks.append((combination, rep, directed, task_id))
                task_id += 1

    logger.info(f"启动批次 {batch_num} 实验 (重复 {start_repeat}-{end_repeat - 1})")
    logger.info(f"异质性组合: {len(all_combinations)} 种")
    logger.info(f"并行任务: {len(tasks)} 个")

    all_records = []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=NUM_PROCESSES) as executor:
        future_to_task = {}

        for i in range(0, len(tasks), BATCH_SIZE):
            batch_tasks = tasks[i:i + BATCH_SIZE]
            for task in batch_tasks:
                future = executor.submit(process_single_experiment_single_node, task)
                future_to_task[future] = task

        with tqdm(total=len(tasks), desc=f"批次{batch_num}", unit="task") as pbar:
            for future in as_completed(future_to_task):
                try:
                    records = future.result(timeout=300)
                    all_records.extend(records)
                    pbar.update(1)
                except Exception as e:
                    pbar.update(1)
                    logger.error(f"任务失败: {e}")

    batch_time = time.time() - start_time
    logger.info(f"批次 {batch_num} 完成! 用时: {batch_time:.1f}s")

    gc.collect()
    return all_records


def main_gmm_tensor_three_layer_experiments():
    """主函数:运行GMM网络三层张量中心性单节点攻击分析批次实验"""

    logger.info("启动GMM网络三层张量中心性单节点攻击分析实验 (3N维向量版)")
    logger.info(f"网络生成策略: GMM网络生成器(三层)")
    logger.info(f"攻击分析策略: 每次移除1个节点")
    logger.info(f"⭐ 排序策略: 4个张量中心性方法采用3N维向量直接排序,不取平均")
    logger.info(f"⭐ LMCC策略: 使用合并网络连通分量计算")
    logger.info(f"中心性指标: MultilayerPageRank, MultilayerEigenvector, MultilayerBetweenness, CoupledPageRank")
    logger.info(f"固定alpha值: {FIXED_ALPHA}")
    logger.info(f"总重复次数: {total_repeats}")
    logger.info(f"总批次数: {total_batches}")

    batch_manager = BatchManager()

    overall_start_time = time.time()
    successful_batches = 0

    for batch_num in range(1, total_batches + 1):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"开始批次 {batch_num}/{total_batches}")
        logger.info(f"{'=' * 60}")

        start_repeat = (batch_num - 1) * n_repeats_per_batch
        end_repeat = batch_num * n_repeats_per_batch

        try:
            records = run_batch_systematic_experiments(batch_num, start_repeat, end_repeat)

            if records:
                batch_file = batch_manager.save_batch_results(batch_num, records)
                if batch_file:
                    successful_batches += 1

            del records
            gc.collect()

        except Exception as e:
            logger.error(f"批次 {batch_num} 运行失败: {e}")
            continue

    total_time = time.time() - overall_start_time

    logger.info(f"\n{'=' * 60}")
    logger.info(f"所有批次实验完成!")
    logger.info(f"总用时: {total_time / 60:.1f} 分钟")
    logger.info(f"成功批次: {successful_batches}/{total_batches}")

    # 合并结果
    df_combined = batch_manager.merge_all_batches()

    if df_combined is not None:
        try:
            final_filename = 'D:/traderank/钴产业链/gmm_attack_tensor_three_layer_3N_complete.xlsx'
            if len(df_combined) > 1048576:
                final_filename = final_filename.replace('.xlsx', '.csv')
                df_combined.to_csv(final_filename, index=False, encoding='utf-8-sig')
            else:
                df_combined.to_excel(final_filename, index=False)

            logger.info(f"[SUCCESS] 最终结果已保存: {final_filename}")

            # 统计报告
            logger.info(f"\n最终统计报告:")
            logger.info(f"  • 总记录数: {len(df_combined):,}")
            logger.info(f"  • 总用时: {total_time / 60:.1f} 分钟")

            centrality_performance = df_combined.groupby('中心性指标')['AUDC'].agg(['mean', 'std']).round(6)
            logger.info(f"\n各中心性指标攻击效果:")
            for metric in centrality_performance.index:
                mean_audc = centrality_performance.loc[metric, 'mean']
                std_audc = centrality_performance.loc[metric, 'std']
                logger.info(f"  • {metric}: {mean_audc:.6f} ± {std_audc:.6f}")

        except Exception as e:
            logger.error(f"最终结果保存失败: {e}")

    return df_combined


if __name__ == "__main__":
    logger.info("启动GMM网络三层张量中心性单节点攻击分析实验 (3N维向量版)")
    logger.info("主要特点:")
    logger.info("  1. 固定alpha=0.01")
    logger.info("  2. 每次移除1个节点")
    logger.info("  3. 基于节点度数计算累积成本")
    logger.info("  4. 输出cost和MaxCCList文件用于绘图")
    logger.info("  5. 使用GMM网络生成器(三层)")
    logger.info("  6. 使用张量方法中心性指标: MultilayerPageRank, MultilayerEigenvector, MultilayerBetweenness, CoupledPageRank")
    logger.info("  7. ⭐ 4个张量中心性方法采用3N维向量直接排序,不取平均 (类似DomiRank)")
    logger.info("  8. ⭐ LMCC计算采用合并网络连通分量方法 (类似代码2)")
    logger.info("  9. 移除了DomiRank相关代码")

    start_time = time.time()

    try:
        result = main_gmm_tensor_three_layer_experiments()

        if result is not None:
            logger.info("[COMPLETE] 实验成功完成!")
            total_time = time.time() - start_time
            logger.info(f"程序总运行时间: {total_time / 3600:.1f} 小时")

    except Exception as e:
        logger.error(f"程序异常: {e}")
        logger.error(traceback.format_exc())
    finally:
        logger.info("程序结束")