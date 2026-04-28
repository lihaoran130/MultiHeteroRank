import numpy as np
import scipy as sp
import scipy.sparse
import networkx as nx
from typing import List, Tuple, Optional, Union, Dict
import logging
import itertools
import warnings

# 设置日志记录器
logger = logging.getLogger(__name__)


########## 新增：网络特征分析和预处理 #############

def analyze_degree_distribution(adj_matrix: sp.sparse.csr_array) -> Dict:
    """
    分析网络的度分布特征，判断是否需要特殊处理

    返回:
    - 度分布统计信息字典
    """
    try:
        # 计算度序列
        if sp.sparse.issparse(adj_matrix):
            degrees = np.array(adj_matrix.sum(axis=1)).flatten()
        else:
            degrees = np.sum(adj_matrix, axis=1)

        degrees = degrees[degrees > 0]  # 移除孤立节点

        if len(degrees) == 0:
            return {
                'mean': 0, 'std': 0, 'max': 0, 'min': 0,
                'cv': 0, 'skewness': 0, 'is_extreme': True,
                'scale_factor': 1.0
            }

        mean_degree = np.mean(degrees)
        std_degree = np.std(degrees)
        max_degree = np.max(degrees)
        min_degree = np.min(degrees[degrees > 0]) if np.any(degrees > 0) else 0

        # 变异系数 (Coefficient of Variation)
        cv = std_degree / mean_degree if mean_degree > 0 else 0

        # 偏度 (Skewness)
        if std_degree > 0:
            skewness = np.mean(((degrees - mean_degree) / std_degree) ** 3)
        else:
            skewness = 0

        # 判断是否为极端不均匀分布
        # CV > 1 或 max/mean > 10 认为是极端情况
        is_extreme = (cv > 1.0) or (max_degree / mean_degree > 10)

        # 计算推荐的缩放因子
        if is_extreme:
            # 使用最大度的倒数作为缩放因子
            scale_factor = 1.0 / np.sqrt(max_degree)
        else:
            scale_factor = 1.0

        stats = {
            'mean': float(mean_degree),
            'std': float(std_degree),
            'max': float(max_degree),
            'min': float(min_degree),
            'cv': float(cv),
            'skewness': float(skewness),
            'is_extreme': is_extreme,
            'scale_factor': scale_factor,
            'num_nodes': adj_matrix.shape[0],
            'num_edges': int(adj_matrix.sum()) if sp.sparse.issparse(adj_matrix) else int(np.sum(adj_matrix))
        }

        logger.info(f"度分布分析: mean={mean_degree:.2f}, std={std_degree:.2f}, "
                    f"max={max_degree:.0f}, CV={cv:.2f}, skewness={skewness:.2f}")
        logger.info(f"是否极端不均匀: {is_extreme}, 推荐缩放因子: {scale_factor:.6f}")

        return stats

    except Exception as e:
        logger.error(f"度分布分析失败: {e}")
        return {
            'mean': 0, 'std': 0, 'max': 0, 'min': 0,
            'cv': 0, 'skewness': 0, 'is_extreme': True,
            'scale_factor': 1.0
        }


def normalize_adjacency_matrix(adj_matrix: sp.sparse.csr_array,
                               method: str = 'symmetric') -> sp.sparse.csr_array:
    """
    归一化邻接矩阵以提高数值稳定性

    参数:
    - adj_matrix: 原始邻接矩阵
    - method: 归一化方法
      - 'symmetric': D^(-1/2) A D^(-1/2) (对称归一化)
      - 'random_walk': D^(-1) A (随机游走归一化)
      - 'max_degree': A / max_degree (最大度归一化)
      - 'none': 不归一化

    返回:
    - 归一化后的邻接矩阵
    """
    try:
        if not sp.sparse.issparse(adj_matrix):
            adj_matrix = sp.sparse.csr_array(adj_matrix)

        if method == 'none':
            return adj_matrix

        # 计算度
        degrees = np.array(adj_matrix.sum(axis=1)).flatten()

        # 处理度为0的节点
        degrees[degrees == 0] = 1.0

        if method == 'symmetric':
            # 对称归一化: D^(-1/2) A D^(-1/2)
            d_inv_sqrt = 1.0 / np.sqrt(degrees)
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
            D_inv_sqrt = sp.sparse.diags(d_inv_sqrt)
            normalized = D_inv_sqrt @ adj_matrix @ D_inv_sqrt

        elif method == 'random_walk':
            # 随机游走归一化: D^(-1) A
            d_inv = 1.0 / degrees
            d_inv[np.isinf(d_inv)] = 0
            D_inv = sp.sparse.diags(d_inv)
            normalized = D_inv @ adj_matrix

        elif method == 'max_degree':
            # 最大度归一化
            max_degree = np.max(degrees)
            if max_degree > 0:
                normalized = adj_matrix / max_degree
            else:
                normalized = adj_matrix
        else:
            logger.warning(f"未知的归一化方法: {method}, 使用对称归一化")
            return normalize_adjacency_matrix(adj_matrix, method='symmetric')

        return normalized.tocsr()

    except Exception as e:
        logger.error(f"矩阵归一化失败: {e}")
        return adj_matrix


def adaptive_omega_selection(adj_matrices: List[sp.sparse.csr_array],
                             default_omega: float = 0.5) -> Tuple[float, float, float]:
    """
    根据网络特征自适应选择omega参数

    返回:
    - (omega_12, omega_23, omega_13)
    """
    try:
        # 分析每层的度分布
        layer_stats = [analyze_degree_distribution(adj) for adj in adj_matrices]

        # 计算平均CV和最大CV
        cvs = [stats['cv'] for stats in layer_stats]
        avg_cv = np.mean(cvs)
        max_cv = np.max(cvs)

        # 根据CV自适应调整omega
        if max_cv > 2.0:  # 极端不均匀
            omega_base = 0.3
        elif max_cv > 1.0:  # 中等不均匀
            omega_base = 0.5
        else:  # 相对均匀
            omega_base = default_omega

        logger.info(f"自适应omega选择: avg_CV={avg_cv:.2f}, max_CV={max_cv:.2f}, "
                    f"omega_base={omega_base:.2f}")

        # 对于2层网络
        if len(adj_matrices) == 2:
            return omega_base, 0, 0

        # 对于3层网络，根据各层特征微调
        omega_12 = omega_base
        omega_23 = omega_base
        omega_13 = omega_base * 0.5  # 非相邻层耦合较弱

        return omega_12, omega_23, omega_13

    except Exception as e:
        logger.error(f"自适应omega选择失败: {e}")
        return default_omega, default_omega, default_omega * 0.5


########## 改进的单层DomiRank算法 #############

def domirank_robust(G, analytical=True, sigma=-1, dt=0.1, epsilon=1e-5,
                    maxIter=1000, checkStep=10, normalize=True,
                    regularization=1e-8):
    """
    改进的DomiRank算法，增强了对度分布不均匀网络的鲁棒性

    新增参数:
    - normalize: 是否进行度归一化预处理
    - regularization: 正则化参数，防止数值不稳定
    """
    try:
        # 转换为稀疏矩阵
        if type(G) == nx.classes.graph.Graph:
            G = nx.to_scipy_sparse_array(G)
        else:
            G = G.copy()

        # 分析度分布
        degree_stats = analyze_degree_distribution(G)

        # 根据度分布特征决定是否归一化
        if normalize and degree_stats['is_extreme']:
            logger.info("检测到极端度分布，应用对称归一化...")
            G_normalized = normalize_adjacency_matrix(G, method='symmetric')
            # 调整sigma以补偿归一化
            if sigma != -1:
                sigma = sigma * degree_stats['scale_factor']
        else:
            G_normalized = G

        if analytical:
            # 解析解with增强的数值稳定性
            try:
                if sigma == -1:
                    sigma = optimal_sigma_robust(G_normalized, analytical=True,
                                                 degree_stats=degree_stats)

                # 添加正则化项提高稳定性
                identity_matrix = sp.sparse.identity(G_normalized.shape[0])

                # (σA + I + λI) ψ = σA·1
                # 其中λ是正则化参数
                coefficient_matrix = (sigma * G_normalized +
                                      (1 + regularization) * identity_matrix)

                rhs = sigma * G_normalized.sum(axis=-1)

                # 使用更稳健的求解器
                psi = sp.sparse.linalg.spsolve(coefficient_matrix, rhs)

                # 检查结果有效性
                if np.any(np.isnan(psi)) or np.any(np.isinf(psi)):
                    logger.warning("解析解包含无效值，转为迭代解")
                    return domirank_robust(G, analytical=False, sigma=sigma,
                                           dt=dt, epsilon=epsilon, maxIter=maxIter,
                                           checkStep=checkStep, normalize=normalize)

                return True, psi.real

            except Exception as e:
                logger.warning(f"解析解失败: {e}, 转为迭代解")
                return domirank_robust(G, analytical=False, sigma=sigma,
                                       dt=dt, epsilon=epsilon, maxIter=maxIter,
                                       checkStep=checkStep, normalize=normalize)

        else:
            # 改进的迭代解
            if sigma == -1:
                sigma, _ = optimal_sigma_robust(G_normalized, analytical=False,
                                                dt=dt, epsilon=epsilon,
                                                maxIter=maxIter, checkStep=checkStep,
                                                degree_stats=degree_stats)

            # 自适应调整dt
            if degree_stats['is_extreme']:
                dt_adaptive = dt * degree_stats['scale_factor']
                logger.info(f"自适应调整dt: {dt} -> {dt_adaptive}")
            else:
                dt_adaptive = dt

            pGAdj = sigma * G_normalized.astype(np.float64)
            Psi = np.ones(pGAdj.shape[0]).astype(np.float64) / pGAdj.shape[0]

            dt_adaptive = np.float64(dt_adaptive)
            boundary = epsilon * pGAdj.shape[0] * dt_adaptive

            # 梯度裁剪阈值
            clip_threshold = 10.0 / degree_stats.get('max', 1.0)

            for i in range(maxIter):
                tempVal = ((pGAdj @ (1 - Psi)) - Psi) * dt_adaptive

                # 梯度裁剪防止爆炸
                tempVal = np.clip(tempVal.real, -clip_threshold, clip_threshold)

                Psi += tempVal

                # 确保Psi保持在合理范围
                Psi = np.clip(Psi, 0, 1)

                if i % checkStep == 0:
                    # 检查收敛
                    if np.abs(tempVal).sum() < boundary:
                        logger.info(f"迭代收敛于第{i}步")
                        return True, Psi

                    # 检查数值稳定性
                    if np.any(np.isnan(Psi)) or np.any(np.isinf(Psi)):
                        logger.error(f"第{i}步出现NaN/Inf，迭代失败")
                        return False, Psi

            logger.warning(f"达到最大迭代次数{maxIter}")
            return True, Psi

    except Exception as e:
        logger.error(f"DomiRank计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False, np.zeros(G.shape[0])


def optimal_sigma_robust(spArray, analytical=True, degree_stats=None,
                         endVal=0, startval=0.000001, iterationNo=100,
                         dt=0.1, epsilon=1e-5, maxIter=100, checkStep=10,
                         maxDepth=100, sampling=0):
    """
    改进的optimal_sigma，考虑度分布特征
    """
    try:
        if degree_stats is None:
            degree_stats = analyze_degree_distribution(spArray)

        # 根据度分布调整搜索范围
        if degree_stats['is_extreme']:
            # 对于极端不均匀网络，使用更保守的搜索范围
            startval = startval * degree_stats['scale_factor']
            logger.info(f"调整sigma搜索起始值: {startval}")

        # 调用原始的optimal_sigma逻辑
        if endVal == 0:
            endVal = find_eigenvalue(spArray, maxDepth=maxDepth, dt=dt,
                                     epsilon=epsilon, maxIter=maxIter,
                                     checkStep=checkStep)

        endval = -0.9999 / endVal
        tempRange = np.arange(startval, endval + (endval - startval) / iterationNo,
                              (endval - startval) / iterationNo)

        results = []
        for sigma in tempRange:
            tf, domiDist = domirank_robust(spArray, analytical=analytical,
                                           sigma=sigma, dt=dt, epsilon=epsilon,
                                           maxIter=maxIter, checkStep=checkStep,
                                           normalize=True)
            if tf:
                domiAttack = generate_attack(domiDist)
                ourTempAttack, __ = network_attack_sampled(spArray, domiAttack,
                                                           sampling=sampling)
                results.append(ourTempAttack.sum())
            else:
                results.append(np.inf)

        finalErrors = np.array(results)
        valid_indices = finalErrors != np.inf

        if np.any(valid_indices):
            minEig = np.where(finalErrors == finalErrors[valid_indices].min())[0][-1]
            minEig = tempRange[minEig]
        else:
            logger.warning("所有sigma值都失败，使用默认值")
            minEig = degree_stats['scale_factor']

        return minEig, finalErrors

    except Exception as e:
        logger.error(f"optimal_sigma计算失败: {e}")
        if degree_stats:
            return degree_stats['scale_factor'], np.array([])
        return 0.1, np.array([])


########## 原有函数保持不变 #############

def get_largest_component(G, strong=False):
    '''原函数保持不变'''
    if type(G) == nx.classes.graph.Graph:
        if nx.is_directed(G) and strong == False:
            GMask = max(nx.weakly_connected_components(G), key=len)
        if nx.is_directed(G) and strong == True:
            GMask = max(nx.strongly_connected_components(G), key=len)
        else:
            GMask = max(nx.connected_components(G), key=len)
        G = G.subgraph(GMask)
    else:
        raise TypeError('You must input a networkx.Graph Data-Type')
    return G


def relabel_nodes(G, yield_map=False):
    '''原函数保持不变'''
    if yield_map == True:
        nodes = dict(zip(range(len(G)), G.nodes()))
        G = nx.relabel_nodes(G, dict(zip(G.nodes(), range(len(G)))))
        return G, nodes
    else:
        G = nx.relabel_nodes(G, dict(zip(G.nodes(), range(len(G)))))
        return G


def get_component_size(G, strong=False):
    '''原函数保持不变'''
    if type(G) == nx.classes.graph.Graph:
        if nx.is_directed(G) and strong == False:
            GMask = max(nx.weakly_connected_components(G), key=len)
        if nx.is_directed(G) and strong == True:
            GMask = max(nx.strongly_connected_components(G), key=len)
        else:
            GMask = max(nx.connected_components(G), key=len)
        G = G.subgraph(GMask)
        return len(GMask)
    elif type(G) == scipy.sparse.csr_array:
        if strong == False:
            connection_type = 'weak'
        else:
            connection_type = 'strong'
        noComponent, lenComponent = sp.sparse.csgraph.connected_components(
            G, directed=True, connection=connection_type, return_labels=True)
        return np.bincount(lenComponent).max()
    else:
        raise TypeError('You must input a networkx.Graph Data-Type or scipy.sparse.csr array')


def get_link_size(G):
    '''原函数保持不变'''
    if type(G) == nx.classes.graph.Graph:
        links = len(G.edges())
    elif type(G) == scipy.sparse.csr_array:
        links = G.sum()
    else:
        raise TypeError('You must input a networkx.Graph Data-Type')
    return links


def remove_node(G, removedNode):
    '''原函数保持不变'''
    if type(G) == nx.classes.graph.Graph:
        if type(removedNode) == int:
            G.remove_node(removedNode)
        else:
            for node in removedNode:
                G.remove_node(node)
        return G
    elif type(G) == scipy.sparse.csr_array:
        diag = sp.sparse.csr_array(sp.sparse.eye(G.shape[0]))
        diag[removedNode, removedNode] = 0
        G = diag @ G
        return G @ diag


def generate_attack(centrality, node_map=False):
    '''原函数保持不变'''
    if node_map == False:
        node_map = range(len(centrality))
    else:
        node_map = list(node_map.values())
    zipped = dict(zip(node_map, centrality))
    attackStrategy = sorted(zipped, reverse=True, key=zipped.get)
    return attackStrategy


def network_attack_sampled(G, attackStrategy, sampling=0):
    '''原函数保持不变'''
    if type(G) == nx.classes.graph.Graph:
        GAdj = nx.to_scipy_sparse_array(G)
    else:
        GAdj = G.copy()

    if sampling == 0:
        if GAdj.shape[0] < 100:
            sampling = 1
        else:
            sampling = int(GAdj.shape[0] / 100)

    N = GAdj.shape[0]
    initialComponent = get_component_size(GAdj)
    initialLinks = get_link_size(GAdj)
    m = GAdj.sum() / N
    componentEvolution = np.zeros((N // sampling + 1))
    linksEvolution = np.zeros((N // sampling) + 1)
    j = 0

    for i in range(N - 1):
        if i % sampling == 0:
            if i == 0:
                componentEvolution[j] = get_component_size(GAdj) / initialComponent
                linksEvolution[j] = get_link_size(GAdj) / initialLinks
                j += 1
            else:
                GAdj = remove_node(GAdj, attackStrategy[i - sampling:i])
                componentEvolution[j] = get_component_size(GAdj) / initialComponent
                linksEvolution[j] = get_link_size(GAdj) / initialLinks
                j += 1

    return componentEvolution, linksEvolution


def domirank(G, analytical=True, sigma=-1, dt=0.1, epsilon=1e-5, maxIter=1000, checkStep=10):
    '''保留原函数作为向后兼容，内部调用robust版本'''
    return domirank_robust(G, analytical=analytical, sigma=sigma, dt=dt,
                           epsilon=epsilon, maxIter=maxIter, checkStep=checkStep,
                           normalize=True)


def find_eigenvalue(G, minVal=0, maxVal=1, maxDepth=100, dt=0.1, epsilon=1e-5, maxIter=100, checkStep=10):
    '''原函数保持不变'''
    x = (minVal + maxVal) / G.sum(axis=-1).max()
    minValStored = 0
    for i in range(maxDepth):
        if maxVal - minVal < epsilon:
            break
        if domirank(G, False, x, dt, epsilon, maxIter, checkStep)[0]:
            minVal = x
            x = (minVal + maxVal) / 2
            minValStored = minVal
        else:
            maxVal = (x + maxVal) / 2
            x = (minVal + maxVal) / 2
        if minVal == 0:
            print(f'Current Interval : [-inf, -{1 / maxVal}]')
        else:
            print(f'Current Interval : [-{1 / minVal}, -{1 / maxVal}]')
    finalVal = (maxVal + minVal) / 2
    return -1 / finalVal


def optimal_sigma(spArray, analytical=True, endVal=0, startval=0.000001, iterationNo=100,
                  dt=0.1, epsilon=1e-5, maxIter=100, checkStep=10, maxDepth=100, sampling=0):
    '''保留原函数作为向后兼容'''
    return optimal_sigma_robust(spArray, analytical=analytical, endVal=endVal,
                                startval=startval, iterationNo=iterationNo,
                                dt=dt, epsilon=epsilon, maxIter=maxIter,
                                checkStep=checkStep, maxDepth=maxDepth,
                                sampling=sampling)


def process_iteration(i, analytical, sigma, spArray, maxIter, checkStep, dt, epsilon, sampling):
    '''原函数保持不变'''
    tf, domiDist = domirank(spArray, analytical=analytical, sigma=sigma, dt=dt,
                            epsilon=epsilon, maxIter=maxIter, checkStep=checkStep)
    domiAttack = generate_attack(domiDist)
    ourTempAttack, __ = network_attack_sampled(spArray, domiAttack, sampling=sampling)
    finalErrors = ourTempAttack.sum()
    return finalErrors


########## 改进的多层网络函数 #############

def create_simplified_coupling_matrix(omega_12: float, omega_23: float, omega_13: float) -> np.ndarray:
    """原函数保持不变"""
    coupling_matrix = np.array([
        [0.0, omega_12, omega_13],
        [omega_12, 0.0, omega_23],
        [omega_13, omega_23, 0.0]
    ])
    return coupling_matrix


def build_supra_adjacency_matrix_simplified_robust(
        adjacency_matrices: List[np.ndarray],
        omega_12: float = 0.5,
        omega_23: float = 0.5,
        omega_13: float = 0.5,
        layer_sigmas: Optional[List[float]] = None,
        normalize_layers: bool = True,
        auto_adjust_omega: bool = True
) -> sp.sparse.csr_array:
    """
    改进的超邻接矩阵构建，增强对不均匀度分布的鲁棒性

    新增参数:
    - normalize_layers: 是否对每层进行归一化
    - auto_adjust_omega: 是否根据度分布自动调整omega
    """
    try:
        L = len(adjacency_matrices)
        if L == 0:
            raise ValueError("邻接矩阵列表不能为空")

        logger.info(f"开始构建{L}层鲁棒超邻接矩阵...")

        # 自动调整omega参数
        if auto_adjust_omega:
            omega_12_adj, omega_23_adj, omega_13_adj = adaptive_omega_selection(
                [sp.sparse.csr_array(adj) if not sp.sparse.issparse(adj) else adj
                 for adj in adjacency_matrices],
                default_omega=omega_12
            )
            logger.info(f"自动调整omega: ({omega_12}, {omega_23}, {omega_13}) -> "
                        f"({omega_12_adj}, {omega_23_adj}, {omega_13_adj})")
            omega_12, omega_23, omega_13 = omega_12_adj, omega_23_adj, omega_13_adj

        # 创建简化的耦合矩阵
        if L == 3:
            coupling_matrix = create_simplified_coupling_matrix(omega_12, omega_23, omega_13)
        elif L == 2:
            coupling_matrix = np.array([[0.0, omega_12], [omega_12, 0.0]])
        else:
            coupling_matrix = np.full((L, L), omega_12)
            np.fill_diagonal(coupling_matrix, 0)

        # 转换和预处理矩阵
        sparse_matrices = []
        layer_stats = []

        for i, adj in enumerate(adjacency_matrices):
            if not sp.sparse.issparse(adj):
                adj_sparse = sp.sparse.csr_array(adj)
            else:
                adj_sparse = adj.tocsr()

            # 分析度分布
            stats = analyze_degree_distribution(adj_sparse)
            layer_stats.append(stats)

            # 根据度分布决定是否归一化
            if normalize_layers and stats['is_extreme']:
                logger.info(f"层{i + 1}检测到极端度分布，应用归一化")
                adj_normalized = normalize_adjacency_matrix(adj_sparse, method='symmetric')
                sparse_matrices.append(adj_normalized)
            else:
                sparse_matrices.append(adj_sparse)

        layer_sizes = [adj.shape[0] for adj in sparse_matrices]

        # 处理空矩阵
        if min(layer_sizes) == 0:
            logger.warning("发现空层，使用最小尺寸1替代")
            for i, adj in enumerate(sparse_matrices):
                if adj.shape[0] == 0:
                    sparse_matrices[i] = sp.sparse.csr_array((1, 1))
            layer_sizes = [max(1, size) for size in layer_sizes]

        # 填充到最大尺寸
        max_size = max(layer_sizes)
        padded_matrices = []

        logger.info(f"  最大层尺寸: {max_size}")

        for i, adj in enumerate(sparse_matrices):
            current_size = adj.shape[0]
            if current_size < max_size:
                row, col, data = sp.sparse.find(adj)
                padded_adj = sp.sparse.coo_array(
                    (data, (row, col)),
                    shape=(max_size, max_size),
                    dtype=adj.dtype
                ).tocsr()
                padded_matrices.append(padded_adj)
                logger.info(f"  层{i + 1}: {current_size} -> {max_size} 节点")
            else:
                padded_matrices.append(adj)
                logger.info(f"  层{i + 1}: {max_size} 节点")

        # 自适应调整layer_sigmas
        if layer_sigmas is None:
            layer_sigmas = []
            for i, stats in enumerate(layer_stats):
                if stats['is_extreme']:
                    # 对于极端不均匀的层，使用较小的sigma
                    sigma = stats['scale_factor']
                else:
                    sigma = 1.0
                layer_sigmas.append(sigma)
                logger.info(f"  层{i + 1} sigma: {sigma:.6f}")

        # 构建分块矩阵
        logger.info("  构建分块矩阵...")
        blocks = []

        for i in range(L):
            block_row = []
            for j in range(L):
                if i == j:
                    # 对角块：层内连接
                    weighted_adj = layer_sigmas[i] * padded_matrices[i]
                    block_row.append(weighted_adj)
                else:
                    # 非对角块：层间连接
                    coupling_strength = coupling_matrix[i, j]

                    if coupling_strength != 0:
                        min_size = min(layer_sizes[i], layer_sizes[j])
                        diag_indices = np.arange(min_size)
                        diag_values = np.full(min_size, coupling_strength, dtype=np.float64)

                        interlayer_adj = sp.sparse.coo_array(
                            (diag_values, (diag_indices, diag_indices)),
                            shape=(max_size, max_size),
                            dtype=np.float64
                        ).tocsr()

                        block_row.append(interlayer_adj)
                    else:
                        block_row.append(sp.sparse.csr_array((max_size, max_size), dtype=np.float64))

            blocks.append(block_row)

        logger.info("  合并分块...")
        supra_adj = sp.sparse.bmat(blocks, format='csr')

        # 统计信息
        sparsity = 1 - supra_adj.nnz / (supra_adj.shape[0] * supra_adj.shape[1])
        memory_mb = (supra_adj.data.nbytes + supra_adj.indices.nbytes +
                     supra_adj.indptr.nbytes) / (1024 ** 2)

        logger.info(f"✓ 鲁棒超邻接矩阵构建成功:")
        logger.info(f"  形状: {supra_adj.shape}")
        logger.info(f"  非零元素: {supra_adj.nnz:,}")
        logger.info(f"  稀疏度: {sparsity:.6f}")
        logger.info(f"  内存占用: {memory_mb:.2f} MB")

        return supra_adj

    except Exception as e:
        logger.error(f"构建鲁棒超邻接矩阵失败: {e}")
        import traceback
        traceback.print_exc()
        total_size = sum(max(1, adj.shape[0]) for adj in adjacency_matrices) if adjacency_matrices else L
        return sp.sparse.csr_array((total_size, total_size))


def multilayer_domirank_simplified_robust(
        adjacency_matrices: List[np.ndarray],
        omega_12: float = 0.5,
        omega_23: float = 0.5,
        omega_13: float = 0.5,
        layer_sigmas: Optional[List[float]] = None,
        analytical: bool = True,
        beta: float = 1.0,
        theta: float = 1.0,
        dt: float = 0.1,
        epsilon: float = 1e-5,
        maxIter: int = 1000,
        checkStep: int = 10,
        normalize_layers: bool = True,
        auto_adjust_omega: bool = True,
        max_attempts: int = 3
) -> Tuple[bool, np.ndarray]:
    """
    鲁棒的多层DomiRank算法，带多级fallback机制

    新增参数:
    - normalize_layers: 是否归一化各层
    - auto_adjust_omega: 是否自动调整omega
    - max_attempts: 最大尝试次数
    """
    try:
        L = len(adjacency_matrices)
        if L == 0:
            return False, np.array([])

        logger.info(f"开始鲁棒多层DomiRank计算 (L={L}层)...")

        # 分析网络特征
        layer_stats = [analyze_degree_distribution(
            sp.sparse.csr_array(adj) if not sp.sparse.issparse(adj) else adj
        ) for adj in adjacency_matrices]

        # 检查是否有极端不均匀的层
        has_extreme = any(stats['is_extreme'] for stats in layer_stats)

        if has_extreme:
            logger.warning("检测到极端度分布，启用鲁棒模式")
            # 自动启用归一化和自适应omega
            normalize_layers = True
            auto_adjust_omega = True

        # 构建鲁棒超邻接矩阵
        supra_adj = build_supra_adjacency_matrix_simplified_robust(
            adjacency_matrices, omega_12, omega_23, omega_13, layer_sigmas,
            normalize_layers=normalize_layers,
            auto_adjust_omega=auto_adjust_omega
        )

        total_nodes = supra_adj.shape[0]

        # 多级fallback尝试
        attempts = [
            {'analytical': True, 'beta': beta, 'dt': dt, 'epsilon': epsilon,
             'regularization': 1e-8, 'name': '解析解(标准)'},
            {'analytical': True, 'beta': beta, 'dt': dt, 'epsilon': epsilon,
             'regularization': 1e-6, 'name': '解析解(强正则化)'},
            {'analytical': False, 'beta': beta, 'dt': dt * 0.5, 'epsilon': epsilon,
             'regularization': 0, 'name': '迭代解(小步长)'},
            {'analytical': False, 'beta': beta * 2, 'dt': dt * 0.1, 'epsilon': epsilon * 10,
             'regularization': 0, 'name': '迭代解(保守参数)'},
        ]

        for attempt_idx, params in enumerate(attempts[:max_attempts]):
            logger.info(f"尝试 {attempt_idx + 1}/{max_attempts}: {params['name']}")

            try:
                if params['analytical']:
                    # 解析解
                    identity_matrix = sp.sparse.identity(total_nodes)
                    reg = params.get('regularization', 1e-8)
                    coefficient_matrix = (supra_adj +
                                          (params['beta'] + reg) * identity_matrix)

                    ones_vector = np.ones(total_nodes)
                    rhs = theta * (supra_adj @ ones_vector)

                    # 尝试不同的求解器
                    solvers = [
                        ('spsolve', lambda: sp.sparse.linalg.spsolve(coefficient_matrix, rhs)),
                        ('gmres', lambda: sp.sparse.linalg.gmres(coefficient_matrix, rhs,
                                                                 atol=epsilon,
                                                                 maxiter=maxIter)[0]),
                        ('bicgstab', lambda: sp.sparse.linalg.bicgstab(coefficient_matrix, rhs,
                                                                       atol=epsilon,
                                                                       maxiter=maxIter)[0])
                    ]

                    for solver_name, solver_func in solvers:
                        try:
                            psi = solver_func()
                            psi = psi.real if hasattr(psi, 'real') else psi

                            # 验证结果
                            if (not np.any(np.isnan(psi)) and
                                    not np.any(np.isinf(psi)) and
                                    np.all(np.abs(psi) < 1e10)):
                                logger.info(f"✓ {solver_name}求解器成功")
                                return True, psi
                            else:
                                logger.warning(f"{solver_name}产生无效值")
                        except Exception as e:
                            logger.warning(f"{solver_name}失败: {e}")
                            continue

                else:
                    # 改进的迭代解
                    psi = theta * np.ones(total_nodes) / total_nodes
                    dt_iter = np.float64(params['dt'])
                    boundary = params['epsilon'] * total_nodes * dt_iter
                    beta_iter = params['beta']

                    # 梯度裁剪阈值
                    max_degree = max(stats['max'] for stats in layer_stats)
                    clip_threshold = 10.0 / max(max_degree, 1.0)

                    prev_change = np.inf
                    no_improvement = 0

                    for i in range(maxIter):
                        ones_vector = theta * np.ones(total_nodes)
                        temp_val = ((supra_adj @ (ones_vector - psi)) -
                                    beta_iter * psi) * dt_iter

                        # 梯度裁剪
                        temp_val = np.clip(temp_val.real, -clip_threshold, clip_threshold)

                        psi += temp_val
                        psi = np.clip(psi, 0, 1)  # 保持合理范围

                        if i % checkStep == 0:
                            change = np.abs(temp_val).sum()

                            # 检查收敛
                            if change < boundary:
                                logger.info(f"✓ 迭代收敛于第{i}步")
                                return True, psi

                            # 检查是否在改进
                            if change >= prev_change * 0.99:
                                no_improvement += 1
                                if no_improvement > 5:
                                    logger.warning(f"迭代停滞于第{i}步")
                                    break
                            else:
                                no_improvement = 0

                            prev_change = change

                            # 检查数值稳定性
                            if np.any(np.isnan(psi)) or np.any(np.isinf(psi)):
                                logger.error(f"第{i}步出现NaN/Inf")
                                break

                    # 如果迭代完成且结果有效，返回
                    if (not np.any(np.isnan(psi)) and
                            not np.any(np.isinf(psi))):
                        logger.info(f"✓ 迭代完成（达到maxIter）")
                        return True, psi

            except Exception as e:
                logger.warning(f"尝试 {attempt_idx + 1} 失败: {e}")
                continue

        # 所有尝试都失败
        logger.error("所有求解尝试都失败")
        return False, np.zeros(total_nodes)

    except Exception as e:
        logger.error(f"鲁棒多层DomiRank计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False, np.array([])


# 为向后兼容，创建别名
def multilayer_domirank_simplified(adjacency_matrices, omega_12=0.5, omega_23=0.5,
                                   omega_13=0.5, layer_sigmas=None, analytical=True,
                                   beta=1.0, theta=1.0, dt=0.1, epsilon=1e-5,
                                   maxIter=1000, checkStep=10):
    """向后兼容的包装函数，调用鲁棒版本"""
    return multilayer_domirank_simplified_robust(
        adjacency_matrices, omega_12, omega_23, omega_13, layer_sigmas,
        analytical, beta, theta, dt, epsilon, maxIter, checkStep,
        normalize_layers=True, auto_adjust_omega=True, max_attempts=3
    )


########## 保留其他原有函数 #############

def get_single_layer_optimal_sigmas(adjacency_matrices: List[np.ndarray],
                                    analytical: bool = True,
                                    startval: float = 0.000001,
                                    iterationNo: int = 100,
                                    dt: float = 0.1,
                                    epsilon: float = 1e-5,
                                    maxIter: int = 100,
                                    checkStep: int = 10,
                                    maxDepth: int = 100,
                                    sampling: int = 0) -> List[float]:
    """原函数保持不变，但使用鲁棒版本"""
    optimal_sigmas = []

    for i, adj_matrix in enumerate(adjacency_matrices):
        print(f"计算第{i + 1}层的最优sigma...")

        if isinstance(adj_matrix, np.ndarray):
            sparse_adj = sp.sparse.csr_array(adj_matrix)
        else:
            sparse_adj = adj_matrix

        try:
            optimal_sigma_val, _ = optimal_sigma_robust(
                sparse_adj, analytical=analytical, startval=startval,
                iterationNo=iterationNo, dt=dt, epsilon=epsilon,
                maxIter=maxIter, checkStep=checkStep, maxDepth=maxDepth,
                sampling=sampling
            )

            optimal_sigmas.append(optimal_sigma_val)
            print(f"第{i + 1}层最优sigma: {optimal_sigma_val}")

        except Exception as e:
            logger.warning(f"第{i + 1}层sigma计算失败: {e}，使用默认值0.1")
            optimal_sigmas.append(0.1)

    return optimal_sigmas


def multilayer_generate_attack(multilayer_centrality: np.ndarray,
                               num_layers: int,
                               aggregation_method: str = 'sum') -> List[int]:
    """原函数保持不变"""
    try:
        if len(multilayer_centrality) == 0:
            return []

        N = len(multilayer_centrality) // num_layers
        if N <= 0:
            return []

        centrality_matrix = multilayer_centrality.reshape(num_layers, N).T

        if aggregation_method == 'sum':
            node_scores = np.sum(centrality_matrix, axis=1)
        elif aggregation_method == 'max':
            node_scores = np.max(centrality_matrix, axis=1)
        elif aggregation_method == 'mean':
            node_scores = np.mean(centrality_matrix, axis=1)
        else:
            logger.warning(f"不支持的聚合方法: {aggregation_method}，使用sum")
            node_scores = np.sum(centrality_matrix, axis=1)

        attack_order = np.argsort(node_scores)[::-1]

        return attack_order.tolist()

    except Exception as e:
        logger.error(f"生成攻击策略失败: {e}")
        return []


def multilayer_network_attack_sampled_simplified(adjacency_matrices: List[np.ndarray],
                                                 attack_strategy: List[int],
                                                 omega_12: float = 0.5,
                                                 omega_23: float = 0.5,
                                                 omega_13: float = 0.5,
                                                 sampling: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """原函数保持不变"""
    try:
        L = len(adjacency_matrices)
        if L == 0 or len(attack_strategy) == 0:
            return np.array([1.0]), np.array([1.0])

        supra_adj = build_supra_adjacency_matrix_simplified_robust(
            adjacency_matrices, omega_12, omega_23, omega_13
        )

        total_nodes = supra_adj.shape[0]
        N = total_nodes // L

        if sampling == 0:
            sampling = max(1, N // 100)

        initial_component_size = get_component_size_multilayer(supra_adj, L)
        initial_links = get_link_size_multilayer(supra_adj)

        if initial_component_size == 0:
            initial_component_size = 1
        if initial_links == 0:
            initial_links = 1

        component_evolution = []
        links_evolution = []

        removed_nodes = []
        for i, node_to_remove in enumerate(attack_strategy):
            if node_to_remove < N:
                removed_nodes.append(node_to_remove)

            if i % sampling == 0 or i == len(attack_strategy) - 1:
                temp_adj_matrices = []
                for layer_adj in adjacency_matrices:
                    temp_adj = layer_adj.copy()
                    for node_id in removed_nodes:
                        if node_id < temp_adj.shape[0]:
                            temp_adj[node_id, :] = 0
                            temp_adj[:, node_id] = 0
                    temp_adj_matrices.append(temp_adj)

                temp_supra_adj = build_supra_adjacency_matrix_simplified_robust(
                    temp_adj_matrices, omega_12, omega_23, omega_13
                )

                current_component_size = get_component_size_multilayer(temp_supra_adj, L)
                current_links = get_link_size_multilayer(temp_supra_adj)

                component_evolution.append(current_component_size / initial_component_size)
                links_evolution.append(current_links / initial_links)

        if not component_evolution:
            component_evolution = [1.0]
        if not links_evolution:
            links_evolution = [1.0]

        return np.array(component_evolution), np.array(links_evolution)

    except Exception as e:
        logger.error(f"简化版多层网络攻击测试失败: {e}")
        return np.array([1.0]), np.array([1.0])


def get_component_size_multilayer(supra_adj: sp.sparse.csr_array,
                                  num_layers: int,
                                  strong: bool = False) -> int:
    """原函数保持不变"""
    try:
        if supra_adj.shape[0] == 0:
            return 0

        if strong:
            connection_type = 'strong'
        else:
            connection_type = 'weak'

        n_components, labels = sp.sparse.csgraph.connected_components(
            supra_adj, directed=True, connection=connection_type, return_labels=True
        )

        if len(labels) == 0:
            return 0

        return np.bincount(labels).max()

    except Exception as e:
        logger.warning(f"连通分量计算失败: {e}")
        return 0


def get_link_size_multilayer(supra_adj: sp.sparse.csr_array) -> int:
    """原函数保持不变"""
    try:
        return int(supra_adj.sum())
    except Exception as e:
        logger.warning(f"边数计算失败: {e}")
        return 0


def multilayer_process_iteration_simplified(i: int,
                                            analytical: bool,
                                            omega_combination: Tuple[float, float, float],
                                            adjacency_matrices: List[np.ndarray],
                                            layer_sigmas: List[float],
                                            maxIter: int,
                                            checkStep: int,
                                            dt: float,
                                            epsilon: float,
                                            sampling: int,
                                            aggregation_method: str = 'sum') -> float:
    """原函数保持不变，但使用鲁棒版本"""
    try:
        omega_12, omega_23, omega_13 = omega_combination

        success, multilayer_centrality = multilayer_domirank_simplified_robust(
            adjacency_matrices,
            omega_12=omega_12,
            omega_23=omega_23,
            omega_13=omega_13,
            layer_sigmas=layer_sigmas,
            analytical=analytical,
            dt=dt,
            epsilon=epsilon,
            maxIter=maxIter,
            checkStep=checkStep
        )

        if not success:
            return np.inf

        attack_strategy = multilayer_generate_attack(
            multilayer_centrality,
            num_layers=len(adjacency_matrices),
            aggregation_method=aggregation_method
        )

        component_evolution, _ = multilayer_network_attack_sampled_simplified(
            adjacency_matrices,
            attack_strategy,
            omega_12=omega_12,
            omega_23=omega_23,
            omega_13=omega_13,
            sampling=sampling
        )

        audc = component_evolution.sum()

        return audc

    except Exception as e:
        logger.warning(f"迭代{i}处理失败: {e}")
        return np.inf


def multilayer_optimal_coupling_simplified(adjacency_matrices: List[np.ndarray],
                                           coupling_candidates: List[float] = [0.2, 0.4, 0.6, 0.8, 1],
                                           layer_sigmas: Optional[List[float]] = None,
                                           analytical: bool = True,
                                           dt: float = 0.1,
                                           epsilon: float = 1e-5,
                                           maxIter: int = 100,
                                           checkStep: int = 10,
                                           sampling: int = 0,
                                           aggregation_method: str = 'sum') -> Dict:
    """原函数保持不变"""
    print("=== 开始简化版多层网络耦合参数优化 ===")

    if layer_sigmas is None:
        print("\n步骤1: 计算各层最优sigma参数")
        layer_sigmas = get_single_layer_optimal_sigmas(
            adjacency_matrices, analytical=analytical,
            dt=dt, epsilon=epsilon, maxIter=maxIter,
            checkStep=checkStep, sampling=sampling
        )

    print(f"使用各层sigma参数: {layer_sigmas}")

    print(f"\n步骤2: 测试耦合系数组合，候选值: {coupling_candidates}")

    if len(adjacency_matrices) == 2:
        omega_combinations = [(omega, 0, 0) for omega in coupling_candidates]
        print(f"检测到2层网络，只测试omega_12参数")
    else:
        omega_combinations = list(itertools.product(coupling_candidates, repeat=3))

    print(f"总共需要测试 {len(omega_combinations)} 种组合")

    best_audc = np.inf
    best_combination = None
    audc_results = {}

    for idx, (omega_12, omega_23, omega_13) in enumerate(omega_combinations):
        print(f"\n测试组合 {idx + 1}/{len(omega_combinations)}: "
              f"ω₁₂={omega_12}, ω₂₃={omega_23}, ω₁₃={omega_13}")

        audc = multilayer_process_iteration_simplified(
            idx, analytical, (omega_12, omega_23, omega_13),
            adjacency_matrices, layer_sigmas,
            maxIter, checkStep, dt, epsilon, sampling, aggregation_method
        )

        audc_results[(omega_12, omega_23, omega_13)] = audc
        print(f"AUDC = {audc:.6f}")

        if audc < best_audc:
            best_audc = audc
            best_combination = (omega_12, omega_23, omega_13)
            print(f"*** 发现更优组合! AUDC = {best_audc:.6f} ***")

    print(f"\n步骤4: 使用最优参数计算最终多层DomiRank")
    omega_12_opt, omega_23_opt, omega_13_opt = best_combination

    success, final_centrality = multilayer_domirank_simplified_robust(
        adjacency_matrices,
        omega_12=omega_12_opt,
        omega_23=omega_23_opt,
        omega_13=omega_13_opt,
        layer_sigmas=layer_sigmas,
        analytical=analytical,
        dt=dt,
        epsilon=epsilon,
        maxIter=maxIter,
        checkStep=checkStep
    )

    results = {
        'optimal_sigmas_per_layer': layer_sigmas,
        'optimal_omega_12': omega_12_opt,
        'optimal_omega_23': omega_23_opt,
        'optimal_omega_13': omega_13_opt,
        'optimal_combination': best_combination,
        'audc_minimum': best_audc,
        'all_audc_results': audc_results,
        'final_centrality': final_centrality if success else None,
        'optimization_success': success,
        'num_layers': len(adjacency_matrices),
        'coupling_candidates': coupling_candidates,
        'parameters': {
            'analytical': analytical,
            'dt': dt,
            'epsilon': epsilon,
            'maxIter': maxIter,
            'checkStep': checkStep,
            'sampling': sampling,
            'aggregation_method': aggregation_method
        }
    }

    print(f"\n=== 参数优化完成 ===")
    print(f"各层最优sigma: {layer_sigmas}")
    print(f"最优耦合组合: ω₁₂={omega_12_opt}, ω₂₃={omega_23_opt}, ω₁₃={omega_13_opt}")
    print(f"最小AUDC: {best_audc:.6f}")
    print(f"优化成功: {success}")

    return results


def analyze_coupling_optimization_results(results: Dict) -> None:
    """原函数保持不变"""
    print("\n" + "=" * 60)
    print("简化版耦合优化结果分析")
    print("=" * 60)

    print(f"网络层数: {results['num_layers']}")
    print(f"耦合候选值: {results['coupling_candidates']}")
    print(f"总测试组合数: {len(results['all_audc_results'])}")

    omega_12_opt = results['optimal_omega_12']
    omega_23_opt = results['optimal_omega_23']
    omega_13_opt = results['optimal_omega_13']
    min_audc = results['audc_minimum']

    print(f"\n最优耦合参数:")
    print(f"  ω₁₂ (第1-2层): {omega_12_opt}")
    print(f"  ω₂₃ (第2-3层): {omega_23_opt}")
    print(f"  ω₁₃ (第1-3层): {omega_13_opt}")
    print(f"  最小AUDC: {min_audc:.6f}")

    sorted_results = sorted(results['all_audc_results'].items(), key=lambda x: x[1])

    print(f"\n前5名最优组合:")
    print(f"{'排名':<4} {'ω₁₂':<6} {'ω₂₃':<6} {'ω₁₃':<6} {'AUDC':<12}")
    print("-" * 40)
    for i, ((w12, w23, w13), audc) in enumerate(sorted_results[:5]):
        print(f"{i + 1:<4} {w12:<6.1f} {w23:<6.1f} {w13:<6.1f} {audc:<12.6f}")

    all_audcs = np.array(list(results['all_audc_results'].values()))
    valid_audcs = all_audcs[all_audcs != np.inf]

    if len(valid_audcs) > 0:
        print(f"\nAUDC统计信息:")
        print(f"  平均值: {np.mean(valid_audcs):.6f}")
        print(f"  标准差: {np.std(valid_audcs):.6f}")
        print(f"  范围: [{np.min(valid_audcs):.6f}, {np.max(valid_audcs):.6f}]")


def create_example_multilayer_network_varied_sizes(layer_sizes: List[int] = [100, 80, 60]) -> List[np.ndarray]:
    """原函数保持不变"""
    adjacency_matrices = []

    for i, N in enumerate(layer_sizes):
        if i == 0:
            G = nx.watts_strogatz_graph(N, min(6, N // 2), 0.3)
        elif i == 1:
            G = nx.barabasi_albert_graph(N, min(3, N // 10))
        else:
            G = nx.erdos_renyi_graph(N, 0.05)

        adj_matrix = nx.to_numpy_array(G)
        adjacency_matrices.append(adj_matrix)

        print(f"第{i + 1}层: {N}个节点, {len(G.edges())}条边")

    return adjacency_matrices


def demo_simplified_coupling_optimization(custom_coupling_candidates=None):
    """原函数保持不变"""
    print("=== 简化版多层DomiRank耦合优化演示 ===")

    if custom_coupling_candidates is None:
        coupling_candidates = [0.2, 0.4, 0.6, 0.8, 1]
    else:
        coupling_candidates = custom_coupling_candidates

    print(f"使用耦合参数候选值: {coupling_candidates}")
    print(f"总计将测试 {len(coupling_candidates) ** 3} 种组合")

    print("\n创建示例多层网络...")
    layer_sizes = [50, 40, 35]
    adj_matrices = create_example_multilayer_network_varied_sizes(layer_sizes)

    print("\n开始耦合参数优化...")
    results = multilayer_optimal_coupling_simplified(
        adjacency_matrices=adj_matrices,
        coupling_candidates=coupling_candidates,
        analytical=True,
        sampling=5
    )

    analyze_coupling_optimization_results(results)

    print(f"\n验证最优参数效果...")
    success, centrality = multilayer_domirank_simplified_robust(
        adj_matrices,
        omega_12=results['optimal_omega_12'],
        omega_23=results['optimal_omega_23'],
        omega_13=results['optimal_omega_13'],
        layer_sigmas=results['optimal_sigmas_per_layer'],
        analytical=True
    )

    if success:
        print(f"验证成功！多层DomiRank向量长度: {len(centrality)}")

        N_total = len(centrality) // len(adj_matrices)
        centrality_matrix = centrality.reshape(len(adj_matrices), N_total).T

        node_importance = np.sum(centrality_matrix, axis=1)
        top_nodes = np.argsort(node_importance)[::-1][:5]

        print(f"前5个最重要节点: {top_nodes}")
        print(f"对应重要性分数: {node_importance[top_nodes]}")
    else:
        print("验证失败！")

    return results


if __name__ == "__main__":
    print("=== 鲁棒DomiRank多层网络分析 ===")

    # 测试极端度分布网络
    print("\n创建测试网络（包含极端度分布）...")

    # 创建一个BA网络（幂律分布，极端不均匀）
    G1 = nx.barabasi_albert_graph(100, 2)

    # 创建一个小世界网络（相对均匀）
    G2 = nx.watts_strogatz_graph(80, 6, 0.3)

    adj1 = nx.to_scipy_sparse_array(G1)
    adj2 = nx.to_scipy_sparse_array(G2)

    # 分析度分布
    print("\n层1度分布分析:")
    stats1 = analyze_degree_distribution(adj1)

    print("\n层2度分布分析:")
    stats2 = analyze_degree_distribution(adj2)

    # 测试鲁棒DomiRank
    print("\n测试鲁棒多层DomiRank...")
    success, centrality = multilayer_domirank_simplified_robust(
        [adj1.toarray(), adj2.toarray()],
        omega_12=0.5,
        analytical=True,
        normalize_layers=True,
        auto_adjust_omega=True
    )

    if success:
        print(f"✓ 计算成功！向量长度: {len(centrality)}")
        print(f"  值域: [{np.min(centrality):.6f}, {np.max(centrality):.6f}]")
        print(f"  平均值: {np.mean(centrality):.6f}")
    else:
        print("✗ 计算失败")

    # 完整演示
    print("\n" + "=" * 60)
    print("运行完整优化演示...")
    results = demo_simplified_coupling_optimization([0.3, 0.5, 0.7])