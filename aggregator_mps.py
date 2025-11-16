# 文件名: aggregator_mps.py
# -*- coding: utf-8 -*-
import torch
import logging
import mps_similarity as mps

class MPSAggregator:
    """
    MPS 聚合器：
    1. 接收各客户端的 Logits 和 Targets。
    2. 调用 mps_similarity 计算 Margin Profile。
    3. 计算相似度矩阵 S。
    4. 将相似度转换为聚合权重 w。
    """
    def __init__(self, device, gamma=1.0, temperature=0.1):
        self.device = device
        self.gamma = gamma
        self.temperature = temperature
        # 定义分位点，可以根据需要调整
        self.quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
        # --- 新增：缓存 S 矩阵 ---
        self.S_mps = None

    def compute_weights(self, logits_list, targets_list):
        """
        计算聚合权重
        :param logits_list: List[Tensor], 每个元素形状为 [N_samples, C]
        :param targets_list: List[Tensor], 每个元素形状为 [N_samples]
        """
        # 1. 检查数据有效性
        valid_logits = []
        valid_targets = []
        
        # 过滤掉空的数据（以防某个客户端验证集加载失败）
        valid_client_indices = [] # 跟踪有效客户端的原始索引
        
        for i, (l, t) in enumerate(zip(logits_list, targets_list)):
            if l is not None and t is not None and l.shape[0] > 0:
                valid_logits.append(l.to(self.device))
                valid_targets.append(t.to(self.device))
                valid_client_indices.append(i)
            else:
                logging.warning(f"发现无效或空的 logits/targets，跳过客户端 {i}。")

        num_clients = len(logits_list)
        
        if len(valid_logits) < 2:
            logging.warning("有效客户端数量少于2，无法计算相似度。")
            self.S_mps = torch.eye(num_clients, device=self.device) # 回退到单位矩阵
            return None

        try:
            # 2. 计算相似度矩阵 S [M, M] (M = len(valid_logits))
            # 使用 mps_similarity.py 提供的端到端函数
            S_mps_valid = mps.mps_from_logits_targets(
                logits_list=valid_logits,
                targets_list=valid_targets,
                quantiles=self.quantiles,
                gamma=self.gamma
            )
            
            logging.info(f"MPS 相似度矩阵 (有效客户端):\n{S_mps_valid.cpu().numpy()}")

            # --- 修改：将 S_mps_valid 映射回完整的 S_mps [N, N] ---
            self.S_mps = torch.eye(num_clients, device=self.device) # 默认值为单位矩阵
            for i, valid_i_idx in enumerate(valid_client_indices):
                for j, valid_j_idx in enumerate(valid_client_indices):
                    self.S_mps[valid_i_idx, valid_j_idx] = S_mps_valid[i, j]
            # --- 修改结束 ---

            # 3. 将相似度转换为权重
            # w_i ∝ sum_j S_ij
            # 使用带温度的 softmax 使权重分布更平滑或更尖锐
            w_score_valid = S_mps_valid.sum(dim=1) # [M]
            
            if self.temperature > 0:
                weights_valid = torch.softmax(w_score_valid / self.temperature, dim=0)
            else:
                weights_valid = w_score_valid / w_score_valid.sum()
                
            # 将 valid_weights 映射回 [N] 维向量
            weights = torch.zeros(num_clients, device=self.device)
            for i, valid_i_idx in enumerate(valid_client_indices):
                weights[valid_i_idx] = weights_valid[i]
                
            return weights

        except Exception as e:
            logging.error(f"MPS 计算过程中出错: {e}")
            self.S_mps = torch.eye(num_clients, device=self.device) # 回退
            return None

    # --- 新增：用于 HPD 的 getter ---
    def get_similarity_matrix(self):
        """
        返回上一轮计算的完整 [N, N] 相似度矩阵 S^{(t)} 
        """
        return self.S_mps