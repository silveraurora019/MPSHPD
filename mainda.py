# 文件名: main.py (集成 MPS-HPD + SafeAugment, 修改了 enable_elastic)

import logging
import torch
import os
import numpy as np
import random
import argparse # <-- 需要 argparse
import copy
from pathlib import Path

from utils import set_for_logger
from dataloaders import build_dataloader 
from loss import DiceLoss, JointLoss, DistillationLoss 
import torch.nn.functional as F
from nets import build_model
from aggregator_mps import MPSAggregator
import mps_similarity 
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("sklearn 未安装, HPD 原型聚类将回退到随机采样。")

# --- 新增：argparse 布尔值辅助函数 ---
def str2bool(v):
    """
    一个辅助函数，用于在 argparse 中将字符串转换为布尔值。
    """
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        # 确保 argparse 知道这是一个错误
        raise argparse.ArgumentTypeError('Boolean value expected.')
# --- 辅助函数结束 ---


@torch.no_grad()
def get_client_logits_targets(local_models, dataloaders, device):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    """
    all_logits_list = []
    all_targets_list = []
    
    downsample_size = (64, 64) 

    for model, loader in zip(local_models, dataloaders):
        model.eval()
        client_logits = []
        client_targets = []
        
        try:
            max_batches = 10 
            batch_count = 0
            
            for x, target in loader:
                if batch_count >= max_batches: break
                
                x = x.to(device)
                target = target.to(device)
                
                out = model(x)
                if isinstance(out, tuple):
                    logits = out[0]
                else:
                    logits = out
                
                logits_down = F.interpolate(logits, size=downsample_size, mode='bilinear', align_corners=False)
                
                if target.dim() == 3:
                    target = target.unsqueeze(1) 
                target_down = F.interpolate(target.float(), size=downsample_size, mode='nearest').long().squeeze(1)
                
                logits_flat = logits_down.permute(0, 2, 3, 1).reshape(-1, logits_down.shape[1])
                target_flat = target_down.reshape(-1)
                
                client_logits.append(logits_flat.cpu())
                client_targets.append(target_flat.cpu())
                
                batch_count += 1
            
            if len(client_logits) > 0:
                full_logits = torch.cat(client_logits, dim=0)
                full_targets = torch.cat(client_targets, dim=0)
                
                all_logits_list.append(full_logits)
                all_targets_list.append(full_targets)
            else:
                logging.warning("客户端验证集为空 (MPS)。")
                all_logits_list.append(None)
                all_targets_list.append(None)

        except Exception as e:
             logging.error(f"提取 Logits/Targets (MPS) 时出错: {e}")
             all_logits_list.append(None)
             all_targets_list.append(None)
    
    return all_logits_list, all_targets_list


@torch.no_grad()
def get_client_prototypes(local_models, dataloaders, device, args):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    HPD Step 1: 客户端挖掘困难样本并构造原型
    """
    all_prototypes = []
    
    if args.model != 'unet_pro':
        logging.warning("HPD 仅支持 'unet_pro' 模型, 因其提供了 shadow 特征。跳过原型生成。")
        return [None] * len(local_models)

    downsample_size = (64, 64) 
    
    for client_idx, (model, loader) in enumerate(zip(local_models, dataloaders)):
        model.eval()
        client_hard_features = []
        client_hard_logits = []
        
        try:
            max_batches = 10 
            batch_count = 0
            
            for x, target in loader:
                if batch_count >= max_batches: break
                
                x = x.to(device)
                target = target.to(device)
                
                logits, _, shadow_features = model(x)
                
                logits_down = F.interpolate(logits, size=downsample_size, mode='bilinear', align_corners=False)
                shadow_down = F.interpolate(shadow_features, size=downsample_size, mode='bilinear', align_corners=False)
                
                if target.dim() == 3:
                    target = target.unsqueeze(1) 
                target_down = F.interpolate(target.float(), size=downsample_size, mode='nearest').long().squeeze(1)
                
                logits_flat = logits_down.permute(0, 2, 3, 1).reshape(-1, logits_down.shape[1])
                shadow_flat = shadow_down.permute(0, 2, 3, 1).reshape(-1, shadow_down.shape[1])
                target_flat = target_down.reshape(-1)
                
                margins = mps_similarity.compute_margins_from_logits(logits_flat, target_flat)
                
                threshold = torch.quantile(margins, args.hpd_quantile)
                hard_indices = torch.where(margins <= threshold)[0]
                
                if hard_indices.numel() > 0:
                    client_hard_features.append(shadow_flat[hard_indices].cpu())
                    client_hard_logits.append(logits_flat[hard_indices].cpu())
                
                batch_count += 1
            
            if not client_hard_features:
                logging.warning(f"Client {client_idx}: 未找到困难样本。")
                all_prototypes.append(None)
                continue

            full_hard_features = torch.cat(client_hard_features, dim=0)
            full_hard_logits = torch.cat(client_hard_logits, dim=0)
            
            num_hard = full_hard_features.shape[0]
            num_features = full_hard_features.shape[1]
            num_classes = full_hard_logits.shape[1]
            
            if num_hard < args.hpd_k:
                logging.warning(f"Client {client_idx}: 困难样本数 ({num_hard}) < K ({args.hpd_k})。")
                all_prototypes.append(None) 
                continue

            if SKLEARN_AVAILABLE:
                kmeans = KMeans(n_clusters=args.hpd_k, n_init=1, random_state=args.seed)
                labels = kmeans.fit_predict(full_hard_features.numpy())
                
                proto_h = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
                proto_z = torch.zeros((args.hpd_k, num_classes), dtype=torch.float32)
                
                for k in range(args.hpd_k):
                    cluster_indices = torch.where(torch.tensor(labels) == k)[0]
                    if len(cluster_indices) > 0:
                        proto_z[k] = full_hard_logits[cluster_indices].mean(dim=0)
            else:
                indices = torch.randperm(num_hard)[:args.hpd_k]
                proto_h = full_hard_features[indices]
                proto_z = full_hard_logits[indices]

            logging.info(f"Client {client_idx}: 生成了 {proto_h.shape[0]} 个原型。")
            all_prototypes.append((proto_h.to(device), proto_z.to(device))) 

        except Exception as e:
             logging.error(f"提取原型时出错 (Client {client_idx}): {e}")
             all_prototypes.append(None)
    
    return all_prototypes


@torch.no_grad()
def aggregate_prototypes(client_prototypes, mps_matrix):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    HPD Step 2: 在 MPS 相似度图上聚合原型
    """
    
    valid_prototypes = []
    valid_indices = []
    for i, p in enumerate(client_prototypes):
        if p is not None and p[0].shape[0] > 0:
            valid_prototypes.append(p)
            valid_indices.append(i)

    if not valid_prototypes:
        logging.warning("HPD: 没有有效的客户端原型可供聚合。")
        return (None, None)
        
    K = valid_prototypes[0][0].shape[0]
    F = valid_prototypes[0][0].shape[1]
    C = valid_prototypes[0][1].shape[1]
    
    if not all(p[0].shape[0] == K for p in valid_prototypes):
        logging.error("HPD 聚合失败：客户端原型 K 值不一致。")
        return (None, None)

    H_stack = torch.stack([p[0] for p in valid_prototypes]) 
    Z_stack = torch.stack([p[1] for p in valid_prototypes]) 
    
    N = len(client_prototypes)
    S_valid = mps_matrix[valid_indices][:, valid_indices] # (M, M)

    S_sum = S_valid.sum(dim=1, keepdim=True)
    S_sum[S_sum == 0] = 1.0 
    alpha = S_valid / S_sum # [M, M]

    H_global_agg = torch.einsum('ij,jkf->ikf', alpha, H_stack)
    Z_global_agg = torch.einsum('ij,jkc->ikc', alpha, Z_stack)
    
    H_global_pool = H_global_agg.reshape(-1, F)
    Z_global_pool = Z_global_agg.reshape(-1, C)
    
    logging.info(f"HPD: 聚合了 {len(valid_prototypes)} 个客户端的 {K} 个原型, "
                 f"创建了 {H_global_pool.shape[0]} 个全局原型。")

    return (H_global_pool, Z_global_pool)


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    parser.add_argument('--data_root', type=str, required=False, 
                        default="/data/myn/dataset/Prostate", 
                        help="Data directory")
    parser.add_argument('--dataset', type=str, default='prostate', 
                        help="Dataset type: 'fundus' or 'prostate'")
    
    parser.add_argument('--model', type=str, default='unet_pro', help='Model type')

    parser.add_argument('--rounds', type=int, default=200, help='number of maximum communication round')
    parser.add_argument('--epochs', type=int, default=1, help='number of local epochs')
    parser.add_argument('--device', type=str, default='cuda:0', help='The device to run the program')

    parser.add_argument('--log_dir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--save_dir', type=str, required=False, default="./weights/", help='Log directory path')

    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help="L2 regularization strength")
    parser.add_argument('--batch-size', type=int, default=8, help='input batch size for training')
    parser.add_argument('--experiment', type=str, default='experiment_mps_hpd_aug-p', help='Experiment name')

    parser.add_argument('--test_step', type=int, default=1)
    
    parser.add_argument('--mps_gamma', type=float, default=1.0, help='Gamma for MPS similarity (exp(-gamma * dist))')
    parser.add_argument('--mps_temp', type=float, default=0.1, help='Temperature for softmax weighting in MPS')
    parser.add_argument('--sim_start_round', type=int, default=0, help='Round to start using MPS aggregation')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate for the model')

    parser.add_argument('--hpd_beta', type=float, default=0.5, 
                        help='Distillation strength beta')
    parser.add_argument('--hpd_quantile', type=float, default=0.1, 
                        help='Margin quantile threshold tau for hard mining')
    parser.add_argument('--hpd_k', type=int, default=10, 
                        help='Number of prototypes (K) per client')
    parser.add_argument('--hpd_temp', type=float, default=1.0, 
                        help='Distillation temperature Td')
                        
    # --- 修改：将 action='store_true' 更改为 type=str2bool ---
    # 这允许您使用 --enable_elastic True 或 --enable_elastic False
    parser.add_argument('--enable_elastic', 
                        type=str2bool, 
                        nargs='?', # 允许不带参数使用 (如 --enable_elastic)
                        const=True, # 如果不带参数使用，则值为 True
                        default=True, # 如果完全不提供该标志，则值为 False
                        help='(Prostate Only) Enable elastic deformation in safe augment (default: False)')
    # --- 修改结束 ---

    args = parser.parse_args()
    return args

def communication(server_model, models, client_weights):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    """
    with torch.no_grad():
        device = next(server_model.parameters()).device
        if not isinstance(client_weights, torch.Tensor):
            client_weights = torch.tensor(client_weights, dtype=torch.float32, device=device)
        else:
            client_weights = client_weights.to(device)
            
        client_weights = client_weights / (client_weights.sum() + 1e-8) 
        
        for key in server_model.state_dict().keys():
            temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32, device=device)
            for client_idx in range(len(client_weights)):
                temp += client_weights[client_idx] * models[client_idx].state_dict()[key].to(device)
            server_model.state_dict()[key].data.copy_(temp)
    return server_model


def train(cid, model, dataloader, device, optimizer, epochs, loss_func, args, global_prototypes):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    HPD Step 3: 带有原型蒸馏的本地训练
    """
    model.train()
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    
    distill_loss_func = DistillationLoss(temperature=args.hpd_temp).to(device)
    
    h_global, z_global = global_prototypes
    use_hpd = (args.hpd_beta > 0 and h_global is not None and h_global.shape[0] > 0 and is_unet_pro)
    
    if use_hpd:
        num_global_prototypes = h_global.shape[0]

    for epoch in range(epochs):
        train_acc = 0.
        loss_all = 0.
        loss_seg_all = 0.
        loss_distill_all = 0.
        
        if len(dataloader) == 0:
            continue
            
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            
            if is_unet_pro:
                output, z, shadow = model(x) 
            else:
                output = model(x)
                
            loss_seg = loss_func(output, target)
            
            if use_hpd:
                batch_size = x.shape[0]
                proto_indices = torch.randint(0, num_global_prototypes, (batch_size,), device=device)
                
                h_batch = h_global[proto_indices] 
                z_batch = z_global[proto_indices] 
                
                h_batch_spatial = h_batch.view(h_batch.shape[0], h_batch.shape[1], 1, 1)
                
                z_hat_batch = model.conv(h_batch_spatial) 
                z_hat_batch = z_hat_batch.squeeze() 
                
                loss_distill = distill_loss_func(z_hat_batch, z_batch)
                
                loss = loss_seg + args.hpd_beta * loss_distill
                
                loss_distill_all += loss_distill.item()
            else:
                loss = loss_seg
            
            optimizer.zero_grad()
            loss_all += loss.item()
            loss_seg_all += loss_seg.item()
            train_acc += DiceLoss().dice_coef(output, target).item()
            loss.backward()
            optimizer.step()
        
        if len(dataloader) > 0:
            avg_loss = loss_all / len(dataloader)
            avg_loss_seg = loss_seg_all / len(dataloader)
            avg_loss_distill = loss_distill_all / len(dataloader)
            train_acc = train_acc / len(dataloader)
            logging.info(f'Client: [{cid}] Epoch: [{epoch}] train_loss_total: {avg_loss:.4f} '
                         f'(seg: {avg_loss_seg:.4f} + distill: {avg_loss_distill:.4f}) train_acc: {train_acc:.4f}')

def test(model, dataloader, device, loss_func):
    """
    (此函数与上一版本 MPS-HPD 完全相同)
    """
    model.eval()
    loss_all = 0
    test_acc = 0
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    
    if len(dataloader) == 0:
        return 0.0, 0.0

    with torch.no_grad():
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            if is_unet_pro:
                output, _, _ = model(x)
            else:
                output = model(x)
            loss = loss_func(output, target)
            loss_all += loss.item()
            test_acc += DiceLoss().dice_coef(output, target).item()
        
    acc = test_acc / len(dataloader)
    loss = loss_all / len(dataloader)
    return loss, acc

def main(args):
    """
    (此函数的主循环与上一版本 MPS-HPD 完全相同)
    """
    set_for_logger(args)
    logging.info(args)
    
    if args.hpd_beta > 0 and args.model != 'unet_pro':
        logging.warning("HPD (hpd_beta > 0) 需要 --model=unet_pro。HPD 将被禁用。")
        args.hpd_beta = 0
    if args.hpd_beta > 0 and not SKLEARN_AVAILABLE:
        logging.warning("HPD (hpd_beta > 0) 推荐安装 scikit-learn (sklearn) 用于 K-Means 聚类。"
                        "回退到随机采样。")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device)

    if args.dataset == 'fundus':
        clients = ['site1', 'site2', 'site3', 'site4']
    elif args.dataset == 'prostate':
        clients = ['site1', 'site2', 'site3', 'site4', 'site5', 'site6']
    else:
        raise ValueError(f"Unknown client list for dataset: {args.dataset}")

    train_dls, val_dls, test_dls, client_weight = build_dataloader(args, clients)
    client_weight_tensor = torch.tensor(client_weight, dtype=torch.float32, device=device)

    local_models, global_model = build_model(args, clients, device)

    mps_aggregator = MPSAggregator(
        device=device,
        gamma=args.mps_gamma,
        temperature=args.mps_temp
    )
    logging.info(f"MPS Aggregator initialized. Gamma={args.mps_gamma}, Temp={args.mps_temp}")
    
    global_prototypes = (None, None) 

    loss_fun = JointLoss() 
    
    optimizer = []
    for id in range(len(clients)):
        optimizer.append(torch.optim.Adam(local_models[id].parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99)))

    best_dice = 0
    best_dice_round = 0
    best_local_dice = []

    weight_save_dir = os.path.join(args.save_dir, args.experiment)
    Path(weight_save_dir).mkdir(parents=True, exist_ok=True)
    logging.info('checkpoint will be saved at {}'.format(weight_save_dir))

    
    for r in range(args.rounds):
        logging.info('-------- Commnication Round: %3d --------'%r)

        # 1. 本地训练 (使用 t-1 轮的原型)
        for idx, client in enumerate(clients):
            train(idx, local_models[idx], train_dls[idx], device, optimizer[idx], 
                  args.epochs, loss_fun, args, global_prototypes)
            
        temp_locals = copy.deepcopy(local_models)
        
        # 2. 聚合逻辑 (MPS + HPD)
        if r >= args.sim_start_round:
            logging.info('Calculating Margin Profile Similarity (MPS)...')
            
            logits_list, targets_list = get_client_logits_targets(temp_locals, val_dls, device)
            
            if args.hpd_beta > 0:
                client_prototypes = get_client_prototypes(temp_locals, val_dls, device, args)
            else:
                client_prototypes = [None] * len(clients)
            
            aggr_weights = mps_aggregator.compute_weights(logits_list, targets_list)
            
            if aggr_weights is None:
                logging.warning("MPS weights computation failed. Fallback to FedAvg.")
                aggr_weights = client_weight_tensor
                mps_matrix = torch.eye(len(clients), device=device) 
            else:
                logging.info(f'MPS Weights: {aggr_weights.cpu().numpy()}')
                mps_matrix = mps_aggregator.get_similarity_matrix() 
            
            communication(global_model, temp_locals, aggr_weights)

            if args.hpd_beta > 0:
                global_prototypes = aggregate_prototypes(client_prototypes, mps_matrix)
            else:
                global_prototypes = (None, None)

        else: 
            logging.info('Using standard FedAvg aggregation.')
            communication(global_model, temp_locals, client_weight_tensor)
            global_prototypes = (None, None)


        # 4. 分发全局模型
        global_w = global_model.state_dict()
        for idx, client in enumerate(clients):
            local_models[idx].load_state_dict(global_w)


        if r % args.test_step == 0:
            # 5. 测试
            avg_loss = []
            avg_dice = []
            for idx, client in enumerate(clients):
                loss, dice = test(local_models[idx], test_dls[idx], device, loss_fun)
                logging.info('client: %s  test_loss:  %f   test_acc:  %f '%(client, loss, dice))
                avg_dice.append(dice)
                avg_loss.append(loss)

            avg_dice_v = sum(avg_dice) / len(avg_dice) if len(avg_dice) > 0 else 0
            avg_loss_v = sum(avg_loss) / len(avg_loss) if len(avg_loss) > 0 else 0
            
            logging.info('Round: [%d]  avg_test_loss: %f avg_test_acc: %f std_test_acc: %f'%(r, avg_loss_v, avg_dice_v, np.std(np.array(avg_dice))))

            if best_dice < avg_dice_v:
                best_dice = avg_dice_v
                best_dice_round = r
                best_local_dice = avg_dice

                weight_save_path = os.path.join(weight_save_dir, 'best.pth')
                torch.save(global_model.state_dict(), weight_save_path)
            

    logging.info('-------- Training complete --------')
    logging.info('Best avg dice score %f at round %d '%( best_dice, best_dice_round))
    for idx, client in enumerate(clients):
        logging.info('client: %s  test_acc:  %f '%(client, best_local_dice[idx] if idx < len(best_local_dice) else 0.0))


if __name__ == '__main__':
    args = get_args()
    main(args)