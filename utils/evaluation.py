import numpy as np
import torch

# ===================================================================
# NumPy -> PyTorch
# 将 pred 和 gt 的类型提示从 np.ndarray 改为 torch.Tensor
# 将 np.sum -> torch.sum, np.log -> torch.log
# ===================================================================
def cal_kl(pred: torch.Tensor, gt: torch.Tensor, eps=1e-12) -> torch.Tensor:
    # 归一化步骤在评估循环中已经完成，这里可以省略以提高效率
    # map1, map2 = pred / (torch.sum(pred) + eps), gt / (torch.sum(gt) + eps)
    
    # 假设输入的 pred 和 gt 已经是归一化（和为1）的概率图
    kld = torch.sum(gt * (torch.log(gt + eps) - torch.log(pred + eps)))
    return kld

# ===================================================================
# NumPy -> PyTorch
# np.minimum -> torch.minimum, np.sum -> torch.sum
# ===================================================================
def cal_sim(pred: torch.Tensor, gt: torch.Tensor, eps=1e-12) -> torch.Tensor:
    # 归一化步骤在评估循环中已经完成，这里可以省略
    # map1, map2 = pred / (torch.sum(pred) + eps), gt / (torch.sum(gt) + eps)
    
    intersection = torch.minimum(pred, gt)
    return torch.sum(intersection)

# ===================================================================
# NumPy -> PyTorch
# 这是一个用PyTorch实现的、高效的向量化版本，取代了原来缓慢的for循环
# ===================================================================
def image_binary_torch(image: torch.Tensor, threshold: float) -> torch.Tensor:
    return (image > threshold).float()

# ===================================================================
# NumPy -> PyTorch
# 所有 np 函数都替换为 torch 对应函数
# ===================================================================
def cal_nss(pred: torch.Tensor, gt: torch.Tensor, eps=1e-12) -> torch.Tensor:
    # 1. 将输入的概率图通过最大值归一化，还原为 [0, 1] 范围的普通图
    # 这样做可以确保即使输入是概率图，也能进行正确的二值化和标准化
    pred_0_1_range = pred / (torch.max(pred) + eps)
    gt_0_1_range = gt / (torch.max(gt) + eps)
    
    # 2. 标准化预测图 (Standardize the prediction map)
    std = torch.std(pred_0_1_range)
    mean = torch.mean(pred_0_1_range)
    smap = (pred_0_1_range - mean) / (std + eps)
    
    # 3. 二值化真值图 (Binarize the ground truth map)
    fixation_map = (gt_0_1_range > 0.1).float()

    # 4. 计算NSS分数
    nss_score = torch.sum(smap * fixation_map) / (torch.sum(fixation_map) + eps)
    
    return nss_score

# ===================================================================
# 这个函数已经是PyTorch版本，无需修改
# ===================================================================
def compute_cls_acc(preds, label):
    pred = torch.max(preds, 1)[1]
    num_correct = (pred == label).sum()
    return float(num_correct) / float(preds.size(0))

# ===================================================================
# 这是一个通用的统计工具类，操作的是普通数字，无需修改
# ===================================================================
class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.cnt = 0.0

    def update(self, val, n=1.0):
        self.val = val
        self.sum += val * n
        self.cnt += n
        if self.cnt == 0:
            self.avg = 1
        else:
            self.avg = self.sum / self.cnt

# ===================================================================
# 这个函数已经是为GPU设计的PyTorch版本，无需修改
# ===================================================================
def intersectionAndUnionGPU(output, target, K, ignore_index=255):
    # 'K' classes, output and target sizes are N or N * L or N * H * W, each value in range 0 to K - 1.
    assert (output.dim() in [1, 2, 3])
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection, bins=K, min=0, max=K - 1)
    area_output = torch.histc(output, bins=K, min=0, max=K - 1)
    area_target = torch.histc(target, bins=K, min=0, max=K - 1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target