import os
import sys
import time
import logging
import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from models.panoaffordancenet import Net as model
from utils.viz import viz_pred_test

from utils.util import set_seed, process_gt
from utils.evaluation import cal_kl, cal_sim, cal_nss

parser = argparse.ArgumentParser()
parser.add_argument('--data_root', type=str, default='dataset5')
parser.add_argument('--model_file', type=str, default=' ')
parser.add_argument('--save_path', type=str, default='/save_preds')
parser.add_argument('--divide', type=str, default='hard')
parser.add_argument('--image_h', type=int, default=560)
parser.add_argument('--image_w', type=int, default=1120)
parser.add_argument('--test_batch_size', type=int, default=1)
parser.add_argument('--test_num_workers', type=int, default=8)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--viz', action='store_true', default=True)

args = parser.parse_args()

if args.viz and not os.path.exists(args.save_path):
    os.makedirs(args.save_path, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
logger = logging.getLogger()
logger.info("\n".join([f"{k}={v}" for k, v in vars(args).items()]))

if __name__ == '__main__':
    set_seed(seed=321)

    from data.agd import TestData, SEEN_AFF
    args.class_names = SEEN_AFF

    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")

    gt_path = os.path.join(args.data_root, f"{args.divide}_gt_{args.image_h}x{args.image_w}.pth")
    if not os.path.exists(gt_path):
        logger.info(f"未找到预处理GT文件 {gt_path}。现在开始创建...")
        process_gt(args)

    GT_masks = torch.load(gt_path)
    logger.info(f"成功从 {gt_path} 加载预处理GT文件")

    testset = TestData(
        data_root=args.data_root,
        divide=args.divide,
        image_size=(args.image_h, args.image_w)
    )
    TestLoader = torch.utils.data.DataLoader(
        dataset=testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.test_num_workers,
        pin_memory=True
    )

    gpu_ids = [int(id) for id in args.gpu.split(',')]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用 GPUs: {gpu_ids}，主设备: {device}")

    model = model(args, 768, 512)
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
    model.to(device)

    assert os.path.exists(args.model_file), f"模型文件未找到: {args.model_file}"
    state_dict = torch.load(args.model_file, map_location=device)['model_state_dict']

    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)

    logger.info(f"成功从 {args.model_file} 加载模型权重")
    model.eval()

    KLs, SIM, NSS = [], [], []
    with torch.no_grad():
        for step, (image, gt_aff, object, mask_path) in enumerate(tqdm(TestLoader, desc="Testing")):
            image = image.to(device)

            ego_pred = model(image, gt_aff=gt_aff)

            path = mask_path[0]
            parts = path.split(os.sep)
            key = f"{parts[-3]}_{parts[-2]}_{parts[-1]}"

            gt_mask_np = GT_masks.get(key)
            if gt_mask_np is None:
                logger.warning(f"GT key not found for {key}, skipping.")
                continue

            pred_single = ego_pred.squeeze()
            pred_single = torch.clamp(pred_single, min=0.0)
            pred_single = pred_single / (pred_single.sum() + 1e-8)

            gt_mask = torch.from_numpy(gt_mask_np.astype(np.float32)).to(device)
            gt_mask = gt_mask / (gt_mask.sum() + 1e-8)

            kld = cal_kl(pred_single, gt_mask).item()
            sim = cal_sim(pred_single, gt_mask).item()
            nss = cal_nss(pred_single, gt_mask).item()
            KLs.append(kld); SIM.append(sim); NSS.append(nss)

            if args.viz:
                img_name = key.replace('.png', '').replace('.jpg', '')
                pred_for_viz = pred_single.cpu().numpy()
                min_val = pred_for_viz.min()
                max_val = pred_for_viz.max()
                pred_for_viz = (pred_for_viz - min_val) / (max_val - min_val + 1e-8)

                viz_pred_test(args, image[0], pred_for_viz, gt_mask_np, args.class_names, gt_aff[0], img_name)

    if len(KLs) > 0:
        mKLD, mSIM, mNSS = np.mean(KLs), np.mean(SIM), np.mean(NSS)
        logger.info(f"--- 在 {args.divide} 测试集上的最终结果 ---")
        logger.info(f"总计评估样本数: {len(KLs)}")
        logger.info(f"mKLD = {mKLD:.3f}")
        logger.info(f"mSIM = {mSIM:.3f}")
        logger.info(f"mNSS = {mNSS:.3f}")
    else:
        logger.info("没有样本被评估。")
