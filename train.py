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
from torch.utils.tensorboard import SummaryWriter

from models.panoaffordancenet import Net as model
from utils.util import set_seed, get_optimizer, process_gt
from utils.evaluation import cal_kl, cal_sim, cal_nss

parser = argparse.ArgumentParser()
parser.add_argument('--data_root', type=str, default='/dataset')
parser.add_argument('--save_root', type=str, default=' ')
parser.add_argument('--divide', type=str, default='hard')
parser.add_argument('--image_h', type=int, default=560)
parser.add_argument('--image_w', type=int, default=1120)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--iters', type=int, default=20000)
parser.add_argument('--lr', type=float, default=0.00001)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--show_step', type=int, default=100)
parser.add_argument('--eval_step', type=int, default=1000)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--viz', action='store_true', default=False)
parser.add_argument("--test_batch_size", type=int, default=4)
parser.add_argument('--test_num_workers', type=int, default=8)

args = parser.parse_args()

time_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(time.time()))
args.save_path = os.path.join(args.save_root, time_str)
os.makedirs(args.save_path, exist_ok=True)
logger = logging.getLogger()
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(os.path.join(args.save_path, 'run.log'))
file_handler.setFormatter(logging.Formatter('%(message)s'))
logger.addHandler(file_handler)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter('%(message)s'))
logger.addHandler(stream_handler)
logger.info("\n".join([f"{k}={v}" for k, v in vars(args).items()]))

if __name__ == '__main__':
    set_seed(seed=321)

    from data.agd import TrainData, TestData, SEEN_AFF
    args.class_names = SEEN_AFF

    trainset = TrainData(
        data_root=args.data_root,
        divide=args.divide,
        image_size=(args.image_h, args.image_w)
    )
    TrainLoader = torch.utils.data.DataLoader(
        dataset=trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    args.mask_root = os.path.join(args.data_root, args.divide, "testset", "GT")

    gt_path = os.path.join(args.data_root, f"{args.divide}_gt_{args.image_h}x{args.image_w}.pth")
    if not os.path.exists(gt_path):
        process_gt(args)

    GT_masks = torch.load(gt_path)
    logger.info(f"Successfully loaded pre-processed GT file from {gt_path}")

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

    writer = SummaryWriter(log_dir=args.save_path)
    gpu_ids = [int(id) for id in args.gpu.split(',')]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using GPUs: {gpu_ids} with main device: {device}")

    model = model(args, 768, 512)
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
    model.to(device)
    model.train()
    optimizer, scheduler = get_optimizer(model, args)

    best_kld = 1000
    total_iter = 0
    logger.info('Training begin!')
    train_iterator = iter(TrainLoader)

    while total_iter < args.iters:
        try:
            img, ann_single_mask, ann_idx = next(train_iterator)
        except StopIteration:
            train_iterator = iter(TrainLoader)
            img, ann_single_mask, ann_idx = next(train_iterator)

        img = img.to(device)
        ann_single_mask = ann_single_mask.float().to(device)
        if ann_single_mask.max() > 1.5:
            ann_single_mask = ann_single_mask / 255.0
        ann_idx = ann_idx.to(device)
        batch_size = img.size(0)
        num_classes = len(args.class_names)
        height, width = ann_single_mask.shape[-2:]
        label = torch.zeros(batch_size, num_classes, height, width, device=device)
        label.scatter_(1, ann_idx.view(-1, 1, 1, 1).expand_as(ann_single_mask), ann_single_mask)
        pred, loss_dict = model(img, label=label)
        loss = sum(v.mean() for v in loss_dict.values())
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()

        if (total_iter + 1) % args.show_step == 0:
            log_str = f'iters: {total_iter + 1}/{args.iters} | '
            log_str += ' | '.join([f'{k}: {v.mean().item():.4f}' for k, v in loss_dict.items()])
            log_str += f' | lr {scheduler.get_last_lr()[0]:.6f}'
            logger.info(log_str)

        for k, v in loss_dict.items():
            writer.add_scalar(f"training_{k}", v.mean().item(), total_iter)

        total_iter += 1

        if (total_iter + 1) % args.eval_step == 0:
            KLs, SIM, NSS = [], [], []
            model.eval()
            with torch.no_grad():
                for step, (image, gt_aff, object, mask_path) in enumerate(tqdm(TestLoader, desc=f"Evaluating at Iter {total_iter}")):
                    image = image.to(device)

                    ego_pred = model(image, gt_aff=gt_aff)

                    for i in range(image.size(0)):
                        path = mask_path[i]
                        parts = path.split(os.sep)
                        key = f"{parts[-3]}_{parts[-2]}_{parts[-1]}"

                        gt_mask_np = GT_masks.get(key)
                        if gt_mask_np is None:
                            logger.warning(f"Warning: Key '{key}' not found in pre-processed GTs. Skipping.")
                            continue

                        gt_mask = torch.from_numpy(gt_mask_np.astype(np.float32)).to(device) / 255.0

                        pred_single = torch.clamp(ego_pred[i].squeeze(), min=0.0)
                        pred_single = pred_single / (pred_single.sum() + 1e-8)

                        gt_mask = gt_mask / (gt_mask.sum() + 1e-8)

                        kld = cal_kl(pred_single, gt_mask).item()
                        sim = cal_sim(pred_single, gt_mask).item()
                        nss = cal_nss(pred_single, gt_mask).item()
                        KLs.append(kld); SIM.append(sim); NSS.append(nss)

            if len(KLs) > 0:
                mKLD, mSIM, mNSS = np.mean(KLs), np.mean(SIM), np.mean(NSS)
                logger.info(f"iter={total_iter} | {args.divide}: mKLD={mKLD:.3f} mSIM={mSIM:.3f} mNSS={mNSS:.3f} bestKLD={best_kld:.3f}")

                if mKLD < best_kld:
                    best_kld = mKLD
                    model_name = f'best_model_{total_iter}_{mKLD:.3f}_{mSIM:.3f}_{mNSS:.3f}.pth'
                    model_state_to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                    torch.save({
                        'iter': total_iter,
                        'model_state_dict': model_state_to_save,
                        'optimizer_state_dict': optimizer.state_dict()
                    }, os.path.join(args.save_path, model_name))

            model.train()

    logger.info("Training finished.")
