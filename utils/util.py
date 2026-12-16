import cv2
import os
import random
import torch
import numpy as np
from PIL import Image
from matplotlib import cm


from tqdm import tqdm

def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def process_gt(args):
    gt_path = os.path.join(args.data_root, f"{args.divide}_gt_{args.image_h}x{args.image_w}.pth")
    print(f"Pre-processed GT file not found. Generating it at: {gt_path}")
    
    if not os.path.exists(args.mask_root):
        print(f"错误：找不到GT掩码的源目录 {args.mask_root}，程序退出。")
        exit()

    # 1. 收集所有图片路径
    all_image_paths = []
    for file in sorted(os.listdir(args.mask_root)):
        file_path = os.path.join(args.mask_root, file)
        if not os.path.isdir(file_path): continue
        for obj in sorted(os.listdir(file_path)):
            obj_path = os.path.join(file_path, obj)
            if not os.path.isdir(obj_path): continue
            for img_name in sorted(os.listdir(obj_path)):
                all_image_paths.append(os.path.join(obj_path, img_name))
    
    # 2. 遍历路径，处理图片并存入字典
    gt_dict = {}
    for img_path in tqdm(all_image_paths, desc=f"Generating {args.divide}_gt.pth"):
        mask = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue    
        # 【核心修改】在这里直接进行缩放！使用train.py中定义的image_w和image_h
        # resized_mask = cv2.resize(mask, (args.image_w, args.image_h), interpolation=cv2.INTER_AREA)   
        resized_mask = cv2.resize(mask, (args.image_w, args.image_h), interpolation=cv2.INTER_NEAREST)

        # 从路径中提取key
        parts = img_path.split(os.sep)
        key = f"{parts[-3]}_{parts[-2]}_{parts[-1]}"
        
        # 存为uint8以节省空间，完全不影响精度
        gt_dict[key] = resized_mask.astype(np.uint8)

    # 3. 保存文件
    torch.save(gt_dict, gt_path)
    print("Generation complete.")

# def process_gt(args):
#     assert args.divide in ["Seen", "Unseen"], "The divide argument should be Seen or Unseen"
#     files = os.listdir(args.mask_root)
#     dict_1 = {}
#     for file in files:
#         file_path = os.path.join(args.mask_root, file)
#         objs = os.listdir(file_path)
#         for obj in objs:
#             obj_path = os.path.join(file_path, obj)
#             images = os.listdir(obj_path)
#             for img in images:
#                 img_path = os.path.join(obj_path, img)
#                 mask = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#                 key = file + "_" + obj + "_" + img
#                 dict_1[key] = mask

#     torch.save(dict_1, args.divide + "_gt.t7")


    

def normalize_map(atten_map, crop_size):
    # atten_map = cv2.resize(atten_map, dsize=(2240, 1120))
    atten_map = cv2.resize(atten_map, dsize=(1120, 560))
    min_val = np.min(atten_map)
    max_val = np.max(atten_map)
    atten_norm = (atten_map - min_val) / (max_val - min_val + 1e-10)
    return atten_norm


def get_optimizer(model, args):
    # AdamW 会自动为每个需要训练的参数调整学习率
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), # 这是一个更简洁的获取可训练参数的方法
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    # 学习率调度器保持不变，继续使用余弦退火
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)
    return optimizer, scheduler


# def get_optimizer(model, args):
#     lr = args.lr
#     weight_list = []
#     for name, value in model.named_parameters():
#         if value.requires_grad:
#             weight_list.append(value)

#     optimizer = torch.optim.SGD([{'params': weight_list,
#                                   'lr': lr}],
#                                 momentum=args.momentum,
#                                 weight_decay=args.weight_decay,
#                                 nesterov=True)

#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)
    # return optimizer, scheduler


def overlay_mask(img: Image.Image, mask: Image.Image, colormap: str = "jet", alpha: float = 0.7) -> Image.Image:
    if not isinstance(img, Image.Image) or not isinstance(mask, Image.Image):
        raise TypeError("img and mask arguments need to be PIL.Image")

    if not isinstance(alpha, float) or alpha < 0 or alpha >= 1:
        raise ValueError("alpha argument is expected to be of type float between 0 and 1")

    cmap = cm.get_cmap(colormap)
 
    # Resize mask and apply colormap
    overlay = mask.resize(img.size, resample=Image.BICUBIC)
    overlay = (255 * cmap(np.asarray(overlay) ** 2)[:, :, :3]).astype(np.uint8)
    # Overlay the image with the mask
    overlayed_img = Image.fromarray((alpha * np.asarray(img) + (1 - alpha) * overlay).astype(np.uint8))

    return overlayed_img



# import cv2
# import os
# import random
# import torch
# import numpy as np
# from PIL import Image
# from matplotlib import cm


# def set_seed(seed=0):
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     random.seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False


# def process_gt(args):
#     assert args.divide in ["Seen", "Unseen"], "The divide argument should be Seen or Unseen"
#     files = os.listdir(args.mask_root)
#     dict_1 = {}
#     for file in files:
#         file_path = os.path.join(args.mask_root, file)
#         objs = os.listdir(file_path)
#         for obj in objs:
#             obj_path = os.path.join(file_path, obj)
#             images = os.listdir(obj_path)
#             for img in images:
#                 img_path = os.path.join(obj_path, img)
#                 mask = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#                 key = file + "_" + obj + "_" + img
#                 dict_1[key] = mask

#     torch.save(dict_1, args.divide + "_gt.t7")


# def normalize_map(atten_map, crop_size):
#     #atten_map = cv2.resize(atten_map, dsize=(crop_size, crop_size))
#     min_val = np.min(atten_map)
#     max_val = np.max(atten_map)
#     atten_norm = (atten_map - min_val) / (max_val - min_val + 1e-10)
#     return atten_norm


# def get_optimizer(model, args):
#     lr = args.lr
#     weight_list = []
#     for name, value in model.named_parameters():
#         if value.requires_grad:
#             weight_list.append(value)

#     optimizer = torch.optim.SGD([{'params': weight_list,
#                                   'lr': lr}],
#                                 momentum=args.momentum,
#                                 weight_decay=args.weight_decay,
#                                 nesterov=True)

#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)
#     return optimizer, scheduler


# def overlay_mask(img: Image.Image, mask: Image.Image, colormap: str = "jet", alpha: float = 0.7) -> Image.Image:
#     if not isinstance(img, Image.Image) or not isinstance(mask, Image.Image):
#         raise TypeError("img and mask arguments need to be PIL.Image")

#     if not isinstance(alpha, float) or alpha < 0 or alpha >= 1:
#         raise ValueError("alpha argument is expected to be of type float between 0 and 1")

#     cmap = cm.get_cmap(colormap)
#     # Resize mask and apply colormap
#     overlay = mask.resize(img.size, resample=Image.BICUBIC)
#     overlay = (255 * cmap(np.asarray(overlay) ** 2)[:, :, :3]).astype(np.uint8)
#     # Overlay the image with the mask
#     overlayed_img = Image.fromarray((alpha * np.asarray(img) + (1 - alpha) * overlay).astype(np.uint8))

#     return overlayed_img
