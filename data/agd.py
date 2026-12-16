import os
import cv2
from os.path import join as opj
import torch
import random
import numpy as np
from PIL import Image
from torch.utils import data
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

BASE_OBJ = ['lamp', 'armset', 'backrest', 'bathtub', 'bed', 'cabinet_door', 'door', 'drawer', 'garbage',
            'microwave', 'mirror', 'pillow', 'refrigerator', 'screen', 'sink', 'seat', 'stairway', 'table', 'window']

SEEN_AFF = ['light', 'swing_open', 'open', 'pull', 'refrigerate', 'heating', 'lie', 'sit',
            'rest_arm', 'lean_back', 'climb', 'wash', 'drop', 'display', 'lying_on', 'bathe',
            'place', 'reflect_image', 'look_through']


class TrainData(data.Dataset):
    def __init__(self, data_root, divide, image_size=(560, 1120)):
        self.data_root = data_root
        self.train_path = opj(data_root, 'one-shot-' + divide.lower())
        self.image_size = image_size

        self.obj_to_aff_mapping = {
            'lamp': 'light',
            'cabinet_door': 'swing_open',
            'door': 'open',
            'drawer': 'pull',
            'refrigerator': 'refrigerate',
            'microwave': 'heating',
            'bed': 'lie',
            'seat': 'sit',
            'armset': 'rest_arm',
            'backrest': 'lean_back',
            'stairway': 'climb',
            'sink': 'wash',
            'garbage': 'drop',
            'screen': 'display',
            'pillow': 'lying_on',
            'bathtub': 'bathe',
            'table': 'place',
            'mirror': 'reflect_image',
            'window': 'look_through'
        }

        self.img_ann_list = []

        for filename in os.listdir(self.train_path):
            if filename.endswith('.jpg'):
                obj_part_name = os.path.splitext(filename)[0]
                aff_name = self.obj_to_aff_mapping.get(obj_part_name)

                if aff_name:
                    img_path = opj(self.train_path, filename)
                    ann_path = opj(self.train_path, filename.replace('.jpg', '.png'))

                    if os.path.exists(ann_path):
                        self.img_ann_list.append((img_path, ann_path, aff_name))

        num_obj = 19
        assert len(self.img_ann_list) == num_obj, f"Expected {num_obj} samples, but found {len(self.img_ann_list)}"

        self.color_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)

    def __getitem__(self, item):
        img_file, mask_file, aff_name = self.img_ann_list[item]

        img = Image.open(opj(self.train_path, img_file)).convert('RGB')
        ann = Image.open(opj(self.train_path, mask_file)).convert('L')

        if random.random() > 0.5:
            img = TF.hflip(img)
            ann = TF.hflip(ann)

        img = self.color_jitter(img)

        angle = random.uniform(-3.0, 3.0)
        scale = random.uniform(0.95, 1.05)
        img = TF.affine(img, angle=angle, translate=(0, 0), scale=scale, shear=0, interpolation=InterpolationMode.BILINEAR)
        ann = TF.affine(ann, angle=angle, translate=(0, 0), scale=scale, shear=0, interpolation=InterpolationMode.NEAREST)

        img = img.resize(self.image_size[::-1], Image.BILINEAR)
        ann = ann.resize(self.image_size[::-1], Image.NEAREST)

        img = TF.to_tensor(img)
        ann = TF.to_tensor(ann)

        if random.random() < 0.5:
            max_shift = int(self.image_size[1] * 0.2)
            shift = random.randint(-max_shift, max_shift)
            img = torch.roll(img, shifts=shift, dims=2)
            ann = torch.roll(ann, shifts=shift, dims=2)

        ann_np = (ann.numpy()[0] * 255.0).astype(np.uint8)
        ann_np = cv2.GaussianBlur(ann_np, (7, 7), sigmaX=2.0)
        ann_np = ann_np.astype(np.float32) / 255.0
        ann = torch.from_numpy(ann_np).unsqueeze(0)

        img = TF.normalize(img, mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225))

        aff_idx = SEEN_AFF.index(aff_name)

        return img, ann, aff_idx

    def __len__(self):
        return len(self.img_ann_list)


class TestData(data.Dataset):
    def __init__(self, data_root, divide, image_size=(560, 1120)):
        self.data_root = opj(data_root, divide, 'testset')
        self.ego_path = opj(self.data_root, 'egocentric')
        self.mask_path = opj(self.data_root, 'GT')
        self.divide = divide
        self.image_size = image_size
        self.image_list = []

        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))
        ])

        files = os.listdir(self.ego_path)
        for file in files:
            file_path = os.path.join(self.ego_path, file)
            obj_files = os.listdir(file_path)
            for obj_file in obj_files:
                obj_file_path = os.path.join(file_path, obj_file)
                images = os.listdir(obj_file_path)
                for img in images:
                    img_path = os.path.join(obj_file_path, img)
                    mask_path = os.path.join(self.mask_path, file, obj_file, img[:-3] + "png")
                    if os.path.exists(mask_path):
                        self.image_list.append(img_path)

    def __getitem__(self, item):
        image_path = self.image_list[item]
        names = image_path.split("/")
        aff_name, object = names[-3], names[-2]

        image = self.load_img(image_path)
        gt_aff = SEEN_AFF.index(aff_name)
        mask_path = os.path.join(self.mask_path, names[-3], names[-2], names[-1][:-3] + "png")

        return image, gt_aff, object, mask_path

    def load_img(self, path):
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img

    def __len__(self):
        return len(self.image_list)
