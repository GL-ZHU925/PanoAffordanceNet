<!-- <div align="center">
  <h1><strong>PanoAffordanceNet:<strong></h1>
  <h2><strong>Towards Holistic Affordance Grounding in 360° Indoor Environments<strong></h2>
</div> -->


<div align="center">

# PanoAffordanceNet:
## Towards Holistic Affordance Grounding in 360° Indoor Environments




</div>


## 🖼️ Teaser

<p align="center">
  <img src="./assets/teaser.jpg" alt="PanoAffordanceNet Teaser" width="85%">
</p>


## 📖 Introduction

> **This work initiates the study of Holistic Affordance Grounding in 360° Indoor Environments.** Embodied agents require global awareness for their 360° action space, yet current affordance research remains limited to object-centric, perspective views. To bridge this gap, we introduce a new task of **holistic affordance grounding in 360° indoor environments**, shifting the paradigm from isolated object-level understanding toward holistic scene-level reasoning, and propose **PanoAffordanceNet** as a solid baseline for scene-level perception in embodied intelligence.

---

## Requirements

We run in the following environment:

- A NVIDIA GeForce RTX 3090
- python(3.12.4)
- torch(2.3.1)
- CUDA(11.8)

```bash
pip install -r requirements.txt
```

## Train and Test

Run following commands to start training or testing:

```bash
python train.py --data_root <PATH_TO_DATA>
python test.py --data_root <PATH_TO_DATA> --model_file <PATH_TO_MODEL>
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhu2026panoaffordancenet,
  title={PanoAffordanceNet: Towards Holistic Affordance Grounding in 360{\deg} Indoor Environments},
  author={Zhu, Guoliang and Jia, Wanjun and Shao, Caoyang and Zhang, Yuheng and Li, Zhiyong and Yang, Kailun},
  booktitle={2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={12749--12756},
  year={2026},
  doi={10.1109/iros61738.2026.11777530}
}
```

---

## Acknowledgements

We would like to express our solemn gratitude to the following for their excellent work for providing us with valuable inspiration or contributions: [CLIP](https://github.com/openai/CLIP), [DINOv2](https://github.com/facebookresearch/dinov2), [OOAL](https://github.com/Reagan1311/OOAL).

## ✉️ Contact

For any inquiries or potential collaborations, please open an issue or contact:
`zhuzhuxia@hnu.edu.cn`
