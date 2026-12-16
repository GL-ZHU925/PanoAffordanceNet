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

## 🚀 Coming Soon

- [ ] Release the **360-AGD** dataset.
- [ ] Release **PanoAffordanceNet** model architecture and training code.
---

## Acknowledgements

We would like to express our solemn gratitude to the following for their excellent work for providing us with valuable inspiration or contributions: [LOCATE](https://github.com/Reagan1311/LOCATE), [CLIP](https://github.com/openai/CLIP), [DINO V2](https://github.com/facebookresearch/dinov2), [WSMA](https://github.com/xulingjing88/WSMA).

## ✉️ Contact

For any inquiries or potential collaborations, please open an issue or contact:
`zhuzhuxia@hnu.edu.cn`
