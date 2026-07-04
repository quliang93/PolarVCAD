# PolarVCAD

Circular Accessible Depth (CAD) is a lightweight traversability representation for autonomous navigation: instead of building a dense occupancy grid or relying on predefined obstacle categories, it directly estimates, along each direction around the ego vehicle, how far the vehicle can travel before hitting an obstacle. CAD was originally computed from LiDAR. **PolarVCAD** predicts it from surround-view cameras alone. It represents CAD natively in a polar BEV grid and uses the per-grid **height** — supervised from LiDAR only at training time — as a geometric prior to guide the PV-to-BEV view transformation, making the 2D-to-3D projection well-posed without any LiDAR input at inference time.

**_Performance of PolarVCAD on nuScenes-CAD Benchmark_**

<p align="center">
  <img src="assets/scene-0332_pvbevheight.gif" width="90%">
</p>

## Contents

1. [Environment Setup](#environment-setup)
2. [Dataset Preparation](#dataset-preparation)
3. [Training](#training)
4. [Evaluation](#evaluation)
5. [Visualization](#visualization)
6. [Acknowledgements](#acknowledgements)

## Environment Setup

We test PolarVCAD with Python 3.8, PyTorch 1.10.0, and CUDA 11.3. We recommend using [Anaconda](https://www.anaconda.com/) to set up the environment.

### Step 1: Create conda environment

```bash
conda create -n polarvcad python=3.8 -y
conda activate polarvcad
```

### Step 2: Install PyTorch

```bash
pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
```

### Step 3: Install dependencies

```bash
pip install efficientnet-pytorch==0.7.0  # NOTE: 0.7.0 is required; 0.7.1 changes padding behavior and breaks reproduction
pip install nuscenes-devkit==1.1.11
pip install pyquaternion==0.9.9
pip install fvcore==0.1.5.post20221221
pip install tensorboardX==2.6
pip install dropblock==0.3.0
pip install opencv-python==4.12.0.88
pip install Pillow==10.4.0
pip install numpy==1.24.4
pip install tqdm
```

> **Important:** `efficientnet-pytorch` must be pinned to **0.7.0**. Version 0.7.1 introduces a change in `Conv2dStaticSamePadding` that silently alters the padding layout, leading to degraded inference results when loading weights trained under 0.7.0.

## Dataset Preparation

PolarVCAD is trained and evaluated on the **nuScenes-CAD** benchmark, which extends the [nuScenes](https://www.nuscenes.org/) dataset with Circular Accessible Depth (CAD) labels — $N_{\phi}$ radial accessible depths per sample, covering 360° around the ego vehicle with a maximum range of 20 m.

### Step 1: Download nuScenes

Download the **Full dataset (v1.0)** from the [nuScenes website](https://www.nuscenes.org/nuscenes#download) (including `trainval` metadata, camera images, and LiDAR segmentation). Organize as follows:

```
data/
├── trainval/
│   ├── samples/          # keyframe camera & LiDAR
│   ├── sweeps/           # intermediate frames
│   ├── lidarseg/         # per-point semantic labels
│   ├── maps/
│   └── v1.0-trainval/    # metadata JSONs
```

### Step 2: Download nuScenes-CAD labels

Download the CAD labels from the [CAD_LABEL.zip](https://drive.google.com/file/d/1W64T4RdQUGZPSHlWi3tkUPqgZdRydJvT/view?usp=sharing) and place them alongside the nuScenes data:

```
data/
├── trainval/
│   └── ...
├── CAD_LABEL/
│   ├── label/            # 34,149 binary files (.data), N_phi × float64 per sample
│   ├── canvas/           # BEV semantic maps for visualization (200×200 px)
│   └── render/           # rendered CAD ground-truth overlays
```

Each `.data` file is named by the nuScenes `sample_token` and stores an $N_{\phi}$-dimensional vector of accessible depths in metres.

### Step 3: Verify paths

The default data paths are configured in `utils/config.py`:

```python
_C.DATASET.DATAROOT = './data/trainval'
_C.DATASET.LABEL    = './data/CAD_LABEL/'
```

Adjust these if your data is located elsewhere.

## Training

We train PolarVCAD with DDP on multi-GPU. The default configuration trains for 250 epochs with AdamW optimizer and StepLR scheduler.

```bash
# 4-GPU training (adjust CUDA_VISIBLE_DEVICES and nproc_per_node as needed)
export CUDA_VISIBLE_DEVICES=0,1,2,3
torchrun --nnodes=1 --nproc_per_node=4 train_ddp.py
```

Or simply use the provided launch script:

```bash
bash launch_ddp_training.sh
```

Checkpoints are saved to `checkpoints/PolarVCAD/` every 10 validation epochs. The best checkpoint is selected by the lowest validation MAE.

## Evaluation

Download the pre-trained checkpoint [polarvcad_effb4_224x480.pth](https://drive.google.com/file/d/1ZRTf9ITOwRp8-J5YEuwPSPsWRE4NQTs-/view?usp=sharing) and place it under `checkpoints/`:

```
checkpoints/
└── polarvcad_effb4_224x480.pth
```

| Method | MAE (m) $\downarrow$ | Accuracy (%) $\uparrow$ | Params (M) |
|:---:|:---:|:---:|:---:|
| PolarVCAD | **0.609** | **80.02** | 17.82 |

To evaluate:

```bash
python validate.py
```

The script loads `checkpoints/polarvcad_effb4_224x480.pth` by default and reports MAE (m) and Accuracy on the nuScenes-CAD validation set (6,019 samples).

## Visualization

To generate BEV renders and perspective-view (PV) projection overlays:

```bash
# quick test on 10 samples
python visualize_pred_projection.py --limit 10

# full validation set
python visualize_pred_projection.py --limit 0
```

Results are saved to `val_results/bev_render/` and `val_results/pv_projection/`, keyed by nuScenes `sample_token`.

Example output (PV projection on the left, BEV render on the right):

<p align="center">
  <img src="assets/demo_pv_bev.png" width="100%">
</p>

## Acknowledgements

Many thanks to the following open-source projects:

- [PolarBEV](https://github.com/SuperZ-Liu/PolarBEV)
- [CADLabeler](https://github.com/BruceXSK/CADLabeler)