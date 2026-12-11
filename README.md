# Panoptic Segmentation

Training code for *Improving CAFuser for Panoptic Segmentation in Adverse Driving Conditions*. The models combine RGB, LiDAR, radar and events from MUSES. The main comparison trains on all 1,500 training scenes for 100,000 updates at a global batch size of 8 and uses all 250 official validation scenes for checkpoint selection and evaluation.

## Installation

The five-scene demo was verified on Ubuntu 22.04 (x86_64) with one NVIDIA RTX A6000, GCC 11, CUDA 11.8, Python 3.9.21 and PyTorch 2.3.1. Start in an empty directory with Git, curl, Conda and the CUDA 11.8 toolkit (`nvcc`) on your path. Run the installation, downloads and inference in the same shell.

```bash
git clone https://github.com/guojiatong/Panoptic-Segmentation.git
cd Panoptic-Segmentation
conda create -n cafuser python=3.9.21 pip -y
conda activate cafuser
export PYTHONNOUSERSITE=1
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"

git clone https://github.com/timbroed/CAFuser.git ../CAFuser
git -C ../CAFuser checkout c8de6af47e05fab751e29ab519e61b3de2817904
git clone https://github.com/timbroed/DGFusion.git ../DGFusion
git -C ../DGFusion checkout cc7f1232c0c667b777c982a7030cce19f5fe524c
export CAFUSER_ROOT="$(cd ../CAFuser && pwd)"
export DGFUSION_ROOT="$(cd ../DGFusion && pwd)"
export DETECTRON2_ROOT="$CAFUSER_ROOT/detectron2"
export ONEFORMER_ROOT="$CAFUSER_ROOT/OneFormer"
git clone https://github.com/facebookresearch/detectron2.git "$DETECTRON2_ROOT"
git -C "$DETECTRON2_ROOT" checkout d1e04565d3bec8719335b88be9e9b961bf3ec464
git clone https://github.com/SHI-Labs/OneFormer.git "$ONEFORMER_ROOT"
git -C "$ONEFORMER_ROOT" checkout 4962ef6a96ffb76a76771bfa3e8b3587f209752b

python -m pip install pip==24.0 setuptools==59.5.0 wheel==0.43.0 ninja==1.11.1.3
python -m pip install --no-deps \
  'https://github.com/SHI-Labs/NATTEN/releases/download/v0.17.1/natten-0.17.1%2Btorch230cu118-cp39-cp39-linux_x86_64.whl'
# The NATTEN release wheel above replaces the old wheel index in CAFuser's requirements.
mkdir -p work
sed '/^-f .*shi-labs\.com\/natten/d' "$CAFUSER_ROOT/requirements.txt" > work/cafuser-requirements.txt
python -m pip install --no-build-isolation -r work/cafuser-requirements.txt \
  opencv-python==4.8.1.78 Pillow==9.5.0 protobuf==3.20.3 tensorboard==2.14.0 sentry-sdk==2.75.0
python -m pip install --no-build-isolation -e "$DETECTRON2_ROOT"
python -m pip install \
  git+https://github.com/cocodataset/panopticapi.git@7bb4655548f98f3fedc07bf37e9040a992b054b0 \
  git+https://github.com/mcordts/cityscapesScripts.git@8b9cba917c6e0a2d12edb0152c49d7343b4f0f1d
(cd "$ONEFORMER_ROOT/oneformer/modeling/pixel_decoder/ops" && sh make.sh)
python -c 'import torch, detectron2._C, MultiScaleDeformableAttention; print(torch.__version__, torch.cuda.is_available())'
```

The last command should print `2.3.1+cu118 True`. The demo uses CAFuser's bundled MUSES sensor loaders. The optional standalone MUSES SDK requires Pillow 10.3, so install it in a separate environment. This Detectron2 revision uses an API available in Pillow 9.5. [CAFuser installation](https://github.com/timbroed/CAFuser/blob/c8de6af47e05fab751e29ab519e61b3de2817904/INSTALL.md) · [MUSES SDK dependencies](https://github.com/timbroed/MUSES/blob/master/requirements.txt)

For the SAM 3 checkpoint, add the vision encoder and the package versions used by the trained adapter. Run these commands from this repository. The training environment keeps the newer timm separate from the base CAFuser installation.

```bash
git clone https://github.com/facebookresearch/sam3.git ../sam3
git -C ../sam3 checkout 931158ed160467ef343b345a2e7d6a413d61ac45
git -C ../sam3 apply "$PWD/models/patches/sam3_torch23.patch"
python -m pip install --no-deps --target "$PWD/work/encoder-packages" \
  timm==1.0.20 safetensors==0.5.3 huggingface-hub==0.34.6 hf-xet==1.1.9
export PYTHONPATH="$PWD/work/encoder-packages:$(cd ../sam3 && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from sam3.model_builder import _create_vit_backbone, _create_vit_neck'
python -m pip check
```

The DINOv3 ConvNeXt-Tiny experiments also use the packages in `work/encoder-packages`. Training requires the corresponding initialization weights. The two released inference checkpoints already contain their trained encoders. [DINOv3 model](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) · [SAM 3](https://github.com/facebookresearch/sam3/tree/931158ed160467ef343b345a2e7d6a413d61ac45)

## Algorithms and learned models

Both models predict a class for every scene region and distinguish individual objects such as cars or pedestrians. The four inputs are the frame camera, LiDAR, radar and the event camera. An encoder extracts multi-scale features for each sensor. Fusion and a OneFormer decoder produce the final panoptic map.

- **CAFuser + depth + radar/event** uses a Swin-Tiny encoder. During training, a depth head learns from sparse projected LiDAR, and two auxiliary heads predict radar and event activity on the camera grid. The radar and event prediction heads supply training losses. Panoptic inference uses the four sensor streams.
- **CAFuser + depth + SAM 3** replaces Swin-Tiny with a fine-tuned SAM 3 vision encoder and a four-scale adapter. Estimated depth features and the predicted condition embedding guide the multi-sensor fusion. The decoder produces a panoptic map from a task prompt without interactive point or box inputs.

The checkpoints below contain the exact model tensors from the best validation PQ in each run. PQ, SQ and RQ are percentages measured on the same 250 official MUSES validation scenes used to select the checkpoint.

| Model | Best update | PQ | SQ | RQ | Inference checkpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| CAFuser + depth + radar/event | 70,000 | 57.21 | 81.16 | 68.98 | [486 MB, Google Drive](https://drive.google.com/file/d/1eKy-cZiosPiYWRlFRz2m4lSRQtYQk2mf/view?usp=drivesdk) |
| CAFuser + depth + SAM 3 | 60,000 | 64.81 | 82.64 | 77.44 | [2.19 GB, Google Drive](https://drive.google.com/file/d/1kRSxfkSLlGq7BMuHKPvmynvRGmudvs1U/view?usp=drivesdk) |

Download both checkpoints from the repository root. The links allow anonymous downloads. The last command should print `OK` for both files. [SHA-256 checksums](examples/checkpoints.sha256)

```bash
mkdir -p weights
curl --fail --location --retry 3 \
  'https://drive.usercontent.google.com/download?id=1eKy-cZiosPiYWRlFRz2m4lSRQtYQk2mf&export=download&confirm=t' \
  --output weights/cafuser-depth-radar-event-best-70k.pth
curl --fail --location --retry 3 \
  'https://drive.usercontent.google.com/download?id=1kRSxfkSLlGq7BMuHKPvmynvRGmudvs1U&export=download&confirm=t' \
  --output weights/cafuser-depth-sam3-best-60k.pth
(cd weights && sha256sum -c ../examples/checkpoints.sha256)
```

## Five official test examples

We sampled five of the 750 official MUSES test scenes with `random.Random(2026).sample(sorted(test_ids), 5)`. The two models see identical scenes. Test ground truth is held by the organizers. The previews below show predictions. Their colors indicate semantic classes and vary slightly between instances of the same thing class.

![Predicted panoptic masks for both CAFuser models on five MUSES test scenes](examples/preview.png)

Obtain the five `*_trainvaltest.zip` packages for `frame_camera`, `lidar`, `radar`, `event_camera` and `gnss` from ETH Zurich. Extract them into the same parent directory. Each archive includes `meta.json` and `calib.json`. Set `MUSES_ROOT` to the resulting `muses/` directory. The five scene IDs and the paths in `meta.json` identify the required files under each sensor's `test/` folder. [MUSES packages](https://muses.ethz.ch/MUSES_packages/) · [Official extraction instructions](https://muses.ethz.ch/MUSES_packages/README.md) · [Five scene IDs](examples/test_scenes.txt)

Section 2.3 of the MUSES agreement reserves distribution of sensor imagery to ETH and permits sharing predictions. [MUSES license](https://github.com/timbroed/MUSES/blob/master/License.pdf) · [Full-resolution predictions](examples/predictions/)

Set your dataset path once. To view the five original camera images beside both published predictions, generate a local contact sheet. This command needs only Pillow and your MUSES files.

```bash
export MUSES_ROOT=/path/to/muses
python examples/compare.py --muses-root "$MUSES_ROOT" --output outputs/five-scenes.png
```

Run each checkpoint on the same five scenes using an empty output directory for each model. Set the CPU thread counts and cuDNN mode before launching Python to reproduce the reference files. Different numerical settings can change a small number of pixels.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_CUDNN_V8_API_DISABLED=1
python predict.py --model radar-event --muses-root "$MUSES_ROOT" \
  --checkpoint weights/cafuser-depth-radar-event-best-70k.pth \
  --work-dir work/demo-radar-event --output outputs/demo-radar-event
python predict.py --model sam3 --muses-root "$MUSES_ROOT" \
  --checkpoint weights/cafuser-depth-sam3-best-60k.pth \
  --work-dir work/demo-sam3 --output outputs/demo-sam3
```

At startup, CAFuser also checks for optional training datasets, so a five-scene installation can print warnings about empty DELIVER splits. Each run writes a `*_panoptic.png` with RGB-encoded segment IDs (`R + 256G + 65536B`), a human-readable `*_preview.png`, and `predictions.json` with class IDs, class names and areas in pixels. ID 0 represents void. [Inference entry point](predict.py)

Compare your results with the published files. Both commands returned exit status 0 with no output on the verified RTX A6000 setup. Together they compare ten full-resolution panoptic maps, ten previews and two JSON files byte for byte.

```bash
diff -qr examples/predictions/radar-event outputs/demo-radar-event
diff -qr examples/predictions/sam3 outputs/demo-sam3
```

## Training data and initialization

Set `DETECTRON2_DATASETS` to the parent of the `muses/` directory containing the four sensor streams, metadata and panoptic annotations. Rebuild the split files locally using the original weather and lighting stratification with seed 2026. The 100k trainers evaluate the union of these files. Earlier sensor experiments use the partitions individually. [MUSES dataset and SDK](https://github.com/timbroed/MUSES)

```bash
export DETECTRON2_DATASETS=/path/to/datasets
export MUSES_ROOT="$DETECTRON2_DATASETS/muses"
export SPLITS="$PWD/work/splits"
python utils/create_muses_split.py --muses-root "$MUSES_ROOT" --output "$SPLITS"
export SWIN_WEIGHTS=/path/to/swin_tiny_patch4_window7_224_22k.pkl
```

Supply the ImageNet-22K Swin-T initializer, DINOv3 safetensors, or approved Meta `sam3.pt` file for the selected backbone. Datasets, teacher caches and model weights stay in your local storage. [CAFuser initialization](https://github.com/timbroed/CAFuser)

## Experiments

| Family | Configurations |
| --- | --- |
| Four-sensor CAFuser | [Swin-T, DINOv3, fine-tuned SAM 3, frozen SAM 3](config/cafuser/) |
| Depth-guided CAFuser | [Swin-T, DINOv3, SAM 3, radar/event supervision, boundary loss, focal frequency loss and experimental query distillation](config/depth/) |
| Fusion ablations | [PPM at res4 or res5, spatial or nonspatial FiLM](config/fusion/) |
| Source pretraining | [DELIVER and KITTI-360 source schedules and MUSES transfer](config/pretraining/) |
| Earlier sensor experiments | [RGB-only, RGB–LiDAR, four-sensor DINOv3 and plateau-schedule replicas](config/legacy/) |
| Continuations | [SAM 3 continuation trainers, including the three-GPU global-batch-8 implementation](config/continuations/) |

The YAML files contain the saved Detectron2 settings with portable weight and output paths. Each recipe selects its trainer and model modifications. Fresh depth-guided runs use the spatial fusion fix. To reproduce an older experiment's recorded fusion implementation, pass `--as-trained-fusion` for that work directory. For checkpoint continuation, use the same recipe and fusion implementation that produced the checkpoint.

## Run commands

From the repository root, list configurations or prepare one without starting training.

```bash
python main_config.py --list
python main_config.py --config config/cafuser/swin_t.yaml --work-dir work/swin --prepare-only
```

Train the CAFuser Swin-T baseline on two visible GPUs. The native trainer arguments follow `--`.

```bash
CUDA_VISIBLE_DEVICES=0,1 python main_config.py \
  --config config/cafuser/swin_t.yaml --work-dir work/swin -- \
  --weights "$SWIN_WEIGHTS" --splits "$SPLITS" --output work/results/swin
```

Train with auxiliary depth, radar and event supervision.

```bash
CUDA_VISIBLE_DEVICES=0,1 python main_config.py \
  --config config/depth/radar_event.yaml --work-dir work/radar-event -- \
  --weights "$SWIN_WEIGHTS" --splits "$SPLITS" --output work/results/radar-event
```

The primary trainers accept `--preflight` with a separate output directory and `--resume` with an existing training output. They log training and validation loss every 1,000 updates, evaluate PQ every 10,000 and retain the best and latest checkpoints. The early ablation trainers use `--backbone-weights`. The recipe index records the original GPU counts and flags. [Recipe index](config/recipes.json)

For Grid Engine, submit from the repository root with the training environment active. The general launcher defaults to two L40S GPUs for 24 hours. The original scheduler and lab launchers are included for users with the corresponding directory layout. [Launchers](experiment/launchers/)

```bash
qsub -cwd -V -P YOUR_PROJECT -q YOUR_QUEUE experiment/launchers/muses.qsub \
  --config config/cafuser/swin_t.yaml --work-dir work/swin -- \
  --weights "$SWIN_WEIGHTS" --splits "$SPLITS" --output work/results/swin
```

### Joint source pretraining and MUSES transfer

The source stage alternates DELIVER and KITTI-360 batches through a shared encoder with dataset-specific semantic heads. Fine-tuning transfers the backbone to MUSES. Run these commands from the repository root in the training environment. [DELIVER paper](https://arxiv.org/abs/2303.01480) · [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)

```bash
python main_config.py --config config/pretraining/muses_transfer.yaml --work-dir work/joint --prepare-only
source "$PWD/work/joint/activate.sh"
python "$JOINT_WORK/prepare_imagenet.py"
python "$JOINT_WORK/prepare_deliver.py" --work "$JOINT_WORK"
python "$JOINT_WORK/prepare_kitti.py" --stage all
python utils/create_muses_split.py --muses-root "$MUSES_ROOT" --output "$JOINT_WORK/reference/splits"
python "$JOINT_WORK/pretrain_joint.py" --mode train --output "$JOINT_WORK/runs/source20k"
python main_config.py --config config/pretraining/muses_transfer.yaml --work-dir "$JOINT_WORK" -- \
  --output "$JOINT_WORK/runs/muses100k"
```

The optional 20k-to-100k source continuation has its own training script under `extensions/source_100k/`. After the 20k source stage, `make_plan.py --source-run "$JOINT_WORK/runs/source20k"` records checksums for your local source artifacts.

### Distillation

The experimental student uses class KL divergence and mask BCE from a frozen 60k SAM 3 teacher. Prepare separate teacher and student work directories. The cache script expects the teacher workspace at `teacher/` within the student workspace, with the original trained configuration at `teacher/run/config.yaml` and the trained checkpoint at `teacher/model_60k.pth`. The native launcher generates and verifies two cache shards before starting the student. [Teacher cache generator](experiment/depth_distillation/cache_dgfusion_teacher.py) · [Distillation launcher](experiment/launchers/depth_kd/run_dgfusion_distillation.qsub)

## Repository structure

```text
main_config.py   Select a configuration and launch its trainer
config/          Resolved training settings, source schedules and recipe index
experiment/      Training scripts, source pretraining and job launchers
models/          Backbone adapters, auxiliary heads and upstream model patches
predict.py       Run a trained model on the five official test examples
examples/        Test scene IDs, checkpoint checksums and model predictions
utils/           Split preparation and original patch tooling
tests/           Model, checkpoint, loss and preflight checks
licenses/        License notices for the upstream model code
```

## References and attribution

CAFuser, DGFusion and MUSES were developed by Brödermann and colleagues. The panoptic decoder follows OneFormer. CAFuser adaptations retain the upstream MIT license. DGFusion-derived model changes are distributed under CC BY-NC-SA 4.0. [CAFuser](https://doi.org/10.1109/LRA.2025.3536218) · [DGFusion](https://doi.org/10.1109/LRA.2026.3656789) · [MUSES](https://arxiv.org/abs/2401.12761) · [OneFormer](https://github.com/SHI-Labs/OneFormer) · [License notices](licenses/)

The context and auxiliary-loss experiments draw on PSPNet, FiLM and focal frequency loss. The top-level configuration, experiment directory and command examples follow the organization of Online Continual Learning. [PSPNet](https://github.com/hszhao/PSPNet) · [FiLM](https://github.com/ethanjperez/film) · [Focal Frequency Loss](https://github.com/EndlessSora/focal-frequency-loss) · [Online Continual Learning](https://github.com/RaptorMai/online-continual-learning)
