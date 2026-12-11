# Panoptic Segmentation

Run two CAFuser models on five official MUSES test scenes using RGB, LiDAR, radar, and events. The Swin-T variant adds depth, radar, and event supervision during training. The SAM 3 variant uses a fine-tuned SAM 3 encoder with depth-guided fusion.

## 0. Repository Structure

```text
predict.py       Run inference on the five MUSES test scenes
examples/        Scene IDs, checkpoint checksums, and reference predictions
main_config.py   Launch training from a configuration
config/          Training configurations
experiment/      Training scripts and job launchers
models/          Backbone adapters, auxiliary heads, and upstream patches
utils/           Dataset split preparation and other utilities
tests/           Model and training checks
licenses/        Upstream license notices
```

## 1. Install

Tested on Ubuntu 22.04 (x86_64) with one RTX A6000, GCC 11, and CUDA 11.8. Start in an empty directory with Git, curl, Conda, and CUDA 11.8's `nvcc` on your path. Run the blocks in order in the same Bash shell.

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

The last command should print `2.3.1+cu118 True`. To run the SAM 3 model, also install its encoder.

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

## 2. Download the checkpoints

The downloads require no sign-in. The checksum command should print `OK` for both files.

| Model | Checkpoint |
| --- | --- |
| CAFuser + depth + radar/event | [70k, 486 MB (Google Drive)](https://drive.google.com/file/d/1eKy-cZiosPiYWRlFRz2m4lSRQtYQk2mf/view?usp=drivesdk) |
| CAFuser + depth + SAM 3 | [60k, 2.19 GB (Google Drive)](https://drive.google.com/file/d/1kRSxfkSLlGq7BMuHKPvmynvRGmudvs1U/view?usp=drivesdk) |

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

## 3. Run the five test scenes

Download the MUSES `*_trainvaltest.zip` packages for `frame_camera`, `lidar`, `radar`, `event_camera`, and `gnss` from ETH Zurich. Extract them into the same parent directory. Use the resulting `muses/` directory containing `meta.json`, `calib.json`, and the sensor folders as `MUSES_ROOT`. [MUSES downloads](https://muses.ethz.ch/MUSES_packages/) · [Five scene IDs](examples/test_scenes.txt)

Replace `/path/to/muses` below. Use empty output directories.

```bash
export MUSES_ROOT=/path/to/muses
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_CUDNN_V8_API_DISABLED=1
python predict.py --model radar-event --muses-root "$MUSES_ROOT" \
  --checkpoint weights/cafuser-depth-radar-event-best-70k.pth \
  --work-dir work/demo-radar-event --output outputs/demo-radar-event
python predict.py --model sam3 --muses-root "$MUSES_ROOT" \
  --checkpoint weights/cafuser-depth-sam3-best-60k.pth \
  --work-dir work/demo-sam3 --output outputs/demo-sam3
```

## 4. Check the results

Each model writes five panoptic maps, five previews, and one `predictions.json`. The `diff` commands print nothing when the files match byte for byte. [Example preview](examples/preview.png) · [Expected output files](examples/predictions/)

```bash
diff -qr examples/predictions/radar-event outputs/demo-radar-event
diff -qr examples/predictions/sam3 outputs/demo-sam3
```

[Training scripts](experiment/) · [Configurations](config/) · [Upstream licenses](licenses/) · [MUSES license](https://github.com/timbroed/MUSES/blob/master/License.pdf)
