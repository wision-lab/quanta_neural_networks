# Quanta Neural Networks

## Install

You can use [`mamba`](https://mamba.readthedocs.io/en/latest/index.html) as a drop-in replacement for `conda` below.

### CPU Only

```bash
conda env create -f environment_cpu.yml
```
to create a new environment, and
```bash
conda env update -n qnn -f environment_cpu.yml --prune
```
to update.

### GPU Enabled

Use `environment_gpu` instead of `environment_cpu` in the above commands.

### CPU and GPU

```bash
pip install -e .
```

to install the `qnn` library.

## Data Folder

* Can be found [here](https://uwprod-my.sharepoint.com/:f:/g/personal/vsundar4_wisc_edu/Eh3XmX2-j39MjdGLdK7WlKABhL8kGTZ_ZDzlEOF3CdyUzA?e=deE1fd). Includes hot-pixel masks, checkpoints, etc. Does not include photon-cube sequences.
* Put its contents in `data/`.
* Put photon-cube sequences in `data/sequences`.

Link expires on May 19th 2023.

## Code Style

Format all code using [Black](https://black.readthedocs.io/en/stable/). Use a line limit of 88 characters (the default). To format a file, use the command:
```
black <FILE>
```
Black is installed in the Conda environment.

## Interpolating XVFI Data

First initialize the [RIFE](https://github.com/megvii-research/ECCV2022-RIFE) submodule (located in `external/rife`) using
```
git submodule update --init
```
Then run
```
./scripts/set_up_rife.sh
```
to create a Conda environment called `rife` with the necessary dependencies.

Download the model weights from [this Dropbox link](https://drive.google.com/file/d/1APIzVeI-4ZZCEuIRE1m6WYfSCaOsi_7_/view?usp=sharing) and place the extracted contents at `external/rife/train_log`.

Download the XVFI data from [this Dropbox link](https://www.dropbox.com/sh/duisote638etlv2/AABJw5Vygk94AWjGM4Se0Goza) and place the files in `data/xvfi/downloads`. Then run
```
./scripts/set_up_xvfi.py
```
to unpack the dataset.

To do the interpolation, run
```
./scripts/interpolate_xvfi.sh
```
This script will place interpolated videos in `data/xvfi/videos/train_16x` and `data/xvfi/videos/test_16x`.

The interpolation code sometimes fails (seemingly due to a bug in the OpenCV video writer). If this occurs, the name of the failed video will be written in `failures.txt` in the output folder.

Re-run `./scripts/interpolate_xvfi.sh` until all videos have been successfully converted. The script will skip videos that have already been converted.

Finally, run
```
./scripts/validate_interpolations.sh
```
to check that the video files are valid. If a video is corrupt, the script will delete it. Run `./scripts/interpolate_xvfi.sh` to re-interpolate any corrupted videos.
