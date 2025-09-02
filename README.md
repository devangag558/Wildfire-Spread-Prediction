# Wildfire-Spread Prediction Model

This repository contains code for wildfire prediction using deep learning models with different architectures and temporal approaches. The models can predict wildfire risk for various forecast horizons (next day, 2 days ahead, 3 days ahead, 5 days ahead).

## Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Model Training](#model-training)
    - [Command Structure](#command-structure)
    - [Parameters Explained](#parameters-explained)
- [Available Models](#available-models)
- [Examples](#examples)

## Installation

```bash
# Create a virtual environment
python3 -m venv env

# Linux of Mac
source env/bin/activate  

# Windows: 
venv\Scripts\activate

# Install dependencies
pip3 install -r requirements.txt 
```


## Data Preparation

The dataset we have used is freely available at https://doi.org/10.5281/zenodo.8006177 under CC-BY-4.0. For training, you will need to convert them to HDF5 files, which take up twice as much space but allow for much faster training.

To convert the dataset to HDF5, run the following script: 
`python3 src/preprocess/CreateHDF5Dataset.py --data_dir YOUR_DATA_DIR --target_dir YOUR_TARGET_DIR`
after substituting the path to your local dataset and where you want the HDF5 version of the dataset to be created.

You can skip this step, and simply pass --data.load_from_hdf5=False on the command line, but the training becomes very slow. So HDF5 conversion is suggested for faster training.


## Model Training

### Command Structure

The general structure for training models is:

```bash
python src/train.py --config=<model_config> --trainer=<trainer_config> --data=<data_config> --seed_everything=<seed> --trainer.max_epochs=<epochs> --do_train=<bool> --do_test=<bool> --do_predict=<bool> --data.data_dir <data_path> [additional parameters]
```


### Parameters Explained

#### Core Parameters:

- `--config`: Path to the model configuration file (e.g., `cfgs/unet/res18_monotemporal.yaml`)
- `--trainer`: Path to the trainer configuration file (e.g., `cfgs/trainer_single_gpu.yaml` or `cfgs/trainer_multi_gpu.yaml`)
- `--data`: Path to the data configuration file (e.g., `cfgs/data_monotemporal_full_features.yaml`)
- `--seed_everything`: Random seed for reproducibility
- `--trainer.max_epochs`: Number of training epochs


#### Operation Flags:

- `--do_train`: Whether to train the model (default: True)
- `--do_test`: Whether to evaluate the model on test data
- `--do_predict`: Whether to generate predictions


#### Data Parameters:

- `--data.data_dir`: Directory containing the HDF5 data files
- `--data.days_forecast`: Number of days ahead to predict (1, 2, 3, or 5)
- `--data.n_leading_observations`: Number of previous days to use as input (1 for monotemporal, 5 for multitemporal)
- `--data.return_doy`: Whether to include day of year as a feature (True/False)


## Available Models

### U-Net with ResNet Backbones

- **Monotemporal U-Net with ResNet-18**: Uses a single day's data to predict the next day
- **Monotemporal U-Net with ResNet-50**: Uses a single day's data to predict the next day
- **Multitemporal U-Net with ResNet-18**: Uses multiple days' data to predict the next day
- **Multitemporal U-Net with ResNet-50**: Uses multiple days' data to predict the next day


### SwinUnet Models

- **Monotemporal SwinUnet**: Using Swin Transformer as the backbone with single day's data
- **Multitemporal SwinUnet**: Using Swin Transformer with multiple days' data for various forecast horizons (t+1, t+2, t+3, t+5)


## Examples

```bash
# Monotemporal Unet with ResNet-18 backbone for Next Day Prediction:
python src/train.py --config=cfgs/unet/res18_monotemporal.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features.yaml --seed_everything=0 --trainer.max_epochs=5 --do_test=True --do_predict=False --data.data_dir /data/paditya/hdf5_data

# Multitemporal Unet with ResNet-18 backbone for Next Day Prediction:
python src/train.py --config=cfgs/unet/res18_monotemporal.yaml --trainer=cfgs/trainer_single_gpu.yaml --data=cfgs/data_monotemporal_full_features.yaml --seed_everything=0 --trainer.max_epochs=5 --do_test=True --do_predict=False --data.data_dir /data/paditya/hdf5_data

# Monotemporal Unet with ResNet-50 backbone for Next Day Prediction:
python src/train.py --config=cfgs/unet/res50_monotemporal.yaml --trainer=cfgs/trainer_single_gpu.yaml --data=cfgs/data_monotemporal_full_features.yaml --seed_everything=0 --trainer.max_epochs=5 --do_test=True --do_predict=False --data.data_dir /data/paditya/hdf5_data

# Multitemporal Unet with ResNet-50 backbone for Next Day Prediction:
python src/train.py --config=cfgs/unet/res50_monotemporal.yaml --trainer=cfgs/trainer_single_gpu.yaml --data=cfgs/data_monotemporal_full_features.yaml --seed_everything=0 --trainer.max_epochs=5 --do_test=True --do_predict=False --data.data_dir /data/paditya/hdf5_data

# Monotemporal SwinUnet for Next Day prediction:
python3 src/train.py --config=cfgs/Swin/swin.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features_pad.yaml --seed_everything=0 --trainer.max_epochs=10 --do_train=True --do_test=True --data.data_dir /data/WF_Unet/hdf5_data/ --data.days_forecast 1 --data.n_leading_observations=1 --data.return_doy=False

# Multitemporal SwinUnet for Next Day prediction:
python3 src/train.py --config=cfgs/Swin/swin_htae.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features_pad.yaml --seed_everything=0 --trainer.max_epochs=10 --do_train=True --do_test=True --data.data_dir /data/WF_Unet/hdf5_data/ --data.days_forecast 1 --data.n_leading_observations=5 --data.return_doy=True

# Multitemporal SwinUnet for t+2 Day prediction:
python3 src/train.py --config=cfgs/Swin/swin_htae.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features_pad.yaml --seed_everything=0 --trainer.max_epochs=10 --do_train=True --do_test=True  --data.data_dir /data/WF_Unet/hdf5_data/ --data.days_forecast 2 --data.n_leading_observations=5 --data.return_doy=True

# Multitemporal SwinUnet for t+3 Day prediction:
python3 src/train.py --config=cfgs/Swin/swin_htae.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features_pad.yaml --seed_everything=0 --trainer.max_epochs=10 --do_train=True --do_test=True  --data.data_dir /data/WF_Unet/hdf5_data/ --data.days_forecast 3 --data.n_leading_observations=5 --data.return_doy=True

# Multitemporal SwinUnet for t+5 Day prediction:
python3 src/train.py --config=cfgs/Swin/swin_htae.yaml --trainer=cfgs/trainer_multi_gpu.yaml --data=cfgs/data_monotemporal_full_features_pad.yaml --seed_everything=0 --trainer.max_epochs=10 --do_train=True --do_test=True  --data.data_dir /data/WF_Unet/hdf5_data/ --data.days_forecast 5 --data.n_leading_observations=5 --data.return_doy=True
```