# EventFlow: Forecasting Temporal Point Processes with Flow Matching

This repo contains a minimalistic implementation of our paper

[*EventFlow: Forecasting Temporal Point Processes with Flow Matching*](https://arxiv.org/abs/2410.07430) (AISTATS 2026, Best Paper Award)

by Gavin Kerrigan, Kai Nelson, and Padhraic Smyth.

## Setup

You can create a `conda` environment with all of the necessary dependencies via
```
conda env create -f environment.yml
```
which can be activated via `conda activate eventflow`. This assumes you have a CUDA capable GPU available and was verified on Linux (Ubuntu 20.04), so your mileage may vary.

You can verify your install by running
```
python smoke_test.py
```
which will train/eval a model on just a single batch to check that everything's set up properly.

## Data

Our datasets come from [*Fully Neural Network Based Models for General Temporal Point Processes*](https://arxiv.org/abs/1905.09690) and [*Fast and Flexible Temporal Point Processes with Triangular Maps*](https://arxiv.org/abs/2006.12631). Download the `.pkl` [files here](https://github.com/shchur/triangular-tpp/tree/main/data) and save them under `eventflow/data/`. 

Our code assumes that each datset takes the form `dataset_name.pkl` and any train/eval routines use `dataset_name` where required. For example, training on `reddit_askscience_comments.pkl` can be done using the scripts described below with the argument `--dataset reddit_askscience_comments`.

## Usage

The main scripts of interest are:
- `train_unconditional.py` : trains the flow matching network for unconditional generation (Section 5.2)
- `train_conditional.py` : trains the flow matching network for forecasting tasks (Section 5.1)
- `train_npoint.py` : trains the event count predictor for forecasting tasks (Section 5.1)
- `eval_shortrange.py` : evaluation of trained models

Please see each of these scripts for their respective command line arguments. Appendix C of our paper describes the various hyperparameter settings for each experiment.

## Citation

Thanks for checking out our work. If you found our code or paper useful, please consider citing this project as follows:

```
@article{kerrigan2024eventflow,
  title={{E}vent{F}low: Forecasting Temporal Point Processes with Flow Matching},
  author={Kerrigan, Gavin and Nelson, Kai and Smyth, Padhraic},
  journal={arXiv preprint arXiv:2410.07430},
  year={2024}
}
```