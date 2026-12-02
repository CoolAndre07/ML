import os
import argparse
import pickle
from pathlib import Path
from collections import defaultdict

import torch as th
from lightning.pytorch import seed_everything

import point_processes.data as Data
from nn.transformer import (
    make_model,
    PredictionPointDataModel,
)
from flows.conditional_flow import (
    ConditionalFlowMatching,
    NPoint,
    calc_forecast_w1,
    calc_forecast_w1_test,
    calc_forecast_mape,
    calc_forecast_crps,
)
from flows.interpolant import GaussianInterpolant
from flows.prior import GAUSS_prior_sorted
from flows.eval import (
    generate_samples,
    generate_split_times,
)

# Fix for PyTorch 2.6+ weights_only issue
th.serialization.add_safe_globals([ConditionalFlowMatching, NPoint])
device = 'cuda'


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate flow + n_point models on short-range forecasting.")
    parser.add_argument('--flow_paths', nargs='+', type=str, required=True,
                        help="Paths to flow model checkpoints.")
    parser.add_argument('--n_point_paths', nargs='+', type=str, required=True,
                        help="Paths to n_point model checkpoints.")
    parser.add_argument('--dataset', type=str, required=True,
                        help="Dataset name.")
    parser.add_argument('--save_dir', type=str, required=True,
                        help="Directory to save evaluation results.")
    parser.add_argument('--n_steps', default=25, type=int,
                        help="Number of ODE integration steps.")
    args = parser.parse_args()
    return {
        "flow_paths": args.flow_paths,
        "n_point_paths": args.n_point_paths,
        "dataset": args.dataset,
        "save_dir": args.save_dir,
        "n_steps": args.n_steps,
    }


def load_model(data, dataset, n_point_path, flow_path, interpolant, horizon, prior):
    th.serialization.add_safe_globals([ConditionalFlowMatching, NPoint, PredictionPointDataModel])

    if dataset in ['reddit_askscience_comments']:
        model, n_point = make_model(d_model=128, d_ff=256, N=6, h=4, n_max=data.n_max)
    elif dataset in ['reddit_politics_submissions']:
        model, n_point = make_model(d_model=128, d_ff=256, N=6, h=4, n_max=data.n_max)
    else:
        model, n_point = make_model(n_max=data.n_max)
    model = model.to(device)
    n_point = n_point.to(device)

    flow = ConditionalFlowMatching.load_from_checkpoint(
        flow_path, model=model, interpolant=interpolant, prior=prior, horizon=horizon
    ).to(device)
    npoint = NPoint.load_from_checkpoint(
        n_point_path, model=n_point, horizon=horizon
    ).to(device)

    flow.eval()
    npoint.eval()
    return flow, npoint


def save_sample(data, save_path, i):
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, f"samples{i}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"File saved to {file_path}")


def combine_nested_dicts(dict1, dict2):
    for key1, subdict in dict2.items():
        for key2, value_list in subdict.items():
            if key2 != 'To':
                dict1[key1][key2].extend(value_list)
            else:
                dict1[key1][key2] = dict2[key1][key2]
    return dict1


def test(dataset, flow_path, n_point_path, save_dir, n_steps):
    """Evaluate a single (flow, n_point) model pair on all test batches."""
    interpolant = GaussianInterpolant(std=0.0).to(device)
    prior = GAUSS_prior_sorted().to(device)

    data = Data.DataModule(Path('./data'), dataset, forecast=True, batch_size=16, use_whole_val_batch=False)
    data.prepare_data()
    data.get_statistics()
    horizon = data.forecast_horizon

    flow, n_point = load_model(data, dataset, n_point_path, flow_path, interpolant, horizon, prior)

    seed_everything(0)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    w1s = []
    mapes = []
    crps = []
    all_samples = defaultdict(lambda: defaultdict(list))
    split_times = generate_split_times(flow, horizon, n=1)

    for batch in data.test_dataloader():
        batch = batch.to(device)
        samples = generate_samples(flow, n_point, batch, split_times, horizon, long_range=False, n_steps=n_steps)
        all_samples = combine_nested_dicts(all_samples, samples)
        w1s.append(calc_forecast_w1(flow, batch, long_range=False))
        mapes.append(calc_forecast_mape(n_point, batch))
        crps.append(calc_forecast_crps(n_point, batch))

    w1s_test = calc_forecast_w1_test(all_samples, horizon)
    w1_avg = sum(w1s) / len(w1s)
    mape_avg = sum(mapes) / len(mapes)
    crps_avg = sum(crps) / len(crps)

    print(f"Dataset: {dataset}")
    print(f"W1_test: {w1s_test:.6f}, W1: {w1_avg:.6f}, MAPE: {mape_avg:.6f}, CRPS: {crps_avg:.6f}")

    # Save samples
    os.makedirs(save_dir, exist_ok=True)
    save_sample(dict(all_samples), save_dir, 0)

    return {"w1_test": w1s_test, "w1": w1_avg, "mape": mape_avg, "crps": crps_avg}


if __name__ == '__main__':
    args = parse_arguments()
    results = test(
        args['dataset'],
        args['flow_paths'][0],
        args['n_point_paths'][0],
        args['save_dir'],
        args['n_steps'],
    )
    print(f"\nFinal Results: {results}")
