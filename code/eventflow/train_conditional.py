import argparse
import time
from pathlib import Path

import torch as th
import pytorch_lightning as L
from pytorch_lightning import seed_everything, loggers
from pytorch_lightning.callbacks import ModelCheckpoint

import point_processes.data as Data
from flows.conditional_flow import ConditionalFlowMatching
from flows.prior import GAUSS_prior_sorted
from flows.interpolant import GaussianInterpolant
from nn.transformer import make_model

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train conditional flow model.")
    parser.add_argument('--save_dir', type=str, required=True,
                        help='Directory where the model and outputs will be saved.')
    parser.add_argument('--dataset', type=str, required=True,
                        help='The dataset to train on.')
    parser.add_argument('--learning_rate', type=float, required=True,
                        help='Learning rate for the optimizer.')
    parser.add_argument('--dropout', type=float, required=True,
                        help='Dropout rate.')
    parser.add_argument('--annealing', type=str, default='Cosine',
                        help='LR scheduler type (e.g., Cosine).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--long_range', type=bool, default=False)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    start_time = time.time()

    STEPS = 30000
    NUM_ANNEAL = 3
    NUM_CHECK = 10

    args = parse_arguments()
    seed_everything(args.seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    device = 'cuda'
    dataset = args.dataset

    # Batch size: smaller for reddit datasets (large sequences)
    if dataset in ['reddit_politics_submissions', 'reddit_askscience_comments']:
        batch_size = 4
    else:
        batch_size = 32

    save_dir = Path(args.save_dir) / dataset
    DATA_ROOT = Path('./data')
    data = Data.DataModule(DATA_ROOT, dataset, batch_size=batch_size, forecast=True, val_size=0.2)
    data.prepare_data()
    data.get_statistics()
    horizon = data.forecast_horizon

    for batch in data.train_dataloader():
        T_max = float(batch.tmax)

    num_batches = len(data.train_dataloader())
    epochs = STEPS // (NUM_ANNEAL * num_batches)
    check_epochs = STEPS // (NUM_CHECK * num_batches)
    print(f"Dataset: {dataset}, Epochs per anneal cycle: {epochs}, Total batches: {num_batches}")
    print(f"Checkpoint every {check_epochs} epochs")

    # Checkpoint callback: save best model by validation W1
    checkpoint_callback = ModelCheckpoint(
        save_top_k=1,
        verbose=True,
        monitor='w1 val',
        mode='min',
    )

    # Model setup
    interpolant = GaussianInterpolant(std=1e-5).to(device)
    prior = GAUSS_prior_sorted().to(device)

    if dataset in ['reddit_askscience_comments', 'reddit_politics_submissions']:
        model, _ = make_model(d_model=128, d_ff=256, N=6, h=4, n_max=0)
    else:
        model, _ = make_model(dropout=args.dropout, n_max=0)
    model = model.to(device)

    flow = ConditionalFlowMatching(
        model, interpolant=interpolant, prior=prior, long_range=args.long_range,
        lr=args.learning_rate, weight_decay=0.0, annealing=args.annealing,
        epochs=epochs, horizon=horizon, T_max=T_max,
    ).to(device)

    # Logger and trainer
    tb_logger = loggers.TensorBoardLogger(save_dir)
    trainer = L.Trainer(
        accelerator=device,
        devices=1,
        min_epochs=1000,
        max_epochs=1000,
        logger=tb_logger,
        callbacks=[checkpoint_callback],
        check_val_every_n_epoch=check_epochs,
        enable_progress_bar=False,
    )
    trainer.fit(flow, datamodule=data)

    # Save final checkpoint as well
    ckpt_path = save_dir / 'lightning_logs' / f'version_{trainer.logger.version}' / 'checkpoints' / 'final.ckpt'
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(str(ckpt_path))
    print(f"Final checkpoint saved to {ckpt_path}")

    end_time = time.time()
    wall_time = end_time - start_time
    print(f"Training completed. Total wall time: {wall_time:.2f} seconds ({wall_time/3600:.2f} hours)")
