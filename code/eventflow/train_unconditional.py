import argparse
from pathlib import Path

import pytorch_lightning as L
from pytorch_lightning import seed_everything, loggers
from pytorch_lightning.callbacks import ModelCheckpoint

import point_processes.data as Data
from flows.flow import FlowMatching
from flows.prior import GAUSS_prior_sorted
from flows.interpolant import GaussianInterpolant
from nn.transformer import make_encoder_model

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a model with specific hyperparameters.")
    # Adding arguments
    parser.add_argument('--save_dir', type=str, required=True, 
                        help='Directory where the model and outputs will be saved.')
    # Parse the arguments

    parser.add_argument('--dataset', type=str, required=True, 
                        help='the dataset to train on')
    parser.add_argument('--learning_rate', type=float, required=True, 
                        help='Learning rate for the optimizer.')
    parser.add_argument('--dropout', type=float, required=True, 
                        help='dropout')
    parser.add_argument('--annealing', type=str, default='Cosine', required=False,
                        help='What type of scheduler to use')
    parser.add_argument('--seed', type=int, default=0, required=False)

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    ## hyperparams
    STEPS = 30000
    NUM_ANNEAL = 3
    NUM_CHECK = 6

 
    ## Load the data
    args = parse_arguments()    
    seed_everything(args.seed)

    ## dataset
    device = 'cuda'
    dataset = args.dataset

    ## batch size
    if dataset in ['reddit_politics_submissions', 'reddit_askscience_comments']:
        batch_size, val_size = 8, 8
    else:
        batch_size, val_size = 32, 512

    ## save dir
    save_dir = Path(args.save_dir) / dataset
    DATA_ROOT = Path('./data')
    data = Data.DataModule(DATA_ROOT, dataset, batch_size = batch_size, use_whole_val_batch=True)
    data.prepare_data()
    data.get_statistics()

    for batch in data.train_dataloader():
        T_max = float( batch.tmax )

    ## 
    num_batches = len(data.train_dataloader())
    epochs = (STEPS // (NUM_ANNEAL*num_batches) ) 
    check_epochs = (STEPS // (NUM_CHECK*num_batches) ) 

    for batch in data.train_dataloader():
        T_max = float( batch.tmax )

    temp_data = Data.DataModule(DATA_ROOT, dataset, batch_size = val_size)
    temp_data.prepare_data()

    mask_loader = temp_data.train_dataloader()
    def mask_generator():
        for batch in mask_loader:
            return batch.mask

    print(epochs, check_epochs)
    
    # DEFAULTS used by the Trainer
    checkpoint_callback = ModelCheckpoint(
        save_top_k=1,
        verbose=True,
        monitor='MMD val',
        mode='min',
    )

    ## setup the model
    interpolant = GaussianInterpolant(std=1e-9).to(device)
    prior = GAUSS_prior_sorted().to(device)

    if dataset in ['reddit_askscience_comments']:
        model = make_encoder_model(dropout=args.dropout, d_model = 128, d_ff = 256, N = 6, h = 4)
    elif dataset in ['reddit_politics_submissions']:
        model = make_encoder_model(dropout=args.dropout, d_model = 128, d_ff = 256, N = 6, h = 4)
    else:
        model = make_encoder_model(dropout=args.dropout)
    model = model.to(device)
    
    flow = FlowMatching(model, interpolant = interpolant, prior = prior, mask_maker = mask_generator,
                                   lr = args.learning_rate, weight_decay = 0.0, annealing = args.annealing, 
                                   epochs = epochs, T_max = T_max).to(device)

    ## setup the logger
    tb_logger = loggers.TensorBoardLogger(save_dir)
    trainer = L.Trainer(accelerator = device, max_steps = STEPS, check_val_every_n_epoch=check_epochs, 
                        logger = tb_logger, callbacks = [checkpoint_callback])
    trainer.fit(flow, datamodule=data)