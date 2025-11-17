import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records
from load_data import load_lines

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

def get_args():
    '''
    Arguments for training with enhanced defaults for training from scratch
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=5e-4,
                        help="Learning rate (higher for training from scratch)")
    parser.add_argument('--weight_decay', type=float, default=0.001,
                        help="Weight decay")
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help="Gradient clipping max norm")

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Learning rate scheduler type")
    parser.add_argument('--num_warmup_epochs', type=int, default=5,
                        help="Number of warmup epochs")
    parser.add_argument('--max_n_epochs', type=int, default=50,
                        help="Maximum number of training epochs")
    parser.add_argument('--patience_epochs', type=int, default=12,
                        help="Patience for early stopping")

    parser.add_argument('--use_wandb', action='store_true',
                        help="Use wandb for experiment tracking")
    parser.add_argument('--experiment_name', type=str, default='scratch_experiment',
                        help="Experiment name")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=10,
                        help="Training batch size (smaller for from-scratch training)")
    parser.add_argument('--test_batch_size', type=int, default=16,
                        help="Evaluation batch size")
    parser.add_argument('--use_sql_preprocessing', action='store_true',
                        help="Apply SQL-specific preprocessing")
    
    # Generation parameters
    parser.add_argument('--max_gen_length', type=int, default=128,
                        help="Maximum generation length")
    parser.add_argument('--num_beams', type=int, default=5,
                        help="Number of beams for beam search")

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir
    
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/dev_gt_records.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_dev.pkl')
    
    print(f"\n{'='*50}")
    print(f"Starting training: {model_type.upper()} - {args.experiment_name}")
    print(f"{'='*50}\n")
    
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss:.4f}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args, model, dev_loader,
            gt_sql_path, model_sql_path,
            gt_record_path, model_record_path
        )
        
        print(f"Epoch {epoch}: Dev loss: {eval_loss:.4f}, Record F1: {record_f1:.4f}, "
              f"Record EM: {record_em:.4f}, SQL EM: {sql_em:.4f}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of generated outputs had SQL errors\n")

        if args.use_wandb:
            result_dict = {
                'epoch': epoch,
                'train/loss': tr_loss,
                'dev/loss': eval_loss,
                'dev/record_f1': record_f1,
                'dev/record_em': record_em,
                'dev/sql_em': sql_em,
                'dev/error_rate': error_rate,
            }
            wandb.log(result_dict, step=epoch)

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
            print(f"🎉 New best F1: {best_f1:.4f}")
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            print(f"\nEarly stopping after {epoch+1} epochs (no improvement for {args.patience_epochs} epochs)")
            break
    
    print(f"\nTraining completed! Best F1: {best_f1:.4f}")

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        
        # Gradient clipping - important for training from scratch
        if args.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        
        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens
        
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Evaluation loop with enhanced generation parameters
    '''
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    generated_queries = []
    
    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_input in tqdm(dev_loader, desc="Evaluating"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)
            
            # Compute loss
            logits = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']
            
            non_pad = decoder_targets != -100
            loss = criterion(logits[non_pad], decoder_targets[non_pad])
            
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
            
            # Generate SQL queries with enhanced parameters
            outputs = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=args.max_gen_length,
                num_beams=args.num_beams,
                early_stopping=True,
                repetition_penalty=1.2,  # Prevent repetition
                length_penalty=0.8,       # Slight preference for shorter queries
            )
            
            # Decode generated queries
            from transformers import T5TokenizerFast
            tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
            
            for output in outputs:
                generated_query = tokenizer.decode(output, skip_special_tokens=True)
                generated_queries.append(generated_query)
    
    avg_loss = total_loss / total_tokens
    
    # Save queries and compute metrics
    save_queries_and_records(generated_queries, model_sql_path, model_record_path)
    
    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )
    
    # Compute error rate
    error_count = sum(1 for msg in error_msgs if msg != "")
    error_rate = error_count / len(error_msgs) if len(error_msgs) > 0 else 0
    
    return avg_loss, record_f1, record_em, sql_em, error_rate
        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Test set inference with enhanced generation
    '''
    model.eval()
    generated_queries = []
    
    from transformers import T5TokenizerFast
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    
    with torch.no_grad():
        for encoder_input, encoder_mask, initial_decoder_input in tqdm(test_loader, desc="Test Inference"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            
            # Generate SQL queries
            outputs = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=args.max_gen_length,
                num_beams=args.num_beams,
                early_stopping=True,
                repetition_penalty=1.2,
                length_penalty=0.8,
            )
            
            # Decode
            for output in outputs:
                generated_query = tokenizer.decode(output, skip_special_tokens=True)
                generated_queries.append(generated_query)
    
    # Save queries and records
    save_queries_and_records(generated_queries, model_sql_path, model_record_path)
    print(f"Test predictions saved to {model_sql_path} and {model_record_path}")

def main():
    # Get arguments
    args = get_args()
    
    print(f"\nTraining Configuration:")
    print(f"  Fine-tune: {args.finetune}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max epochs: {args.max_n_epochs}")
    print(f"  Warmup epochs: {args.num_warmup_epochs}")
    print(f"  Patience: {args.patience_epochs}")
    print(f"  SQL preprocessing: {args.use_sql_preprocessing}")
    print(f"  Num beams: {args.num_beams}\n")
    
    if args.use_wandb:
        setup_wandb(args)

    # Load the data
    train_loader, dev_loader, test_loader = load_t5_data(
        args.batch_size, 
        args.test_batch_size,
        use_sql_preprocessing=args.use_sql_preprocessing
    )
    
    # Initialize model
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate on dev set with best model
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/dev_gt_records.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_dev.pkl')
    
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
        args, model, dev_loader,
        gt_sql_path, model_sql_path,
        gt_record_path, model_record_path
    )
    
    print(f"\n{'='*50}")
    print("Final Dev Set Results:")
    print(f"  Loss: {dev_loss:.4f}")
    print(f"  Record F1: {dev_record_f1:.4f}")
    print(f"  Record EM: {dev_record_em:.4f}")
    print(f"  SQL EM: {dev_sql_em:.4f}")
    print(f"  Error rate: {dev_error_rate*100:.2f}%")
    print(f"{'='*50}\n")

    # Test set inference
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)
    
    # For extra credit, also save with ec naming
    if not args.finetune:
        model_sql_path_ec = os.path.join(f'results/t5_ft_{args.experiment_name}_ec_test.sql')
        model_record_path_ec = os.path.join(f'records/t5_ft_{args.experiment_name}_ec_test.pkl')
        
        # Copy files to ec naming convention
        import shutil
        shutil.copy(model_sql_path, model_sql_path_ec)
        shutil.copy(model_record_path, model_record_path_ec)
        print(f"\nExtra credit files also saved as:")
        print(f"  {model_sql_path_ec}")
        print(f"  {model_record_path_ec}")

def create_ground_truth_records():
    """
    Create ground truth record files for dev and test sets
    """
    os.makedirs('records', exist_ok=True)
    
    # Process dev set
    print("Creating ground truth records for dev set...")
    dev_sql_path = 'data/dev.sql'
    dev_queries = load_lines(dev_sql_path)
    
    dev_gt_sql_path = 'data/dev.sql'
    dev_gt_record_path = 'records/dev_gt_records.pkl'
    
    save_queries_and_records(dev_queries, dev_gt_sql_path, dev_gt_record_path)
    print(f"✓ Saved dev ground truth records to {dev_gt_record_path}")
    
    # Also create the ground_truth_dev.pkl file (alternative naming)
    dev_gt_record_path_alt = 'records/ground_truth_dev.pkl'
    save_queries_and_records(dev_queries, dev_gt_sql_path, dev_gt_record_path_alt)
    print(f"✓ Saved dev ground truth records to {dev_gt_record_path_alt}")
    
    print("\nGround truth records created successfully!")

if __name__ == "__main__":
    create_ground_truth_records()
    main()