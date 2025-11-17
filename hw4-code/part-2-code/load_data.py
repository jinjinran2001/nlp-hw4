import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

def preprocess_sql(sql_query):
    """
    Preprocess SQL query for better tokenization and learning
    Especially helpful when training from scratch
    """
    sql_query = sql_query.strip()
    
    # Add spacing around SQL operators and punctuation
    sql_query = sql_query.replace('(', ' ( ')
    sql_query = sql_query.replace(')', ' ) ')
    sql_query = sql_query.replace(',', ' , ')
    sql_query = sql_query.replace('=', ' = ')
    sql_query = sql_query.replace('>', ' > ')
    sql_query = sql_query.replace('<', ' < ')
    sql_query = sql_query.replace('.', ' . ')
    
    # Normalize whitespace
    sql_query = ' '.join(sql_query.split())
    
    return sql_query

class T5Dataset(Dataset):

    def __init__(self, data_folder, split, use_sql_preprocessing=False):
        '''
        Enhanced dataset class with optional SQL preprocessing
        
        Args:
            data_folder: Path to data directory
            split: 'train', 'dev', or 'test'
            use_sql_preprocessing: Whether to apply SQL-specific preprocessing
        '''
        self.split = split
        self.use_sql_preprocessing = use_sql_preprocessing
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        
        # Process the data
        self.data = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        # Load natural language queries
        nl_file = os.path.join(data_folder, f'{split}.nl')
        nl_queries = load_lines(nl_file)
        
        processed_data = []
        
        if split != 'test':
            # For train and dev, we have ground truth SQL
            sql_file = os.path.join(data_folder, f'{split}.sql')
            sql_queries = load_lines(sql_file)
            
            # Optionally preprocess SQL
            if self.use_sql_preprocessing:
                sql_queries = [preprocess_sql(sql) for sql in sql_queries]
            
            for nl, sql in zip(nl_queries, sql_queries):
                # Enhanced task prefix for better context
                input_text = f"translate to SQL: {nl}"
                # Alternative prefixes to try:
                # input_text = f"generate SQL query: {nl}"
                # input_text = f"convert to SQL for flight database: {nl}"
                
                target_text = sql
                
                # Tokenize input and target
                encoder_input = tokenizer(input_text, return_tensors='pt', 
                                         add_special_tokens=True)
                decoder_target = tokenizer(target_text, return_tensors='pt',
                                          add_special_tokens=True)
                
                processed_data.append({
                    'encoder_input_ids': encoder_input['input_ids'].squeeze(0),
                    'encoder_attention_mask': encoder_input['attention_mask'].squeeze(0),
                    'decoder_target_ids': decoder_target['input_ids'].squeeze(0),
                    'nl_query': nl,
                    'sql_query': sql
                })
        else:
            # For test, we only have natural language queries
            for nl in nl_queries:
                input_text = f"translate to SQL: {nl}"
                
                encoder_input = tokenizer(input_text, return_tensors='pt',
                                         add_special_tokens=True)
                
                processed_data.append({
                    'encoder_input_ids': encoder_input['input_ids'].squeeze(0),
                    'encoder_attention_mask': encoder_input['attention_mask'].squeeze(0),
                    'nl_query': nl
                })
        
        return processed_data
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.
    '''
    # Extract encoder inputs
    encoder_input_ids = [item['encoder_input_ids'] for item in batch]
    encoder_attention_masks = [item['encoder_attention_mask'] for item in batch]
    decoder_target_ids = [item['decoder_target_ids'] for item in batch]
    
    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_input_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_attention_masks, batch_first=True, padding_value=0)
    
    # Pad decoder targets
    decoder_targets = pad_sequence(decoder_target_ids, batch_first=True, padding_value=-100)
    
    # Create decoder inputs by shifting decoder targets right
    decoder_inputs = decoder_targets.clone()
    decoder_inputs[decoder_inputs == -100] = PAD_IDX
    
    # For decoder inputs during training, we shift right (remove last token, add pad at start)
    decoder_inputs = torch.cat([
        torch.zeros((decoder_inputs.shape[0], 1), dtype=torch.long),
        decoder_inputs[:, :-1]
    ], dim=1)
    
    # Initial decoder input is just the start token
    initial_decoder_inputs = torch.zeros((len(batch), 1), dtype=torch.long)
    
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function for test set inference
    '''
    # Extract encoder inputs
    encoder_input_ids = [item['encoder_input_ids'] for item in batch]
    encoder_attention_masks = [item['encoder_attention_mask'] for item in batch]
    
    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_input_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_attention_masks, batch_first=True, padding_value=0)
    
    # Initial decoder input is the start token
    initial_decoder_inputs = torch.zeros((len(batch), 1), dtype=torch.long)
    
    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split, use_sql_preprocessing=False):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, use_sql_preprocessing=use_sql_preprocessing)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size, use_sql_preprocessing=False):
    """
    Load data with optional SQL preprocessing
    
    Args:
        batch_size: Training batch size
        test_batch_size: Evaluation batch size
        use_sql_preprocessing: Whether to preprocess SQL queries
    """
    train_loader = get_dataloader(batch_size, "train", use_sql_preprocessing)
    dev_loader = get_dataloader(test_batch_size, "dev", use_sql_preprocessing)
    test_loader = get_dataloader(test_batch_size, "test", use_sql_preprocessing)
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_nl_file = os.path.join(data_folder, 'train.nl')
    train_sql_file = os.path.join(data_folder, 'train.sql')
    train_x = load_lines(train_nl_file)
    train_y = load_lines(train_sql_file)
    
    # Load dev data
    dev_nl_file = os.path.join(data_folder, 'dev.nl')
    dev_sql_file = os.path.join(data_folder, 'dev.sql')
    dev_x = load_lines(dev_nl_file)
    dev_y = load_lines(dev_sql_file)
    
    # Load test data (no labels)
    test_nl_file = os.path.join(data_folder, 'test.nl')
    test_x = load_lines(test_nl_file)
    
    return train_x, train_y, dev_x, dev_y, test_x