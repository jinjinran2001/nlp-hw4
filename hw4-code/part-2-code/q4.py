# statistics.py
import os
from transformers import T5TokenizerFast
from collections import Counter
import numpy as np

def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def compute_statistics_before_preprocessing(data_folder, tokenizer):
    """
    Compute statistics BEFORE any preprocessing (Table 1)
    """
    print("=" * 80)
    print("TABLE 1: Statistics BEFORE preprocessing")
    print("=" * 80)
    
    stats = {}
    
    for split in ['train', 'dev']:
        print(f"\n{split.upper()} Set:")
        
        # Load data
        nl_file = os.path.join(data_folder, f'{split}.nl')
        sql_file = os.path.join(data_folder, f'{split}.sql')
        
        nl_queries = load_lines(nl_file)
        sql_queries = load_lines(sql_file)
        
        # Number of examples
        num_examples = len(nl_queries)
        print(f"  Number of examples: {num_examples}")
        
        # Tokenize all queries
        nl_tokens_list = [tokenizer.tokenize(query) for query in nl_queries]
        sql_tokens_list = [tokenizer.tokenize(query) for query in sql_queries]
        
        # Mean sentence length (NL)
        nl_lengths = [len(tokens) for tokens in nl_tokens_list]
        mean_nl_length = np.mean(nl_lengths)
        print(f"  Mean sentence length: {mean_nl_length:.2f}")
        
        # Mean SQL query length
        sql_lengths = [len(tokens) for tokens in sql_tokens_list]
        mean_sql_length = np.mean(sql_lengths)
        print(f"  Mean SQL query length: {mean_sql_length:.2f}")
        
        # Vocabulary size (natural language)
        nl_vocab = set()
        for tokens in nl_tokens_list:
            nl_vocab.update(tokens)
        nl_vocab_size = len(nl_vocab)
        print(f"  Vocabulary size (natural language): {nl_vocab_size}")
        
        # Vocabulary size (SQL)
        sql_vocab = set()
        for tokens in sql_tokens_list:
            sql_vocab.update(tokens)
        sql_vocab_size = len(sql_vocab)
        print(f"  Vocabulary size (SQL): {sql_vocab_size}")
        
        stats[split] = {
            'num_examples': num_examples,
            'mean_nl_length': mean_nl_length,
            'mean_sql_length': mean_sql_length,
            'nl_vocab_size': nl_vocab_size,
            'sql_vocab_size': sql_vocab_size
        }
    
    print("\n" + "=" * 80)
    print("LaTeX Table Format:")
    print("=" * 80)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\begin{tabular}{lcc}")
    print("\\hline")
    print("Statistics Name & Train & Dev \\\\")
    print("\\hline")
    print(f"Number of examples & {stats['train']['num_examples']} & {stats['dev']['num_examples']} \\\\")
    print(f"Mean sentence length & {stats['train']['mean_nl_length']:.2f} & {stats['dev']['mean_nl_length']:.2f} \\\\")
    print(f"Mean SQL query length & {stats['train']['mean_sql_length']:.2f} & {stats['dev']['mean_sql_length']:.2f} \\\\")
    print(f"Vocabulary size (natural language) & {stats['train']['nl_vocab_size']} & {stats['dev']['nl_vocab_size']} \\\\")
    print(f"Vocabulary size (SQL) & {stats['train']['sql_vocab_size']} & {stats['dev']['sql_vocab_size']} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Data statistics before any pre-processing.}")
    print("\\label{tab:stats_before}")
    print("\\end{table}")
    
    return stats

def compute_statistics_after_preprocessing(data_folder, tokenizer):
    """
    Compute statistics AFTER preprocessing (Table 2)
    This should reflect any transformations you apply to the data
    """
    print("\n\n" + "=" * 80)
    print("TABLE 2: Statistics AFTER preprocessing")
    print("=" * 80)
    
    stats = {}
    
    for split in ['train', 'dev']:
        print(f"\n{split.upper()} Set:")
        
        # Load data
        nl_file = os.path.join(data_folder, f'{split}.nl')
        sql_file = os.path.join(data_folder, f'{split}.sql')
        
        nl_queries = load_lines(nl_file)
        sql_queries = load_lines(sql_file)
        
        # Apply preprocessing (add task prefix as in your T5Dataset)
        nl_queries_processed = [f"translate to SQL: {query}" for query in nl_queries]
        
        # Tokenize all queries with preprocessing
        nl_tokens_list = [tokenizer.tokenize(query) for query in nl_queries_processed]
        sql_tokens_list = [tokenizer.tokenize(query) for query in sql_queries]
        
        # Mean sentence length (NL) - after adding prefix
        nl_lengths = [len(tokens) for tokens in nl_tokens_list]
        mean_nl_length = np.mean(nl_lengths)
        print(f"  Mean sentence length (with prefix): {mean_nl_length:.2f}")
        
        # Mean SQL query length
        sql_lengths = [len(tokens) for tokens in sql_tokens_list]
        mean_sql_length = np.mean(sql_lengths)
        print(f"  Mean SQL query length: {mean_sql_length:.2f}")
        
        # Vocabulary size (natural language) - after prefix
        nl_vocab = set()
        for tokens in nl_tokens_list:
            nl_vocab.update(tokens)
        nl_vocab_size = len(nl_vocab)
        print(f"  Vocabulary size (natural language): {nl_vocab_size}")
        
        # Vocabulary size (SQL)
        sql_vocab = set()
        for tokens in sql_tokens_list:
            sql_vocab.update(tokens)
        sql_vocab_size = len(sql_vocab)
        print(f"  Vocabulary size (SQL): {sql_vocab_size}")
        
        stats[split] = {
            'mean_nl_length': mean_nl_length,
            'mean_sql_length': mean_sql_length,
            'nl_vocab_size': nl_vocab_size,
            'sql_vocab_size': sql_vocab_size
        }
    
    print("\n" + "=" * 80)
    print("LaTeX Table Format:")
    print("=" * 80)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\begin{tabular}{lcc}")
    print("\\hline")
    print("Statistics Name & Train & Dev \\\\")
    print("\\hline")
    print("\\multicolumn{3}{c}{\\textbf{Model: google-t5/t5-small}} \\\\")
    print("\\hline")
    print(f"Mean sentence length & {stats['train']['mean_nl_length']:.2f} & {stats['dev']['mean_nl_length']:.2f} \\\\")
    print(f"Mean SQL query length & {stats['train']['mean_sql_length']:.2f} & {stats['dev']['mean_sql_length']:.2f} \\\\")
    print(f"Vocabulary size (natural language) & {stats['train']['nl_vocab_size']} & {stats['dev']['nl_vocab_size']} \\\\")
    print(f"Vocabulary size (SQL) & {stats['train']['sql_vocab_size']} & {stats['dev']['sql_vocab_size']} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Data statistics after pre-processing. The prefix 'translate to SQL: ' is added to all natural language queries.}")
    print("\\label{tab:stats_after}")
    print("\\end{table}")
    
    return stats

def main():
    # Initialize tokenizer
    print("Loading T5 tokenizer...")
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    
    data_folder = 'data'
    
    # Compute statistics before preprocessing
    stats_before = compute_statistics_before_preprocessing(data_folder, tokenizer)
    
    # Compute statistics after preprocessing
    stats_after = compute_statistics_after_preprocessing(data_folder, tokenizer)
    
    print("\n" + "=" * 80)
    print("DONE! Copy the LaTeX tables above into your report.")
    print("=" * 80)

if __name__ == "__main__":
    main()