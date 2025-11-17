with open('results/t5_ft_ft_experiment_dev.sql', 'r') as f:
    predictions = [line.strip() for line in f.readlines()]

with open('data/dev.sql', 'r') as f:
    ground_truth = [line.strip() for line in f.readlines()]

with open('data/dev.nl', 'r') as f:
    queries = [line.strip() for line in f.readlines()]

# Find errors and categorize them
for i, (nl, gt, pred) in enumerate(zip(queries, ground_truth, predictions)):
    if gt != pred:
        print(f"Example {i}:")
        print(f"  NL: {nl}")
        print(f"  GT: {gt}")
        print(f"  Pred: {pred}")
        print()
