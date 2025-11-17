import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

import nltk
nltk.download('punkt_tab')
nltk.download('wordnet')
random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation
    
    text = example["text"]
    
    # Step 1: Tokenize the text
    tokens = word_tokenize(text)
    
    # Step 2: Apply transformations
    transformed_tokens = []
    
    for token in tokens:
        # Randomly decide whether to transform this token (30% probability)
        if random.random() < 0.3 and token.isalpha():
            # Randomly choose between typo (50%) or synonym (50%)
            if random.random() < 0.5:
                # Apply typo transformation
                transformed_token = add_typo(token)
            else:
                # Apply synonym replacement
                transformed_token = replace_with_synonym(token)
            transformed_tokens.append(transformed_token)
        else:
            # Keep original token
            transformed_tokens.append(token)
    
    # Step 3: Detokenize back to string
    detokenizer = TreebankWordDetokenizer()
    example["text"] = detokenizer.detokenize(transformed_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example


def add_typo(word):
    """
    Add a typo by replacing a random character with a nearby key on QWERTY keyboard
    """
    # QWERTY keyboard neighbors
    keyboard_neighbors = {
        'a': ['q', 'w', 's', 'z'],
        'b': ['v', 'g', 'h', 'n'],
        'c': ['x', 'd', 'f', 'v'],
        'd': ['s', 'e', 'r', 'f', 'c', 'x'],
        'e': ['w', 'r', 'd', 's'],
        'f': ['d', 'r', 't', 'g', 'v', 'c'],
        'g': ['f', 't', 'y', 'h', 'b', 'v'],
        'h': ['g', 'y', 'u', 'j', 'n', 'b'],
        'i': ['u', 'o', 'k', 'j'],
        'j': ['h', 'u', 'i', 'k', 'm', 'n'],
        'k': ['j', 'i', 'o', 'l', 'm'],
        'l': ['k', 'o', 'p'],
        'm': ['n', 'j', 'k'],
        'n': ['b', 'h', 'j', 'm'],
        'o': ['i', 'p', 'l', 'k'],
        'p': ['o', 'l'],
        'q': ['w', 'a'],
        'r': ['e', 't', 'f', 'd'],
        's': ['a', 'w', 'e', 'd', 'x', 'z'],
        't': ['r', 'y', 'g', 'f'],
        'u': ['y', 'i', 'j', 'h'],
        'v': ['c', 'f', 'g', 'b'],
        'w': ['q', 'e', 's', 'a'],
        'x': ['z', 's', 'd', 'c'],
        'y': ['t', 'u', 'h', 'g'],
        'z': ['a', 's', 'x']
    }
    
    if len(word) <= 2:
        return word
    
    # Convert to list for easier manipulation
    word_list = list(word.lower())
    
    # Select a random position (avoid first and last character)
    pos = random.randint(1, len(word_list) - 2)
    char = word_list[pos]
    
    # Replace with neighbor if available
    if char in keyboard_neighbors and keyboard_neighbors[char]:
        word_list[pos] = random.choice(keyboard_neighbors[char])
    
    # Restore original casing
    result = ''.join(word_list)
    if word[0].isupper():
        result = result.capitalize()
    
    return result


def replace_with_synonym(word):
    """
    Replace word with a synonym from WordNet
    """
    # Get synsets for the word
    synsets = wordnet.synsets(word.lower())
    
    if not synsets:
        return word
    
    # Collect all lemmas (synonyms) from all synsets
    synonyms = []
    for synset in synsets:
        for lemma in synset.lemmas():
            synonym = lemma.name().replace('_', ' ')
            # Avoid the word itself
            if synonym.lower() != word.lower():
                synonyms.append(synonym)
    
    # If we found synonyms, randomly pick one
    if synonyms:
        selected_synonym = random.choice(synonyms)
        # Preserve original casing
        if word[0].isupper():
            selected_synonym = selected_synonym.capitalize()
        return selected_synonym
    
    return word
