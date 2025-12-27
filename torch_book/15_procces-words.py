# -*- coding: utf-8 -*-
"""
Created on Fri Dec 12 13:57:06 2025

@author: Yetkin
"""

import collections


def read_text():
    with open("../dataset/turkish-story-3000.txt", "r", encoding="utf-8") as f:
        
        text = f.read()
        
        
        
  

    
    
    
    return text
    
    
    
def clean_text(text):
      
      text = text.lower()
      text = text.replace("\n", " ")
      punct = [",", ".", "!", "?", ":", ";", "(", ")", "[", "]", '"','“','”','’', "'", "—", "-", "…"]
      
      for p in punct:
          
          text = text.replace(p, " ")
          
          
      cleaned = []
      prev_space = False
      for ch in text:
          if ch == " ":
              if not prev_space:
                  cleaned.append(ch)
              prev_space = True
          else:
              cleaned.append(ch)
              prev_space = False

      return "".join(cleaned).strip()


def tokenize(text, token='word'):
    
    if token == 'word':
        
        return text.split()
    
    return list(text)

cleaned = clean_text(read_text())

tokens = tokenize(cleaned)


class Vocab:
    
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        if tokens is None:
            tokens = []
            
        if reserved_tokens is None:
            reserved_tokens = []
            
        counter = count_corpus(tokens)
        
        self._token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        
        self.idx_to_token = ['<unk>'] + reserved_tokens
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}
        
        
        for token, freq in self._token_freqs:
            
            if freq < min_freq:
                break
            
            if token not in self.token_to_idx:
                
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) -1
                
                
                
                
    def __len__(self):
            return len(self.idx_to_token)      
        
        
        
    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]    
        
        
        
    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]
                
                
                
    @property
    def unk(self): # Bilinmeyen andıç için dizin
        return 0            
                    
        
        
    @property
    def token_freqs(self): # Bilinmeyen andıç için dizin
        return self._token_freqs    
        
        
        
        
        
def count_corpus(tokens): #@save
    """Count token frequencies."""
    # Burada `tokens` bir 1B liste veya 2B listedir
    if len(tokens) == 0 or isinstance(tokens[0], list):
        # Bir belirteç listelerinin listesini belirteç listesine düzleştirin
        tokens = [token for line in tokens for token in line]
    return collections.Counter(tokens)        
            
        
        
        
vocab = Vocab(tokens)
"""
print(list(vocab.token_to_idx.items())[:10])       
        
for i in range(10):
    print('words:', tokens[i])
    print('indices:', vocab[tokens[i]])       
            
"""            
def load_corpus_text(max_tokens=-1): #@save
        """Andıç indislerini ve zaman makinesi veri kümesinin kelime dağarcığını döndür."""

        tokens = tokenize(cleaned, 'char')
        vocab = Vocab(tokens)
        # Zaman makinesi veri kümesindeki her metin satırı mutlaka bir cümle veya
        # paragraf olmadığından, tüm metin satırlarını tek bir listede düzleştirin
        corpus = [vocab[token] for line in tokens for token in line]
        if max_tokens > 0:
            corpus = corpus[:max_tokens]
        return corpus, vocab
corpus, vocab = load_corpus_text()
len(corpus), len(vocab)            
        