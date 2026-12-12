import numpy as np
import random
from collections import Counter

class word2vector():
    def __init__(self, token, alpha = .05, training_iterations = 100, hidden_layer = 50, window = 2, negative = 5):
        self.token = token
        self.alpha = alpha
        self.training_iterations = training_iterations
        self.hidden_layer = hidden_layer
        self.window = window
        self.negative = negative
        
        self.layer_2_target = np.zeros(negative + 1)
        self.layer_2_target[0] = 1
        
        self.vocab = set()
        for words in self.token:
            for word in words:
                if len(word) > 0:
                    self.vocab.add(word)
        self.vocab = list(self.vocab)
        
        self.weight0 = np.random.rand(len(self.vocab), hidden_layer)
        self.weight1 = np.random.rand(len(self.vocab), hidden_layer)
        
        self.word2index = {}
        for i, word in enumerate(self.vocab):
            self.word2index[word] = i
            
        
            
        self.input_dataset = []
        self.concatenated = []
        for sent in self.token:
            sent_indices = []
            for word in sent:
                try:
                    sent_indices.append(self.word2index[word])
                    self.concatenated.append(self.word2index[word])
                except:
                    print(word + "Does not exist")
            sent_indices = list(dict.fromkeys(sent_indices))
            self.input_dataset.append(sent_indices)
            
        self.concatenated = np.array(self.concatenated)
        random.shuffle(self.input_dataset)
        
    def sigmoid(self, x):
        return np.divide(1, 1 + np.exp(-x)) 

    def fit(self):
        for rev_i, review in enumerate(self.input_dataset * self.training_iterations):
            for target_i in range(len(review)):
                target_samples = [review[target_i]] + list(
                    self.concatenated[ (np.random.rand(self.negative) * len(self.concatenated)).astype('int').tolist() ] )
                left_context = review[max(0, target_i - self.window):target_i]
                right_context = review[target_i + 1:min(len(review), target_i + self.window)]
                
                layer_1 = np.mean(self.weight0[left_context + right_context], axis=0)
                layer_2 = self.sigmoid(layer_1.dot(self.weight1[target_samples].T))
                
                delta_2 = layer_2 - self.layer_2_target
                delta_1 = np.dot(delta_2, self.weight1[target_samples])
                
                self.weight0[left_context + right_context] -= delta_1 * self.alpha
                
                delta_2 = delta_2.reshape(-1, 1)
                layer_1 = layer_1.reshape(1, -1)
                self.weight1[target_samples] -= np.dot(delta_2, layer_1) * self.alpha
                
    def analogy(self, positive, negative):
        norms = np.sum(self.weight0 * self.weight0, axis=1)
        norms.resize(norms.shape[0], 1)
        
        normed_weight = self.weight0 * norms
        
        query_vec = np.zeros(len(self.weight0[0]))
        
        for word in positive:
            query_vec += normed_weight[self.word2index[word]]
        for word in negative:
            query_vec += normed_weight[self.word2index[word]]
            
        scores = Counter()
        for word, index in self.word2index.items():
            difference = np.square(self.weight0[index] - query_vec)
            scores[word] = -np.square(np.sum(difference))
            
        return scores.most_common(10)[1:]
            
        
    

    
def main():
    f = open("Dataset/reviews.txt")
    raw_reviews = f.readlines()
    f.close()
    l = open("Dataset/labels.txt")
    raw_lables = f.readlines
    l.close()
    
    token = []
    for rev in raw_reviews:
        words = rev.split(" ")
        token.append(set(words)) 
        
    np.random.seed(42)
    random.seed(42)
    
    model = word2vector(token)
    
    model.fit()
    
    ans = model.analogy(["great", "wonderful"], ["fantastic"])

    for i in ans:
        print(i)
    
main()