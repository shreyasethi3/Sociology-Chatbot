import os, json, numpy as py, pickle #pickle is used to save and load python objects. text data is json and python objects are pickle
BASE=os.path.dirname(__file__)
DATA_PATH=os.path.join(BASE, "data", "intents.json")

with open(DATA_PATH, "r", encoding="uft-8") as f:
    data=json.load(f)

pairs=[] #inside will be tuples
for intent in data["intents"]: #each intent becomes its own loop, and diconary
    for p in intent.get("patterns", []): #in intents get pattern otherwise give an empty list
        resp=intent.get("responses", [intent.get("tag","")])[0] #get responses, if the response does not exsits, then it gets a tag name 
        #if there are many responses pick the first one
        pairs.append((p,resp))

input_texts=[p for p, _ in pairs] #becomes list for all input sentences
target_texts=['\t'+ r + '\n' for _, r in pairs]

from tensorflow.keras.preprocessing.text import Tokenizer #neual networks do not understand text
#tokenizer is takes text that converts each word to a number, word to number dictonary builder
from tensorflow.keras.preprocessing.sequence import pad_sequences #in neural network all input have to have the same length
#adds extra 0s so every 0 is the same length

input_tokenizer=Tokenizer(filters='', lower=True, oov_token='<OOV>') #tokenizer converts words into number 
#filters so tokenizer doesnt remove any symbols or punctuation
#lower, to make it all lowercase
#oov is if there word that is never seen before
input_tokenizer.fit_on_texts(input_texts) #look at all the input sentenses, split each sentence and give it a number
input_sequences=input_tokenizer.texts_to_sequences(input_texts) #replace each word in the sentence with its number
#so in the first line each word is given a number, then second line each word in the sentense is given a number
max_encoder_seq_length=max(len(s) for s in input_sequences) #gives the length then takes the max length

target_tokenizer=Tokenizer(filters='', lower=True, char_level=False, oov_token='<OOV>')
target_tokenizer.fit_on_texts(target_texts)
target_sequences=target_tokenizer.texts_to_sequences(target_texts)
max_decoder_seq_length=max(len(s) for s in target_sequences)

num_encoder_tokens=len(input_tokenizer.word_index)+1 #word_index is a dictionary, word to number dictonary
#counts how many words are in the dictionary
#plus 1 is for the padding
num_decorder_tokens=len(target_tokenizer.word_index)+1

encoder_input_data=pad_sequences(input_sequences, maxlen=max_encoder_seq_length, padding='post')
#inpt sequences is the sentences covered to words
#maxlen, is the maximum, length 
#padding adds 0s to the end
decoder_input_data=pad_sequences(s:[-1] for s in target_sequences, maxlen=max_decoder_seq_length, padding='post')
#s:[-1] take everything expect the last element, so the encoder should not include the word it is trying to predict
#do this for every list
#then do the same, use the max length, and pad the end
decoder_target_data = pad_sequences([s[1:] for s in target_sequences], maxlen=max_decoder_seq_length, padding='post')

import tensorflow as tf
decorder_target_onehot=tf.keras.utilts.toc_ategorical(decoder_target_data, num_decorder_tokens)
#for each step the model outputs a probaility for every word. does one hot encoding, for cross entropy later

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Bidirectional, Dropout, TimeDistributed
#class to creat models from input and output
#input is a place holder for inputs
#embedding, converts numbers into vetors
#LSTM reads one sequence at one step at a time, remembers context, order,
#dense desision making layer to predict the nect word
#bidirectional lstm redas forward and another reads backwards
#dropout regularization, prevents overfitting
#times distributed apply same time to each step

encorder_inputs=Input(shape=(None,), name='encorder_input')
#user enters input, and the same is one 1d
enc_emb = Embedding(input_dim=num_encoder_tokens, output_dim=128, mask_zero=True, name='enc_emb')(encoder_inputs)
