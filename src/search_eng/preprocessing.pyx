# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

import string
from nltk.stem import PorterStemmer

# define it globally to avoid recreation
DEF_STOP_WORDS = frozenset({
        'of', 'off', 'have', 'or', 'my', "that'll", 'not', 'me', 'into', "hadn't", 'between', 'such', "you've", 'll', 'then', 
        "mightn't", 'very', 'yours', 'some', 'during', 'needn', 'wouldn', 've', 'for', 'himself', "she'll", 'further', 
        'theirs', 'through', 'were', 'which', 'so', 'won', 'am', 'has', 'once', "weren't", 'doing', "he'll", "she's", 'a', 
        'ain', "didn't", 'does', 'mightn', 'having', "it's", 'just', 'how', "she'd", 'that', 'doesn', 'few', "we've", 
        "wouldn't", 'aren', "we'd", 'hers', "we're", 'when', 'your', "couldn't", 'she', "shan't", 'o', 'they', 'these', 
        'y', 'themselves', 'are', 'd', "they'll", "isn't", 'why', "hasn't", "he'd", "you'll", 'with', 'haven', 'nor', 
        "i'm", 'do', 'don', 'he', 'in', "i'd", 'myself', 'where', 'both', 'down', 'we', 'shan', 'ma', 'until', "it'll", 
        'at', 'all', 'an', 'up', 'yourself', 'to', 'her', 'only', "aren't", 'each', 'm', 'too', 'our', "i'll", 'there', 
        'above', 'them', 'can', 'wasn', 'him', 'weren', 'before', 's', "needn't", 'after', 'about', 'who', 'the', 'but', 
        'as', 'over', 'you', 'same', 'from', "i've", 'because', "it'd", 'his', "won't", 'if', 'other', "they're", 'than', 
        'again', "don't", 'this', 'shouldn', 'ours', "should've", 'whom', 'didn', 'most', "they've", 'did', 'their', 
        'here', 'be', 'hasn', 'ourselves', 'against', 'it', 'hadn', 'being', 'what', "haven't", "wasn't", "doesn't", 
        'itself', 'own', 'should', "he's", 't', "they'd", 'yourselves', 'its', "shouldn't", 'more', 'by', 'couldn', 
        "you'd", 'out', 'is', 'on', 're', 'under', 'any', 'been', "you're", 'isn', 'had', 'and', 'mustn', 'below', 
        'while', 'no', "we'll", 'will', 'i', 'now', 'herself', 'was', 'those', "mustn't"
})

# Pre-compile the translation table at the module level
TRANSLATOR = str.maketrans('', '', string.punctuation)

cpdef list tokenizer(str text):
    """ Implements word-based tokenization for keyword search """
    
    if not text:
        return []

    cdef str clean_text = text.lower().translate(TRANSLATOR)
    return clean_text.split()

cpdef list remove_stop_words(list text):

    if not text:
        return []
        
    cdef frozenset LOCAL_STOP_WORDS = DEF_STOP_WORDS

    cdef list clean_text = []
    for token in text:
        if token not in LOCAL_STOP_WORDS:
            clean_text.append(token)

    return clean_text

def stemming(list text) -> list:

    if not text:
        return []

    cdef object stemmer = PorterStemmer()

    cdef list high_value_tokens = remove_stop_words(text)

    cdef list stemmed_tokens = []
    for token in high_value_tokens:
        stemmed_tokens.append(stemmer.stem(token))
    
    return stemmed_tokens

