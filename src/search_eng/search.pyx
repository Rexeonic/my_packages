"""
    search

        This module is performance enhancement of different
        Search algorithms.

        bm25

            :params search_tokens: List 
                should be pre-stemmed/pre-processed query
            :params b: float
            :params k1: float
            :params cache_path: str
                path where caches are stored. Needed for Keyword Search

        chunked_semantic_search

            :params :
"""
from math import log

def bm25(search_tokens: list, b: float, k1: float, docs_length: dict, index: dict, tf: dict, docmap: dict) -> list:

    NUM_OF_DOCS = len(docmap)
    ################# Calculate avg. document length ###################
    total_length_of_docs = 0
    for length in docs_length.values():
        total_length_of_docs += length

    AVG_DOC_LENGTH = total_length_of_docs / NUM_OF_DOCS
    ################# End of Calculation ###############################

    scores = {}
    for doc_id in docmap.keys():
        document_score = 0
        document_length = docs_length[doc_id]

        #####################################################
        # ASSUMPTION: document length will never be zero
        #   "For Safety Purpose", but
        #   "can remove the if block"
        #####################################################
        if document_length == 0:
            continue

        LENGTH_NORMALIZATION_CONSTANT = 1 - b + b * (document_length / AVG_DOC_LENGTH)

        for token in search_tokens:
            ################################################
            # Name: Document Frequency (df)
            # type: int
            # about:
            #   Number of Documents containing the "token" or
            #   Finding matching documents count.
            ################################################
            DOCUMENT_FREQUENCY = len(index[token])

            ########################################################################
            # Cal. BM25 IDF
            ########################################################################
            bm25_idf = log( (NUM_OF_DOCS - DOCUMENT_FREQUENCY + 0.5) / (DOCUMENT_FREQUENCY + 0.5) + 1 )

            term_frequency = tf.get(doc_id, {}).get(token, 0)

            if term_frequency == 0:
                continue    # as total_bm25_score += bm25_idf * 0 = 0
            else:
                bm25_tf = (term_frequency * (k1 + 1)) / (term_frequency + k1 * LENGTH_NORMALIZATION_CONSTANT)

            document_score += bm25_idf * bm25_tf

        
        # Avoid Non-relevant Documents
        if document_score == 0:
            continue

        scores[doc_id] = document_score

 
    indexed_documents = sorted(scores, key=scores.get, reverse=True)

    return indexed_documents

# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False

from libc.math cimport log
import pickle

def bm25_optimized(list search_tokens, float b, float k1, object cache_path, str docs_length_name, str docmap_name, str index_name, str tf_name) -> list:
    
    cdef dict docs_length
    cdef dict docmap
    cdef object index
    cdef object tf
    
    cdef int NUM_OF_DOCS
    cdef long long total_length_of_docs = 0
    cdef double AVG_DOC_LENGTH
    cdef dict scores = {}
    
    # Loop variables
    cdef object doc_id
    cdef object token
    cdef long long document_length
    cdef double document_score
    cdef double LENGTH_NORMALIZATION_CONSTANT
    cdef int DOCUMENT_FREQUENCY
    cdef double bm25_idf
    cdef double bm25_tf
    cdef int term_frequency
    cdef object doc_tf
    
    # Variables for fast dictionary lookups
    cdef list index_token_list
    

    #######################
    # Open Caches
    #######################
    with open(cache_path/docs_length_name, "rb") as f:
        docs_length = pickle.load(f)

    with open(cache_path/docmap_name, "rb") as f:
        docmap = pickle.load(f)

    with open(cache_path/index_name, "rb") as f:
        index = pickle.load(f)

    with open(cache_path/tf_name, "rb") as f:
        tf = pickle.load(f)


    NUM_OF_DOCS = len(docmap)
    # Calculate avg. document length
    for length in docs_length.values():
        total_length_of_docs += <long long>length

    AVG_DOC_LENGTH = <double>total_length_of_docs / NUM_OF_DOCS

    # Main scoring loop
    for doc_id in docmap.keys():
        document_score = 0.0
        document_length = <long long>docs_length[doc_id]

        if document_length == 0:
            continue

        LENGTH_NORMALIZATION_CONSTANT = 1.0 - b + b * (<double>document_length / AVG_DOC_LENGTH)
        
        # Cache the sub-dictionary for the current document if it exists
        doc_tf = tf.get(doc_id, None)

        for token in search_tokens:
            # Safely fetch from index; defaults to empty list if token not found
            index_token_list = index.get(token, None)
            if index_token_list is None:
                continue
                
            DOCUMENT_FREQUENCY = len(index_token_list)

            # Calculate BM25 IDF using fast C math log
            bm25_idf = log(((NUM_OF_DOCS - DOCUMENT_FREQUENCY + 0.5) / (DOCUMENT_FREQUENCY + 0.5)) + 1.0)

            # Safely fetch term frequency from nested structure
            if doc_tf is not None:
                term_frequency = doc_tf.get(token, 0)
            else:
                term_frequency = 0

            if term_frequency == 0:
                continue
            else:
                bm25_tf = (term_frequency * (k1 + 1.0)) / (term_frequency + k1 * LENGTH_NORMALIZATION_CONSTANT)

            document_score += bm25_idf * bm25_tf

        # Don't store Documents, if their score is 0
        if document_score == 0.0:
            continue

        scores[doc_id] = document_score

    return sorted(scores, key=scores.get, reverse=True)
