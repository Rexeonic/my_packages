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

        cosine_similarity

            :params vec1: const float[:]
            :params vec2: const float[:]

                Calculates cosine similarity of given 2 vectors as a list
                Takes 1D arrays. Uses L2/Euclidean form for normalization.
            
            !!!Keep arrays constant as 'buffer array can compromise the package!!!

        open_pkl_file

            :params :
"""

# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False

from libc.math cimport sqrt
from libc.math cimport log
import pickle
import json
import numpy as np
from operator import itemgetter

cdef object open_pkl_file(object filepath):
    try:
        with open(filepath, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise Exception(f'No file exists at path: {filepath}')

def bm25_optimized(set search_tokens, const float b, const float k1, object cache_path, str docs_length_name, str docmap_name, str index_name, str tf_name, bool ONLY_DOCID = True) -> list:
    
    cdef dict docs_length
    cdef dict docmap
    cdef object index
    cdef object tf
    
    cdef int NUM_OF_DOCS
    cdef long long total_length_of_docs = 0
    cdef double AVG_DOC_LENGTH
    cdef dict scores = {}
    
    # Loop variables
    cdef int doc_id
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
    
    # Final Paginated results
    cdef list results

    #######################
    # Open Caches
    #######################
    docs_length = <dict>open_pkl_file(cache_path/docs_length_name)

    docmap = <dict>open_pkl_file(cache_path/docmap_name)

    index = open_pkl_file(cache_path/index_name)

    tf = open_pkl_file(cache_path/tf_name)

    NUM_OF_DOCS = len(docmap)
    # Calculate avg. document length
    for length in docs_length.values():
        total_length_of_docs += <long long>length

    AVG_DOC_LENGTH = <double>total_length_of_docs / NUM_OF_DOCS

    #######################################################################
    # ONLY LOOP PRE-SELECTED DOCUMENTS
    #######################################################################
    cdef set pre_selected_docs = set()
    for token in search_tokens:
        pre_selected_docs.update(index[token])
    #######################################################################
    #######################################################################

    # Main scoring loop
    for doc_id in pre_selected_docs:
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
                continue

            bm25_tf = (term_frequency * (k1 + 1.0)) / (term_frequency + k1 * LENGTH_NORMALIZATION_CONSTANT)

            document_score += bm25_idf * bm25_tf

        # Don't store Documents, if their score is 0
        if document_score == 0.0:
            continue

        scores[doc_id] = <float>document_score

    if not scores:
        return []

    if ONLY_DOCID:
        results = sorted(scores, key=scores.get, reverse=True)

        return [ docmap[id] for id in results ]
    else:
        return sorted(scores.items(), key=itemgetter(1), reverse=True)

def bm25(set search_tokens, const float b, const float k1, dict docs_length, dict docmap, object index, object tf) -> list:
    """
        Pass metadata directly to be computed upon
    """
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
    
    # Final Paginated results
    cdef list results


    NUM_OF_DOCS = len(docmap)
    # Calculate avg. document length
    for length in docs_length.values():
        total_length_of_docs += <long long>length

    AVG_DOC_LENGTH = <double>total_length_of_docs / NUM_OF_DOCS

    #######################################################################
    # ONLY LOOP PRE-SELECTED DOCUMENTS
    #######################################################################
    cdef set pre_selected_docs = set()
    for token in search_tokens:
        pre_selected_docs.update(index[token])
    #######################################################################
    #######################################################################

    # Main scoring loop
    for doc_id in pre_selected_docs:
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
                continue

            bm25_tf = (term_frequency * (k1 + 1.0)) / (term_frequency + k1 * LENGTH_NORMALIZATION_CONSTANT)

            document_score += bm25_idf * bm25_tf

        # Don't store Documents, if their score is 0
        if document_score == 0.0:
            continue

        scores[doc_id] = document_score

    return sorted(scores, key=itemgetter(1), reverse=True)

    # return [ docmap[id] for id in results ]



cdef double cosine_similarity(const float[:] vec1, const float[:] vec2):
    cdef int i
    cdef int n = vec1.shape[0]
    cdef double dot_product = 0.0
    cdef double norm1_sq = 0.0
    cdef double norm2_sq = 0.0
    cdef double v1, v2
    cdef double norm1, norm2

    # Single loop calculates dot product and both norms simultaneously
    for i in range(n):
        v1 = vec1[i]
        v2 = vec2[i]
        dot_product += v1 * v2
        norm1_sq += v1 * v1
        norm2_sq += v2 * v2

    # L2 / Euclidean Norm
    #       array([3,4])
    #       Output: √(3² + 4²)
    norm1 = sqrt(norm1_sq)
    norm2 = sqrt(norm2_sq)

    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    return dot_product / (norm1 * norm2)


def chunked_semantic_search(const float[:] query_embedding, object cache_path, str chunk_embeddings_name, str chunk_metadata_name, str docmap_name, const double threshold):
    
    ########################
    # Opening Files
    ########################
    cdef const float[:,:] chunk_embeddings = np.load(cache_path/chunk_embeddings_name, 'r')

    docmap = <dict>open_pkl_file(cache_path/docmap_name)
    ##############################################################
    # name: Chunk Metadata File
    # type: dict
    # about:
    # {
    #     "chunks":
    #       [
    #           {
    #               "idx": document index,
    #               "chunk_idx": chunk index,
    #               "total_chunks": len(chunks)
    #           },
    #           .
    #           .
    #       ],
    #     "total_chunks": len(chunks_list),
    # }
    ##############################################################
    cdef dict chunk_metadata_file
    with open(cache_path/chunk_metadata_name, 'r') as f:
            chunk_metadata_file = json.load(f)

    cdef int num_chunks = chunk_embeddings.shape[0]
    cdef list chunk_metadata = chunk_metadata_file["chunks"]
    cdef int i
    cdef double score
    
    # Python dictionary for tracking the best scores per (chunk_idx, idx)
    scores = {}
    
    # Final Paginated results
    cdef list results

    cdef dict metadata
    cdef int idx_key
    cdef double current_max
    
    for i in range(num_chunks):
        # Pass a 1D memoryview slice of the current chunk row
        score = cosine_similarity(chunk_embeddings[i, :], query_embedding)
        
        if score < threshold:
            continue
            
        metadata = <dict>chunk_metadata[i]
        idx_key = metadata['idx']
        
        # Manually inline the max() behavior to save Python function call overhead
        if idx_key in scores.keys():
            if score > <double>scores[idx_key]:
                scores[idx_key] = score
        else:
            scores[idx_key] = score

    results = sorted(scores, key=scores.get, reverse=True)

    return [ docmap[id] for id in results ]