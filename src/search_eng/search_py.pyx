#################################################################
# Performance Issues:
#   1) _open_pkl_file (around ~5secs/file)
#           In keyword Search, around 20 secs constitute opening
#           files
#   2) _cosine_similarity (eats around 90% of the time)
#
# Solution: Write these functions in 'C'
#################################################################
from collections import defaultdict
import json
import pickle
import cProfile

from math import log
from pathlib import Path

# Internal Libraries
from preprocessing import Preprocessing
from configuration import (BM25_B, 
                           BM25_K1,
                           EMBEDDING_MODEL)

# External Libraries
import numpy as np
from sentence_transformers import SentenceTransformer


cache_path = Path(__file__).resolve().parents[1]/"cache"

class Search():
    def __init__(self, query: str):

        # User Input Validation
        if not query or not query.strip():
            raise ValueError("Text is either all spaces or empty")
        
        ##############################################################
        # name: Document Length
        # type: dict
        # about:
        #   {
        #       id: no_of_terms ("len(tokens)"),
        #       .
        #       .
        #   }
        ##############################################################
        self.docmap_cache = self._open_pkl_file("docmap.pkl")
        
        self.query = query

    def bm25(self) -> list:
        ##############################################################
        # name: Query
        # type: list
        # about:
        #   [
        #       str,
        #       .
        #       .
        #   ]
        ##############################################################
        query = Preprocessing().stemming(self.query)

        ##############################################################
        # Opening Caches
        ##############################################################

        ##############################################################
        # name: Document Length
        # type: dict
        # about:
        #   {
        #       id: no_of_terms ("len(tokens)"),
        #       .
        #       .
        #   }
        ##############################################################
        docs_length_cache =  self._open_pkl_file("docs_length.pkl")
        ##############################################################
        # name: Inverted Index
        # type: dict(list)
        # about:
        #   {
        #       term: list(indexes_of_documents_containing_the_term),
        #       .
        #       .
        #   }
        ##############################################################
        index_cache =  self._open_pkl_file("inverted_index.pkl")
        ##############################################################
        # name: Term Frequency
        # type: dict
        # about:
        #   {
        #       id: dict("term1": count, ..., "termN": count),
        #       .
        #       .
        #   }
        ##############################################################
        tf_cache =  self._open_pkl_file("term_frequency.pkl")

        ##########################
        # Cal. important Constants
        ##########################
        NUM_OF_DOCS = len(self.docmap_cache)
        AVG_DOC_LENGTH = self._get_avg_doc_length(docs_length_cache, NUM_OF_DOCS)

        scores = {}
        for doc_id in self.docmap_cache.keys():
            document_score = 0
            document_length = docs_length_cache[doc_id]
            
            #####################################################
            # ASSUMPTION: document length will never be zero
            #   "For Safety Purpose", but
            #   "can remove the if block"
            #####################################################
            if document_length == 0:
                continue

            LENGTH_NORMALIZATION_CONSTANT = 1 - BM25_B + BM25_B * (document_length / AVG_DOC_LENGTH)

            for token in query:
                ################################################
                # Name: Document Frequency (df)
                # type: int
                # about:
                #   Number of Documents containing the "token" or
                #   Finding matching documents count.
                ################################################
                DOCUMENT_FREQUENCY = len(index_cache[token])

                ########################################################################
                # Cal. BM25 IDF
                ########################################################################
                bm25_idf = log( (NUM_OF_DOCS - DOCUMENT_FREQUENCY + 0.5) / (DOCUMENT_FREQUENCY + 0.5) + 1 )

                ########################################################################
                # Cal. BM25 TF
                ########################################################################
                # get term_frequency
                tf = tf_cache.get(doc_id, {}).get(token, 0)

                if tf == 0:
                    continue    # as total_bm25_score += bm25_idf * 0 = 0
                else:
                    bm25_tf = (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * LENGTH_NORMALIZATION_CONSTANT)

                document_score += bm25_idf * bm25_tf

            # Avoid Non-relevant Documents
            if document_score == 0:
                continue

            scores[doc_id] = document_score

        ##########################################
        # Name: Indexed Documents
        # type: list(tuples)
        # about: 
        #   [
        #       (doc_index: int, score: float),
        #       .
        #       .
        #   ]
        ##########################################
        # scored_documents = list(sorted(scores.items(), key=itemgetter(1), reverse=True))
        # indexed_documents = [info_tuple[0] for info_tuple in scored_documents]
        indexed_documents = sorted(scores, key=scores.get, reverse=True)
        # print(indexed_documents)
        # print("length: ", len(indexed_documents))

        return indexed_documents

    def _get_avg_doc_length(self, docs_length_cache: dict, num_of_docs: int) -> float:
        """
        Calculates and returns the average
        document length across all documents.

        :return avg_doc_length: avg. doc length of all 
                 document across dataset
        """
        total_length_of_docs = 0
        for length in docs_length_cache.values():
            total_length_of_docs += length  # total size of all document included
        
        avg_doc_length = total_length_of_docs / num_of_docs
        #print(f"Avg. Doc Length: {avg_doc_length}")

        return avg_doc_length

    def _open_pkl_file(self, filename):
        """
        Docstring for _open_pkl_file

            loads() the cached file for search using 
            pickle.load() in read mode
        
        :param filenames: names of the cached file 
        """
        try:
            with open(cache_path/filename, 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            raise Exception(f"Cached file: {filename} don't exist")
        
    def chunked_semantic_search(self):
        ##############################################################
        # name: Query Embedding Vector
        # type: numpy array
        ##############################################################
        query_embedding = SentenceTransformer(EMBEDDING_MODEL).encode([self.query.strip()])[0]


        ##############################################################
        # name: Chunk Embeddings
        # type: numpy array
        ##############################################################
        chunk_embeddings = np.load(cache_path/"chunk_embeddings.npy", 'r')
        ##############################################################
        # name: Chunk Metadata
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
        with open(cache_path/"chunk_metadata.json", 'r') as f:
            chunk_metadata = json.load(f)

        scores = defaultdict(int)
        for i, chunk in enumerate(chunk_embeddings):
            score = self._cosine_similarity(chunk, query_embedding)
            if score < 0.08:
                continue

            metadata = chunk_metadata['chunks'][i]
            idx =  metadata['chunk_idx'], metadata['idx']
            
            scores[idx] = max(scores[idx], score)

        indexed_documents = sorted(scores, key=scores.get, reverse=True)
        # print(indexed_documents)
        print("length: ", len(indexed_documents))

        return indexed_documents

    # func "cosine_similarity" causes performance lag
    def _cosine_similarity(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)    # performance issue
        norm2 = np.linalg.norm(vec2)    # performance issue

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


query = "All time in the whole world"
search = Search(query)
# search.chunked_semantic_search()
cProfile.run('search.bm25()')
# cProfile.run('search.chunked_semantic_search()')