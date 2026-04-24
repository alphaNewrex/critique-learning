import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm
import torch
import gc

class FAISSVectorDatabase:
    def __init__(self, dimension):
        # Create FAISS index using L2 distance (Euclidean)
        self.index = faiss.IndexFlatL2(dimension)
        self.dimension = dimension
        
        # Store associated strings separately
        self.vectors = []
        self.associated_strings = []
    
    def add(self, vector, associated_string):
        """
        Add a vector and its associated string to the database.
        
        :param vector: NumPy array or list representing the vector
        :param associated_string: String to associate with the vector
        """
        # Ensure vector is a NumPy array and has correct dimension
        vector = np.array(vector, dtype=np.float32).reshape(1, -1)
        
        # Add to FAISS index
        self.index.add(vector)
        
        # Store original vector and string
        self.vectors.append(vector.flatten())
        self.associated_strings.append(associated_string)
    
    def search(self, query_vector, k=3):
        """
        Search for the most similar vectors.
        
        :param query_vector: Vector to search for
        :param k: Number of nearest neighbors to return
        :return: Tuple of (distances, associated strings)
        """

        # Perform search
        distances, indices = self.index.search(query_vector, k)
        
        # Retrieve associated strings
        results = [
            (distances[0][i], self.associated_strings[indices[0][i]])
            for i in range(len(indices[0]))
        ]
        
        return results

class SharedEmbeddingModel:
    _instance = None
    _model = None
    _encoder = None

    def __new__(cls, encoder='blevlabs/stella_en_v5'):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        cls._encoder = encoder  # always update the encoder
        return cls._instance

    def get_model(self):
        if self.__class__._model is None or self._encoder != self.__class__._encoder:

            if self.__class__._model is not None:
                del self.__class__._model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.__class__._model = SentenceTransformer(self._encoder, trust_remote_code=True)
            self.__class__._encoder = self._encoder
        return self.__class__._model
   
class RAG_Pipeline_DF:
    def __init__(self, df, key_field, encoder='blevlabs/stella_en_v5', use_shared_model=True):
        self.df = df
        self.key_field = key_field
        if not use_shared_model:
            self.embedding_model = SentenceTransformer(encoder, trust_remote_code=True)
        else:
            self.embedding_model = None
            self.shared_model = SharedEmbeddingModel(encoder)
        self.db = None
        
        self.add(df[key_field].values, df.index.values)

    def add(self, values, keys):
        increment = 10
        if not self.embedding_model:
            embedding_model = self.shared_model.get_model()
        else:
            embedding_model = self.embedding_model

        embeddings = embedding_model.encode(values[:increment])
        for i in tqdm(range(increment, len(values)+increment-1, increment)):
            new_emb = embedding_model.encode(values[i:i+increment])
            if len(new_emb.shape) == 2:
                embeddings = np.append(embeddings, new_emb, axis=0)

        if self.db is None:
            self.db = FAISSVectorDatabase(dimension=embeddings.shape[1])
        
        for i in range(len(embeddings)):
            self.db.add(embeddings[i], keys[i])

    def search(self, value, include_exact_match=False, k=3, num_extra_retrieve=5, num_recursive_calls=3):
        if not self.embedding_model:
            embedding_model = self.shared_model.get_model()
        else:
            embedding_model = self.embedding_model

        emb = embedding_model.encode([value])
        results = self.db.search(emb, k=k+num_extra_retrieve)
        if num_recursive_calls == 0:
            return results[-k:]
        while not include_exact_match and len(results) > 0 and self.df.loc[results[0][1]][self.key_field] == value:
            results = results[1:]
        if len(results) < k:
            return self.search(value, include_exact_match, k, num_extra_retrieve=num_extra_retrieve*2, num_recursive_calls=num_recursive_calls-1)
        return results[:k]