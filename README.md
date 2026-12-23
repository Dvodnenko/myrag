#### This is an implementation of ANN algorithm in a small songs recommendation system


* "nomic-embed-text" embedding model turns texts with songs' descriptions into 768-dim vectors
* MilvusDB (vector database) serves as vectors storage
* app requests song description, embeds user's request and returns most similar ones (top k)
