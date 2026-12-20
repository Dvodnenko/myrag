#### This is an implementation of KNN algorithm in a small songs recommendation system


* "nomic-embed-text" embedding model turns texts with songs' descriptions into 768-dim vectors
* MilvusDB (vector database) serves as vectors storage
* app requests song description, embeds user's request and returns most similar ones (top k)

This application uses exact KNN solution because there isn't much data (30 songs/vectors only);
as amount of data rises, some ANN implementation is a natural extension.
