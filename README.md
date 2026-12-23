#### My implementation of Retrieval-Augmented Generation

* All articles are pulled from [dev.to](https://dev.to/) and embeded
* Milvus (vector database) stores all embeddings
* After relevant info was found, it's inserted into prompt and sent to an LLM

Uses Approximate Nearest Neighbor (ANN) vector search to retrieve relevant context for grounded LLM generation
