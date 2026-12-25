#### My implementation of Retrieval-Augmented Generation

All articles are fetched from [dev.to](https://dev.to/) and split into sections. Sections are then stored in Milvus (vector database).
On user input, similar sections are retrieved, but entire corresponding articles are augmented into prompt (Parent-Child Retrieval).

Uses Approximate Nearest Neighbor (ANN) vector search to retrieve relevant sections for grounded LLM generation.
