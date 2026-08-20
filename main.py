from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

sentence_a = "I forgot my password."
sentence_b = "How do I reset my password?"
sentence_c = "I bought a new laptop."

embedding_a = model.encode(sentence_a)
embedding_b = model.encode(sentence_b)
embedding_c = model.encode(sentence_c)

similarity_ab = cosine_similarity(
    [embedding_a],
    [embedding_b]
)[0][0]

similarity_ac = cosine_similarity(
    [embedding_a],
    [embedding_c]
)[0][0]


print(f"Similarity between A and B: {similarity_ab:.4f}")
print(f"Similarity between A and C: {similarity_ac:.4f}")