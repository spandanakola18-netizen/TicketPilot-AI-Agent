
import os
import json
import hashlib
import math
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# ----------------------------------
# 1. PROJECT CONFIGURATION
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
POLICY_DIR = BASE_DIR / "policies"
CACHE_FILE = BASE_DIR / "policy_embeddings.json"

EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 300
SIMILARITY_THRESHOLD = 0.35

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=api_key)


# ----------------------------------
# 2. SPLIT TEXT INTO CHUNKS
# ----------------------------------

def chunk_text(text, chunk_size=CHUNK_SIZE):

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# ----------------------------------
# 3. GENERATE HASH
# ----------------------------------

def get_hash(text):

    content = EMBEDDING_MODEL + ":" + text

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# ----------------------------------
# 4. LOAD EMBEDDING CACHE
# ----------------------------------

def load_cache():

    if not CACHE_FILE.exists():

        print("No embedding cache found. Creating new cache.")
        return {}

    try:

        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            cache = json.load(file)

        print("Existing embedding cache loaded!")

        return cache

    except (json.JSONDecodeError, OSError) as error:

        print("Could not read cache:", error)
        return {}


# ----------------------------------
# 5. SAVE EMBEDDING CACHE
# ----------------------------------

def save_cache(cache):

    with open(CACHE_FILE, "w", encoding="utf-8") as file:

        json.dump(cache, file, indent=2)

    print("Embedding cache saved at:")
    print(CACHE_FILE)


# ----------------------------------
# 6. CREATE GEMINI EMBEDDING
# ----------------------------------

def create_embedding(text):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    return list(response.embeddings[0].values)


# ----------------------------------
# 7. LOAD POLICY DOCUMENTS
# ----------------------------------

def load_policy_documents():

    documents = []

    if not POLICY_DIR.exists():

        raise FileNotFoundError(
            f"Policies folder not found: {POLICY_DIR}"
        )

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    if not policy_files:

        raise FileNotFoundError(
            "No .txt policy documents found in policies folder."
        )

    for file_path in policy_files:

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        chunks = chunk_text(content)

        for index, chunk in enumerate(chunks):

            documents.append({
                "source": file_path.name,
                "chunk_id": index + 1,
                "text": chunk
            })

    return documents


# ----------------------------------
# 8. BUILD POLICY KNOWLEDGE BASE
# ----------------------------------

def build_policy_index():

    print("\nBuilding policy knowledge base...")

    documents = load_policy_documents()
    cache = load_cache()

    cache_updated = False

    for document in documents:

        chunk = document["text"]
        chunk_hash = get_hash(chunk)

        if chunk_hash in cache:

            print(
                f"Using cached embedding: "
                f"{document['source']} - "
                f"Chunk {document['chunk_id']}"
            )

            embedding = cache[chunk_hash]["embedding"]

        else:

            print(
                f"Generating embedding: "
                f"{document['source']} - "
                f"Chunk {document['chunk_id']}"
            )

            embedding = create_embedding(chunk)

            cache[chunk_hash] = {
                "embedding": embedding
            }

            cache_updated = True

        document["embedding"] = embedding

    if cache_updated:

        save_cache(cache)

    else:

        print("All document embeddings reused from cache.")

    print("\nTotal policy chunks:", len(documents))

    return documents


# ----------------------------------
# 9. COSINE SIMILARITY
# ----------------------------------

def cosine_similarity(vector_a, vector_b):

    if len(vector_a) != len(vector_b):

        raise ValueError(
            "Embedding dimensions do not match."
        )

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    norm_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# ----------------------------------
# 10. BUILD POLICY INDEX
# ----------------------------------

POLICY_DOCUMENTS = build_policy_index()


# ----------------------------------
# 11. SEARCH POLICY DOCUMENTS
# ----------------------------------

def search_policy_docs(query: str):

    # Fixed number of results.
    # Only query is exposed to Gemini.

    top_k = 3

    if not query or not query.strip():

        return {
            "results": [],
            "message": "Please provide a policy search question."
        }

    print("\nSearching policy documents...")
    print("Policy question:", query)

    query_embedding = create_embedding(query)

    results = []

    for document in POLICY_DOCUMENTS:

        score = cosine_similarity(
            query_embedding,
            document["embedding"]
        )

        results.append({

            "source": document["source"],
            "chunk_id": document["chunk_id"],
            "text": document["text"],
            "similarity": round(score, 4)

        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    relevant_results = [

        item for item in results

        if item["similarity"] >= SIMILARITY_THRESHOLD

    ]

    relevant_results = relevant_results[:top_k]

    if not relevant_results:

        return {

            "results": [],

            "message": (
                "No sufficiently relevant policy was found. "
                "The policy cannot be confirmed."
            )

        }

    return {

        "results": relevant_results,

        "message": "Relevant policy documents found."

    }


# ----------------------------------
# 12. TEST THE RAG SYSTEM
# ----------------------------------

if __name__ == "__main__":

    print("\nTesting policy search...")

    question = input(
        "\nEnter your policy question: "
    )

    response = search_policy_docs(question)

    print("\n========== SEARCH RESULTS ==========")

    print("Status:", response["message"])

    for result in response["results"]:

        print("\nSource:", result["source"])
        print("Chunk ID:", result["chunk_id"])
        print("Similarity:", result["similarity"])
        print("Policy:", result["text"])

    print("\n========== TEST COMPLETED ==========")
