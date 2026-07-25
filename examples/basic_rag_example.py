import os #lets u access  environments variables
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI #client library to interact with openAi models
import chromadb #vector database library that stores embeddings for fast semantic search
from chromadb.utils import embedding_functions

# 1. Initialize OpenAI Client (Make sure your API key is in your environment variables)
# Set via terminal: export OPENAI_API_KEY="your-key-here"
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# 2. Setup Vector Database (ChromaDB runs locally in-memory for testing)
chroma_client = chromadb.Client()

# Use OpenAI's embedding model to convert text into mathematical coordinates
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ.get("OPENAI_API_KEY"),
    model_name="text-embedding-3-small"
)

# Create a collection (database table)
collection = chroma_client.create_collection(
    name="university_knowledge_base", 
    embedding_function=openai_ef
)

# 3. Simulate Private Enterprise Data (Information the AI doesn't know publicly)
private_documents = [
    "Course CS401 grading policy: Midterms are 30%, Finals are 50%, and Projects are 20%. Passing grade is 55%.",
    "Professor Tan's office hours are Tuesdays and Thursdays from 2 PM to 4 PM at Block AS6, Room 04-21.",
    "The campus AI innovation lab will be closed for maintenance from June 15 to June 20, 2026."
]

# Generate simple unique IDs for the data entries
doc_ids = [f"id_{i}" for i in range(len(private_documents))]

# Insert the data into the vector database (This automatically handles the embedding step)
collection.add(
    documents=private_documents,
    ids=doc_ids
)

# 4. Handle a User Query
user_query = "Where and when can I meet Professor Tan?"

# Search the database for the text segments that are mathematically closest to the user's question
search_results = collection.query(
    query_texts=[user_query],
    n_results=1 # Retrieve the top 1 most relevant match
)

# Extract the retrieved raw text
retrieved_context = search_results['documents'][0][0]
print(f"--- [DB RETRIEVAL SUCCESS] ---\nRetrieved Context: {retrieved_context}\n")

# 5. Generate AI Response Using the Retrieved Context
system_instruction = (
    "You are a helpful university AI assistant. Answer the user's question "
    "truthfully using ONLY the provided context. If the answer cannot be found, say 'I do not know'."
)

augmented_prompt = f"Context: {retrieved_context}\n\nQuestion: {user_query}"

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": augmented_prompt}
    ],
    temperature=0.2 # Low temperature reduces creative hallucinations
)

print(f"--- [AI GENERATED ANSWER] ---\n{response.choices[0].message.content}")