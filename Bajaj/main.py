import os
import json
import textwrap
from PyPDF2 import PdfReader # For reading PDF content
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings # For creating embeddings
from langchain.vectorstores import FAISS # For efficient similarity search
from langchain.docstore.document import Document # To represent document chunks
import google.generativeai as genai # For interacting with Gemini LLM
import numpy as np # Required by FAISS for array handling

# --- Configuration ---
# IMPORTANT: Replace with your actual Gemini API Key
# You can get one from Google AI Studio: https://aistudio.google.com/app/apikey
GOOGLE_API_KEY = "AIzaSyBnE2ry6x4dtLsoCVccza6zu1Nk8I_0vAU"
genai.configure(api_key=GOOGLE_API_KEY)

# Initialize the Generative Model for text generation (e.g., for query parsing and decision making)
llm_model = genai.GenerativeModel('gemini-2.0-flash')

# Initialize the Embedding Model (using a local Sentence-Transformers model for simplicity)
# This model will be downloaded the first time it's used.
# For production, consider using Google's embedding models via genai.get_embedding() or cloud services.
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

# --- 1. Document Ingestion & Pre-processing ---

def read_pdf_text(pdf_path):
    """Reads text content from a PDF file."""
    text = ""
    try:
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            text += f"--- PAGE {i+1} ---\n" # Add page markers for better context
            text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
    return text

def get_document_chunks(pdf_paths):
    """
    Loads text from PDFs, splits it into chunks, and adds metadata.
    """
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Max characters per chunk
        chunk_overlap=200,    # Overlap between chunks to maintain context
        length_function=len,
        separators=["\n\n", "\n", " ", ""] # How to split the text
    )

    for pdf_path in pdf_paths:
        print(f"Processing document: {pdf_path}")
        raw_text = read_pdf_text(pdf_path)
        if not raw_text:
            print(f"Skipping empty or unreadable PDF: {pdf_path}")
            continue

        chunks = text_splitter.split_text(raw_text)
        for i, chunk in enumerate(chunks):
            # Extract page number from the chunk if available, or use a general index
            page_info = "N/A"
            if "--- PAGE" in chunk:
                try:
                    page_line = next(line for line in chunk.split('\n') if "--- PAGE" in line)
                    page_info = page_line.strip().replace("--- ", "").replace(" ---", "")
                except StopIteration:
                    pass # Keep N/A if page marker not found in this specific chunk

            doc = Document(
                page_content=chunk,
                metadata={
                    "source": os.path.basename(pdf_path),
                    "chunk_id": f"{os.path.basename(pdf_path)}_{i}",
                    "page_info": page_info
                }
            )
            all_chunks.append(doc)
    return all_chunks

# --- 2. Create Vector Store ---

def create_vector_store(text_chunks):
    """
    Creates a FAISS vector store from document chunks.
    """
    print("Creating vector store...")
    if not text_chunks:
        print("No text chunks to create vector store from.")
        return None
    vector_store = FAISS.from_documents(text_chunks, embeddings)
    print("Vector store created.")
    return vector_store

# --- 3. Query Understanding (NLU) ---

def parse_query(query_text):
    """
    Uses LLM to parse natural language query into structured JSON.
    """
    print(f"Parsing query: '{query_text}'")
    prompt = textwrap.dedent(f"""
    Extract the following entities from the user's insurance claim query into a JSON object.
    Entities to extract: 'age', 'gender', 'medical_procedure', 'location', 'policy_duration'.
    If an entity is not explicitly mentioned or inferable, set its value to 'N/A'.

    Query: "{query_text}"

    Output format:
    ```json
    {{
      "age": "value_or_N/A",
      "gender": "value_or_N/A",
      "medical_procedure": "value_or_N/A",
      "location": "value_or_N/A",
      "policy_duration": "value_or_N/A"
    }}
    ```
    """)

    try:
        response = llm_model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(response_mime_type="application/json")
        )
        # The response.text will be a string containing the JSON. Parse it.
        parsed_data = json.loads(response.text)
        print("Query parsed successfully:")
        print(json.dumps(parsed_data, indent=2))
        return parsed_data
    except Exception as e:
        print(f"Error parsing query with LLM: {e}")
        # Fallback to a basic structure if LLM parsing fails
        return {
            "age": "N/A",
            "gender": "N/A",
            "medical_procedure": query_text, # Use raw query as procedure if parsing fails
            "location": "N/A",
            "policy_duration": "N/A"
        }

# --- 4. Information Retrieval (Semantic Search) ---

def retrieve_relevant_clauses(vector_store, parsed_query, k=5):
    """
    Retrieves top K relevant document chunks based on the parsed query.
    """
    if not vector_store:
        print("Vector store not initialized. Cannot retrieve clauses.")
        return []

    # Create a more descriptive query for retrieval
    retrieval_query = (
        f"Insurance coverage for a {parsed_query.get('age', 'N/A')} "
        f"{parsed_query.get('gender', 'N/A')} undergoing {parsed_query.get('medical_procedure', 'N/A')} "
        f"in {parsed_query.get('location', 'N/A')} with a policy duration of {parsed_query.get('policy_duration', 'N/A')}. "
        "Look for details on coverage, exclusions, waiting periods, and sub-limits related to this procedure and policy age."
    )
    print(f"Retrieving clauses for: '{retrieval_query}'")

    # Perform similarity search
    retrieved_docs = vector_store.similarity_search(retrieval_query, k=k)

    print(f"Retrieved {len(retrieved_docs)} relevant clauses.")
    return retrieved_docs

# --- 5. Decision Logic & Evaluation ---

def make_decision(parsed_query, retrieved_clauses):
    """
    Uses LLM to evaluate parsed query and retrieved clauses to make a decision.
    """
    print("Making decision based on retrieved clauses...")

    # Format retrieved clauses for the LLM prompt
    clauses_text = ""
    if retrieved_clauses:
        for i, doc in enumerate(retrieved_clauses):
            clauses_text += f"--- Clause {i+1} from {doc.metadata.get('source', 'Unknown Source')} ({doc.metadata.get('page_info', 'N/A')}) ---\n"
            clauses_text += doc.page_content + "\n\n"
    else:
        clauses_text = "No specific relevant clauses were retrieved from the documents."

    prompt = textwrap.dedent(f"""
    You are an intelligent insurance policy evaluation system.
    Analyze the following insurance claim details and provided policy clauses to determine the coverage decision.

    **Claim Details:**
    {json.dumps(parsed_query, indent=2)}

    **Relevant Policy Clauses (from documents):**
    {clauses_text}

    **Instructions:**
    1.  **Decision:** Determine if the claim is "Approved", "Rejected", or "Needs More Info".
    2.  **Amount:** If approved, estimate a plausible "Amount" (e.g., "Up to ₹X Lakhs", "N/A" if not specified or rejected).
    3.  **Justification:**
        * Provide a concise "Summary" of the decision.
        * List each "Clause" that directly supports your decision. For each clause, include:
            * "Policy": The name of the policy document (e.g., "ICICI Lombard (ICIHLIP22012V012223.pdf)").
            * "Clause_Type": A brief description of what the clause is about (e.g., "Specified disease/procedure waiting period", "Pre-Existing Diseases exclusion", "Sub-limits").
            * "Reference": The exact page/section reference from the document (e.g., "Page 18, Section 2. Code- Excl02").
            * "Applicability": Explain how this clause applies to the current claim (e.g., "Policy duration (3 months) is less than the 24-month waiting period for joint replacements.").
        * Add "Additional_Notes" for any other relevant observations or caveats (e.g., if the type of surgery was not explicitly found, or if it depends on pre-existing condition status).

    **Output strictly in JSON format:**
    ```json
    {{
      "Decision": "Approved | Rejected | Needs More Info",
      "Amount": "N/A | Up to ₹X Lakhs | Specific Amount",
      "Justification": {{
        "Summary": "Concise summary of the decision.",
        "Clauses": [
          {{
            "Policy": "Policy Name",
            "Clause_Type": "Type of Clause",
            "Reference": "Document Reference",
            "Applicability": "Explanation of applicability"
          }}
          // Add more clause objects as needed
        ],
        "Additional_Notes": "Any other relevant notes."
      }}
    }}
    ```
    """)

    try:
        response = llm_model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(response_mime_type="application/json")
        )
        decision_data = json.loads(response.text)
        print("Decision made successfully:")
        print(json.dumps(decision_data, indent=2))
        return decision_data
    except Exception as e:
        print(f"Error making decision with LLM: {e}")
        return {
            "Decision": "Needs More Info",
            "Amount": "N/A",
            "Justification": {
                "Summary": "Could not process decision due to an internal error or insufficient information.",
                "Clauses": [],
                "Additional_Notes": f"Error: {e}"
            }
        }

# --- Main System Flow ---

def run_insurance_query_system(query_text, pdf_file_paths):
    """
    Orchestrates the entire query-retrieval and decision-making process.
    """
    print("\n--- Starting Insurance Query System ---")

    # 1. Load and process documents
    text_chunks = get_document_chunks(pdf_file_paths)
    if not text_chunks:
        print("No documents processed. Exiting.")
        return {
            "Decision": "Needs More Info",
            "Amount": "N/A",
            "Justification": {
                "Summary": "No policy documents could be loaded or processed.",
                "Clauses": [],
                "Additional_Notes": "Please ensure PDF files are accessible and readable."
            }
        }

    # 2. Create vector store
    vector_store = create_vector_store(text_chunks)
    if not vector_store:
        print("Vector store could not be created. Exiting.")
        return {
            "Decision": "Needs More Info",
            "Amount": "N/A",
            "Justification": {
                "Summary": "Failed to create a searchable index from policy documents.",
                "Clauses": [],
                "Additional_Notes": "Embedding model or document processing might have failed."
            }
        }

    # 3. Parse the user query
    parsed_query = parse_query(query_text)

    # 4. Retrieve relevant clauses
    retrieved_clauses = retrieve_relevant_clauses(vector_store, parsed_query)

    # 5. Make a decision
    final_decision = make_decision(parsed_query, retrieved_clauses)

    print("\n--- System Process Complete ---")
    return final_decision

# --- Example Usage (for your hackathon testing) ---
if __name__ == "__main__":
    # Create dummy PDF files for demonstration
    # In your hackathon, these would be actual files uploaded by the user
    dummy_pdf_content = {
        'ICIHLIP22012V012223.pdf': textwrap.dedent("""
        --- PAGE 1 ---
        This is a sample clause from ICICI Lombard policy.
        --- PAGE 10 ---
        15. Sub-limits applicable: Treatment for breakage of long bones/Joint replacements are covered up to ₹3,50,000 for 10L sum insured.
        --- PAGE 17 ---
        1. Code-Excl01: Pre-Existing Diseases (PED): Expenses related to the treatment of a pre-existing Disease (PED) and its direct complications shall be excluded until the expiry of 24 months of continuous coverage after the date of inception of the first policy.
        2. Code-Excl02: Specified disease/procedure waiting period: Expenses related to the treatment of listed Conditions, surgeries/treatments (e.g., Surgeries for joint replacements) shall be excluded until the expiry of 24 months of continuous coverage after the date of inception of the first policy with us. This exclusion shall not be applicable for claims arising due to an accident.
        --- PAGE 19 ---
        4. Code-Excl03: 30-day waiting period: Expenses related to the treatment of any illness within 30 days from the first policy commencement date shall be excluded except claims arising due to an accident.
        --- PAGE 24 ---
        18. Zone based Premium: Zone B includes Maharashtra (excluding Mumbai, Thane, Navi Mumbai). Additional zone based Co-Payment would be levied if treatment is taken in a higher zone.
        --- PAGE 31 ---
        Pune falls under Maharashtra, which is part of Zone B.
        """),
        'HDFHLIP23024V072223.pdf': textwrap.dedent("""
        --- PAGE 1 ---
        HDFC ERGO Easy Health Policy.
        --- PAGE 16 ---
        Section C.1.ii.f) Orthopaedic: Joint replacement surgeries are listed under the Specified disease/procedure waiting period (Code - Exc102), which is 24 months of continuous coverage.
        --- PAGE 17 ---
        Section C.1.iii.a) Pre-Existing Diseases - Code - Excl01: Excludes PEDs and their complications until the expiry of 36 months of continuous coverage.
        --- PAGE 15 ---
        Section C.1.i.a) 30-day waiting period - Code - Excl03: Excludes treatment of any illness within 30 days from the first policy commencement date except claims arising due to an accident.
        --- PAGE 26 ---
        2. Specific General Terms & Conditions: a. Geography: Tier 2: Rest of India- All other cities. Pune would fall under Tier 2.
        """),
        'BAJHLIP23020V012223.pdf': textwrap.dedent("""
        --- PAGE 1 ---
        Bajaj Allianz Global Health Care Policy.
        --- PAGE 20 ---
        1) Pre-Existing Diseases (Code -Exc101): Expenses related to the treatment of a Pre-Existing Disease (PED) and its direct complications shall be excluded until the expiry of 36 months of continuous coverage.
        2) Specified disease/procedure waiting period (Code - Exc102): Expenses related to the treatment of listed Conditions, surgeries/treatments (e.g., Joint replacement surgery) shall be excluded until the expiry of 24 months of continuous coverage. This exclusion shall not be applicable for claims arising due to an Accident.
        --- PAGE 21 ---
        27. Joint replacement surgery is listed under specified disease/procedure waiting period.
        3) 30-day waiting period (Code - Excl03): Expenses related to the treatment of any Illness within 30 days from the first Policy commencement date shall be excluded except claims arising due to an Accident.
        --- PAGE 43 ---
        Annexure I- List of Day Care Procedures: Includes Arthroscopic Repair of ACL tear knee, Arthroscopic Meniscectomy - Knee, Repair of knee cap tendon, Fixation of knee joint.
        --- PAGE 49 ---
        Annexure III: Indicative list of Modern Treatment Methods and Advancement in Technologies: Includes Robotic surgeries.
        --- PAGE 43 ---
        Pune - Insurance Ombudsman: Maharashtra, Areas of Navi Mumbai and Thane (excluding Mumbai Metropolitan Region).
        """)
    }

    # Create dummy PDF files for demonstration purposes
    # In your hackathon, you would replace this with actual file uploads.
    # Make sure to create a 'temp_pdfs' directory if it doesn't exist
    if not os.path.exists("temp_pdfs"):
        os.makedirs("temp_pdfs")

    pdf_paths_for_demo = []
    for filename, content in dummy_pdf_content.items():
        file_path = os.path.join("temp_pdfs", filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        pdf_paths_for_demo.append(file_path)
    print("Dummy PDF files created for demonstration in 'temp_pdfs' directory.")

    # --- Run the system with a sample query ---
    sample_query = "46-year-old male, knee surgery in Pune, 3-month-old insurance policy"
    result = run_insurance_query_system(sample_query, "./ICIHLIP22012V012223.pdf")

    print("\n--- Final Decision Output ---")
    print(json.dumps(result, indent=2))

    # Clean up dummy PDF files
    for file_path in pdf_paths_for_demo:
        os.remove(file_path)
    os.rmdir("temp_pdfs")
    print("\nCleaned up dummy PDF files.")