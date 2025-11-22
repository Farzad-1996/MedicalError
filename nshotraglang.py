import os
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate 
from langgraph.graph import StateGraph, START
from typing_extensions import TypedDict, List

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model_name = "gpt-4.1"
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

def load_vector_database(collection_name):
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="/projects/ouzuner/fahmed34/Error/chroma_langchain_db"
    )

def setup_llm():
    return ChatOpenAI(model=model_name, temperature =0)


def create_rag_system(vector_store, llm, top_k):
    prompt_template = """The following is a medical narrative about a patient. You are a skilled medical doctor reviewing the clinical text.
The text is either correct or contains one error. The text has one sentence per line. Each line starts with the sentence ID,
followed by a pipe character then the sentence to check. Check every sentence of the text. If the text is correct return the
following output: CORRECT. If the text has a medical error related to treatment, management, cause, or diagnosis, return
the sentence id of the sentence containing the error, followed by a space, and then a corrected version of the sentence.
Finding and correcting the error requires medical knowledge and reasoning.
Here are some general tips and reasoning strategies to help identify errors:
    • Match diagnosis with findings: Ensure that the final diagnosis logically fits with the symptoms, physical exam findings, imaging, and laboratory results.
    • Check temporal and causal logic: Make sure events follow a medically reasonable timeline and causal relationships are plausible.
    • Evaluate consistency: Look for internal contradictions between sentences, such as symptoms that don’t match the diagnosis or test results that rule out the stated condition.
    • Recognize typical patterns: Use knowledge of common disease presentations (e.g., infection patterns, typical imaging findings, CSF profiles) to detect mismatches.
    • Be cautious with rare entities: If a rare condition is mentioned, make sure it is well-supported by the findings and not confused with a more common explanation.
    • Watch for misused medical terms: Confirm that terminology is used correctly and appropriately in the context of the case.
    • Do not worry about grammatical or English errors. We are focused on identifying a potential mistake made in the medical process only.
Here are some examples:

{context}

End of All Examples.

Now analyze the following clinical report and give your output:
{term}
"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    class State(TypedDict):
        term: str
        context: List[Document]
        answer: str

    def retrieve(state: State):
        try:
            docs = vector_store.similarity_search(state["term"], k=top_k)
            return {"context": docs}
        except Exception as e:
            print(f"Retrieval failed: {e}")
            return {"context": []}

    def generate(state: State):
        context_str = "\n\n".join(doc.page_content for doc in state["context"])
        messages = prompt.format_messages(term=state["term"], context=context_str)  
        try:
            response = llm.invoke(messages)
            return {"answer": response.content}
        except Exception as e:
            print(f"Generation failed: {e}")
            return {"answer": "ERROR"}

    graph = (
        StateGraph(State)
        .add_sequence([retrieve, generate])
        .add_edge(START, "retrieve")
        .compile()
    )

    return graph


def process_reports_to_txt(rag_graph, df: pd.DataFrame, input_col: str, id_col: str, output_txt_path: str):
    print(f"Processing {len(df)} clinical reports...")
    with open(output_txt_path, "w", encoding="utf-8") as f:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Running RAG"):
            text_id = row[id_col]
            input_text = row[input_col] if pd.notna(row[input_col]) else ""
            try:
                result = rag_graph.invoke({"term": input_text})
                prediction = result["answer"].strip()
                f.write(f"{text_id} {prediction}\n")
            except Exception as e:
                print(f"Failed on {text_id}: {e}")
                f.write(f"{text_id} ERROR\n")

if __name__ == "__main__":
    collection_name = "MEDIQA_ERROR_CORRECTION"
    vector_store = load_vector_database(collection_name)
    llm = setup_llm()
    rag_graph = create_rag_system(vector_store, llm, top_k=10)

    test_path = "/projects/ouzuner/fahmed34/Error/test_data/MEDEC-MSUW-TestSet-with-GroundTruth-and-ErrorType.csv"
    df = pd.read_csv(test_path)
    df["Sentences"] = df["Sentences"].fillna("").astype(str)

    output_txt = "/projects/ouzuner/fahmed34/Error/results/MEDEC-MSUW-RAG-gpt4.1-lang_rag_10shot_updated.txt"
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)

    process_reports_to_txt(
        rag_graph=rag_graph,
        df=df,
        input_col="Sentences",
        id_col="Text ID",
        output_txt_path=output_txt
    )

    print(f"Predictions saved to: {output_txt}")
