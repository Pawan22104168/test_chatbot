import os
from langchain_community.document_loaders import CSVLoader, UnstructuredExcelLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter

def load_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.csv':
        loader = CSVLoader(file_path)
    elif ext in ['.xls', '.xlsx']:
        loader = UnstructuredExcelLoader(file_path)
    elif ext == '.txt':
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    documents = loader.load()
    return documents

def split_documents(documents, chunk_size=500, chunk_overlap=50):
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    filepath = "data/Telco_Customer_Churn.xlsx"  # update to your data file path
    docs = load_file(filepath)
    print(f"Loaded {len(docs)} documents from {filepath}")

    chunks = split_documents(docs)
    print(f"Number of chunks after splitting: {len(chunks)}")
