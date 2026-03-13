"""
Document ingestion and Chroma index building.

Pipeline:
  raw docs  →  LangChain loaders  →  RecursiveCharacterTextSplitter
           →  HuggingFace embeddings  →  Chroma (persistent)

TODO: Add support for Word (.docx) and HTML loaders when needed.
"""
import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached-friendly HuggingFace embedding function.

    normalize_embeddings=True ensures cosine distance = 1 − cosine_similarity,
    keeping relevance scores in the intuitive [0, 1] range.
    """
    # TODO: Migrate to langchain_huggingface.HuggingFaceEmbeddings (langchain>=0.3)
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def load_documents(data_path: str):
    """Load .txt and .pdf files from *data_path* using LangChain loaders."""
    documents = []

    # Plain-text files
    txt_loader = DirectoryLoader(
        data_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True,
    )
    documents.extend(txt_loader.load())

    # PDF files (optional dependency: pypdf)
    try:
        from langchain_community.document_loaders import PyPDFLoader  # noqa: PLC0415

        pdf_loader = DirectoryLoader(
            data_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            silent_errors=True,
        )
        documents.extend(pdf_loader.load())
    except ImportError:
        logger.info("pypdf not installed — skipping PDF files.")

    logger.info("Loaded %d document(s) from %s", len(documents), data_path)
    return documents


# ---------------------------------------------------------------------------
# Text splitting
# ---------------------------------------------------------------------------

def split_documents(documents, chunk_size: int = 800, chunk_overlap: int = 100):
    """Split documents into overlapping chunks with Vietnamese-friendly separators."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Vietnamese text uses newlines and periods as natural boundaries
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split into %d chunks (chunk_size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_chroma_index(data_path: str = None, force_rebuild: bool = False) -> Chroma:
    """Build or load the Chroma vector store.

    Args:
        data_path:     Directory containing raw documents.  Defaults to RAW_DATA_PATH.
        force_rebuild: When True, always rebuild even if a persisted index exists.

    Returns:
        A ready-to-query Chroma instance.
    """
    data_path = data_path or settings.RAW_DATA_PATH
    db_path = settings.CHROMA_DB_PATH
    embeddings = get_embeddings()

    # Re-use existing index unless forced to rebuild
    if not force_rebuild and Path(db_path).exists() and any(Path(db_path).iterdir()):
        logger.info("Loading existing Chroma index from %s", db_path)
        return Chroma(
            collection_name=settings.CHROMA_COLLECTION,
            embedding_function=embeddings,
            persist_directory=db_path,
        )

    logger.info("Building new Chroma index …")
    documents = load_documents(data_path)
    if not documents:
        raise ValueError(
            f"No documents found in '{data_path}'. "
            "Add .txt or .pdf files to data/raw/ and run build_index.py again."
        )

    chunks = split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.CHROMA_COLLECTION,
        persist_directory=db_path,
        # Use cosine distance so that relevance = 1 − distance ∈ [0, 1]
        collection_metadata={"hnsw:space": "cosine"},
    )
    logger.info("Chroma index built and persisted at %s (%d chunks)", db_path, len(chunks))
    return vectorstore
