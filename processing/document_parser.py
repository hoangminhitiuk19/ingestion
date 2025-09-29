from pathlib import Path
from typing import List, Dict, Any, Optional
import mimetypes

try:
    from llama_index.core import SimpleDirectoryReader
    from llama_index.readers.file import PDFReader, DocxReader
    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False

class DocumentParser:
    """Core document parsing functionality"""
    
    def __init__(self, use_docling: bool = False):
        if not LLAMAINDEX_AVAILABLE:
            raise ImportError("LlamaIndex not available. Install with: pip install llama-index-core llama-index-readers-file")
        
        self.use_docling = use_docling
        self._setup_readers()
    
    def _setup_readers(self):
        """Initialize document readers"""
        if self.use_docling:
            try:
                from llama_index.readers.docling import DoclingReader
                self.docling_reader = DoclingReader(export_type=DoclingReader.ExportType.JSON)
                print("✅ Using Docling reader")
            except ImportError:
                print("⚠️  Docling not available, falling back to standard readers")
                self.use_docling = False
                self._setup_fallback_readers()
        else:
            self._setup_fallback_readers()
    
    def _setup_fallback_readers(self):
        """Setup standard LlamaIndex readers"""
        self.file_extractors = {
            '.pdf': PDFReader(),
            '.docx': DocxReader(),
            '.doc': DocxReader()
        }
        print("✅ Using standard LlamaIndex readers")
    
    def parse_document(self, file_path: Path) -> List[Any]:
        """Parse a single document"""
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        if self.use_docling:
            return self.docling_reader.load_data(file=file_path)
        else:
            reader = SimpleDirectoryReader(
                input_files=[str(file_path)],
                file_extractor=self.file_extractors
            )
            return reader.load_data()
    
    def get_document_info(self, file_path: Path) -> Dict[str, Any]:
        """Get document metadata"""
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        mime_type, _ = mimetypes.guess_type(str(file_path))
        return {
            "name": file_path.name,
            "path": str(file_path),
            "size_bytes": file_path.stat().st_size,
            "mime_type": mime_type or 'text/plain'
        }