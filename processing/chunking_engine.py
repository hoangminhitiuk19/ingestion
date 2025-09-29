from typing import List, Dict, Any

try:
    from llama_index.core.node_parser import SentenceSplitter
    LLAMAINDEX_AVAILABLE = True
except ImportError:
    LLAMAINDEX_AVAILABLE = False

class ChunkingEngine:
    """Handles document chunking with multiple strategies"""
    
    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 20):
        if not LLAMAINDEX_AVAILABLE:
            raise ImportError("LlamaIndex not available. Install with: pip install llama-index-core")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._setup_parsers()
    
    def _setup_parsers(self):
        """Initialize chunking parsers"""
        try:
            from llama_index.node_parser.docling import DoclingNodeParser
            self.docling_parser = DoclingNodeParser()
            self.has_docling = True
            print("✅ Docling parser available")
        except ImportError:
            self.has_docling = False
            print("⚠️  Docling parser not available")
        
        self.sentence_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separator=" "
        )
        print("✅ SentenceSplitter initialized")
    
    def chunk_documents(self, documents: List[Any], use_docling: bool = False) -> List[Any]:
        """Chunk documents using specified strategy"""
        if use_docling and self.has_docling:
            print("🔧 Using Docling parser for chunking")
            return self.docling_parser.get_nodes_from_documents(documents)
        else:
            print("🔧 Using SentenceSplitter for chunking")
            return self.sentence_splitter.get_nodes_from_documents(documents)
    
    def analyze_chunks(self, nodes: List[Any]) -> Dict[str, Any]:
        """Analyze chunk statistics"""
        if not nodes:
            return {
                "total_chunks": 0,
                "avg_length": 0,
                "min_length": 0,
                "max_length": 0,
                "total_characters": 0
            }
        
        chunk_lengths = [len(node.get_content()) for node in nodes]
        return {
            "total_chunks": len(nodes),
            "avg_length": sum(chunk_lengths) / len(chunk_lengths),
            "min_length": min(chunk_lengths),
            "max_length": max(chunk_lengths),
            "total_characters": sum(chunk_lengths)
        }