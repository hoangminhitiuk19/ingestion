from pathlib import Path
from typing import Dict, Any, List
import json

from .document_parser import DocumentParser
from .chunking_engine import ChunkingEngine
from .qa_extractor import QAExtractor

class IngestionPipeline:
    """Main orchestration for document ingestion pipeline"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Initialize components
        self.parser = DocumentParser(use_docling=self.config.get('use_docling', False))
        self.chunker = ChunkingEngine(
            chunk_size=self.config.get('chunk_size', 1024),
            chunk_overlap=self.config.get('chunk_overlap', 20)
        )
        self.qa_extractor = QAExtractor(api_key=self.config.get('openai_api_key'))
        
        print("✅ IngestionPipeline initialized")
    
    def process_document(self, file_path: Path, output_dir: Path) -> Dict[str, Any]:
        """Process a single document through the full pipeline"""
        
        print(f"\n🚀 Starting pipeline for: {file_path.name}")
        
        # 1. Parse document
        print(f"📖 Step 1: Parsing document...")
        documents = self.parser.parse_document(file_path)
        doc_info = self.parser.get_document_info(file_path)
        print(f"   ✅ Parsed into {len(documents)} document objects")
        
        # 2. Chunk document
        print(f"✂️  Step 2: Chunking document...")
        nodes = self.chunker.chunk_documents(documents, use_docling=self.config.get('use_docling', False))
        chunk_stats = self.chunker.analyze_chunks(nodes)
        print(f"   ✅ Created {chunk_stats['total_chunks']} chunks")
        
        # 3. Extract Q&A pairs
        print(f"🧠 Step 3: Extracting Q&A relationships...")
        qa_results = self.qa_extractor.process_chunks(nodes)
        print(f"   ✅ Extracted {qa_results['summary']['total_qa_pairs']} Q&A pairs")
        
        # 4. Save results
        print(f"💾 Step 4: Saving results...")
        results = self._save_results(file_path, output_dir, doc_info, nodes, chunk_stats, qa_results)
        
        print(f"🎉 Pipeline complete!")
        print(f"   📦 Chunks: {chunk_stats['total_chunks']}")
        print(f"   🧠 Q&A pairs: {qa_results['summary']['total_qa_pairs']}")
        print(f"   📁 Output: {output_dir}")
        
        return results
    
    def _save_results(self, file_path: Path, output_dir: Path, doc_info: Dict, 
                     nodes: List, chunk_stats: Dict, qa_results: Dict) -> Dict[str, Any]:
        """Save all output files"""
        output_dir.mkdir(exist_ok=True)
        base_name = file_path.stem
        
        # Save chunks
        chunks_file = output_dir / f"{base_name}_chunks.txt"
        self._save_chunks_file(chunks_file, doc_info, nodes, chunk_stats, qa_results)
        
        # Save Q&A pairs
        qa_file = output_dir / f"{base_name}_qa_pairs.json"
        self._save_qa_file(qa_file, doc_info, qa_results)
        
        # Save summary
        summary_file = output_dir / f"{base_name}_summary.json"
        summary = self._create_summary(doc_info, chunk_stats, qa_results, nodes)
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        return {
            "chunks_file": str(chunks_file),
            "qa_file": str(qa_file),
            "summary_file": str(summary_file),
            "stats": {**chunk_stats, **qa_results['summary']}
        }
    
    def _save_chunks_file(self, file_path: Path, doc_info: Dict, nodes: List, 
                         chunk_stats: Dict, qa_results: Dict):
        """Save chunks to text file"""
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(f"Document: {doc_info['name']}\n")
            f.write(f"File type: {doc_info['mime_type']}\n")
            f.write(f"File size: {doc_info['size_bytes']:,} bytes\n")
            f.write(f"Processing approach: Standard LlamaIndex\n")
            f.write(f"Total chunks: {chunk_stats['total_chunks']}\n")
            f.write(f"Total Q&A pairs: {qa_results['summary']['total_qa_pairs']}\n")
            f.write("=" * 50 + "\n\n")
            
            for i, node in enumerate(nodes):
                f.write(f"CHUNK {i+1}\n")
                f.write(f"Length: {len(node.get_content())} characters\n")
                f.write(f"Node ID: {getattr(node, 'node_id', 'N/A')}\n")
                f.write(f"Content:\n{node.get_content()}\n")
                f.write(f"Metadata: {node.metadata}\n")
                f.write("-" * 50 + "\n\n")
    
    def _save_qa_file(self, file_path: Path, doc_info: Dict, qa_results: Dict):
        """Save Q&A pairs to JSON file"""
        qa_export = {
            "document": doc_info,
            "extraction_summary": qa_results['summary'],
            "qa_results": qa_results['qa_results']
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(qa_export, f, indent=2, ensure_ascii=False)
    
    def _create_summary(self, doc_info: Dict, chunk_stats: Dict, qa_results: Dict, nodes: List) -> Dict:
        """Create summary JSON"""
        return {
            "document": doc_info,
            "processing": {
                "approach": "Standard LlamaIndex",
                **chunk_stats,
                "parser_type": "SentenceSplitter"
            },
            "qa_extraction": qa_results['summary'],
            "chunks": [
                {
                    "id": i + 1,
                    "node_id": getattr(node, 'node_id', None),
                    "length": len(node.get_content()),
                    "has_qa_structure": qa_results['qa_results'][i]["has_table_structure"],
                    "qa_pairs_count": len(qa_results['qa_results'][i]["qa_pairs"]),
                    "preview": node.get_content()[:100] + "..." if len(node.get_content()) > 100 else node.get_content()
                }
                for i, node in enumerate(nodes)
            ]
        }