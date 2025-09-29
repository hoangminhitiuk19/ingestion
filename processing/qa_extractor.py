import re
import json
from typing import List, Dict, Any
import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

class QAExtractor:
    """Extract question-answer pairs from chunks using LLM"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.available = OPENAI_AVAILABLE and self.api_key is not None
        
        if self.available:
            self.client = OpenAI(api_key=self.api_key)
            print("✅ OpenAI client initialized for Q&A extraction")
        else:
            print("⚠️  OpenAI not available for Q&A extraction")
    
    def detect_table_structure(self, text: str) -> bool:
        """Detect if text contains table-like question-answer structure"""
        question_indicators = [
            r'\?',  # Question marks
            r'^What\s+',  # Questions starting with "What"
            r'^How\s+',   # Questions starting with "How"
            r'^Can\s+you', # Questions starting with "Can you"
            r'^Do\s+you',  # Questions starting with "Do you"
            r'^Have\s+you', # Questions starting with "Have you"
            r'^When\s+',   # Questions starting with "When"
            r'^Where\s+',  # Questions starting with "Where"
            r'^Why\s+',    # Questions starting with "Why"
            r'^Who\s+',    # Questions starting with "Who"
        ]
        
        question_count = 0
        for pattern in question_indicators:
            question_count += len(re.findall(pattern, text, re.MULTILINE | re.IGNORECASE))
        
        # If we have multiple questions, likely a Q&A structure
        return question_count >= 2
    
    def extract_qa_pairs_with_llm(self, text: str) -> List[Dict[str, str]]:
        """Extract question-answer pairs using LLM"""
        if not self.available:
            return []
        
        try:
            prompt = f"""
You are an expert at extracting question-answer pairs from interview transcripts and questionnaires.

Analyze the following text which contains interview questions and their corresponding answers. The text may have mixed questions and answers without clear separators.

Your task:
1. Identify individual questions
2. Match each question with its corresponding answer(s)
3. Return the results as a JSON array of objects with "question" and "answer" fields

Text to analyze:
{text}

Rules:
- Each question should be complete and grammatically correct
- Each answer should contain all relevant information for that question
- If an answer spans multiple lines or paragraphs, include all of it
- If a question has no clear answer, set answer to "No answer provided"
- If multiple related answers exist for one question, combine them logically

Return only valid JSON in this format:
[
  {{
    "question": "Complete question text?",
    "answer": "Complete answer text with all relevant details."
  }}
]
"""

            response = self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {"role": "system", "content": "You are an expert at extracting structured question-answer pairs from interview data. Always return valid JSON."},
                    {"role": "user", "content": prompt}
                ],
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Clean up the response if it has markdown formatting
            if response_text.startswith('```json'):
                response_text = response_text.replace('```json', '').replace('```', '').strip()
            
            qa_pairs = json.loads(response_text)
            return qa_pairs
            
        except Exception as e:
            print(f"⚠️  Warning: LLM extraction failed: {e}")
            return []
    
    def process_chunks(self, nodes: List[Any]) -> Dict[str, Any]:
        """Process all chunks for Q&A extraction"""
        results = []
        total_qa_pairs = 0
        
        for i, node in enumerate(nodes):
            chunk_id = f"chunk_{i+1}"
            content = node.get_content()
            
            result = {
                "chunk_id": chunk_id,
                "node_id": getattr(node, 'node_id', None),
                "has_table_structure": False,
                "qa_pairs": [],
                "original_content": content
            }
            
            # Check if this chunk contains table-like Q&A structure
            if self.detect_table_structure(content):
                result["has_table_structure"] = True
                print(f"📊 Detected Q&A structure in {chunk_id}")
                
                # Extract Q&A pairs using LLM
                if self.available:
                    qa_pairs = self.extract_qa_pairs_with_llm(content)
                    result["qa_pairs"] = qa_pairs
                    total_qa_pairs += len(qa_pairs)
                    print(f"   ✅ Extracted {len(qa_pairs)} Q&A pairs")
                else:
                    print("   ⚠️  LLM not available for Q&A extraction")
            
            results.append(result)
        
        return {
            "qa_results": results,
            "summary": {
                "total_qa_pairs": total_qa_pairs,
                "chunks_with_qa": sum(1 for r in results if r["has_table_structure"]),
                "extraction_enabled": self.available
            }
        }