import re
from typing import List, Dict, Any

class CandidateAwareChunking:
    @staticmethod
    def recursive_chunk(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Recursively splits text on standard delimiters (double newlines, single newlines, spaces).
        """
        delimiters = ["\n\n", "\n", " ", ""]
        
        def split_text(txt: str, current_delim_idx: int) -> List[str]:
            if len(txt) <= chunk_size:
                return [txt]
            if current_delim_idx >= len(delimiters):
                # Hard slice as fallback
                return [txt[i:i + chunk_size] for i in range(0, len(txt), chunk_size - overlap)]
                
            delim = delimiters[current_delim_idx]
            parts = txt.split(delim)
            
            chunks = []
            current_chunk = ""
            for part in parts:
                if len(current_chunk) + len(part) + (len(delim) if current_chunk else 0) <= chunk_size:
                    current_chunk += (delim if current_chunk else "") + part
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    
                    if len(part) > chunk_size:
                        sub_chunks = split_text(part, current_delim_idx + 1)
                        current_chunk = sub_chunks[-1]
                        chunks.extend(sub_chunks[:-1])
                    else:
                        current_chunk = part
            if current_chunk:
                chunks.append(current_chunk)
                
            # Prepend overlap characters from predecessor chunks
            final_chunks = []
            for i, chk in enumerate(chunks):
                if i == 0:
                    final_chunks.append(chk)
                else:
                    prev_overlap = chunks[i - 1][-overlap:] if len(chunks[i - 1]) >= overlap else chunks[i - 1]
                    final_chunks.append(prev_overlap + chk)
            return final_chunks

        return split_text(text, 0)

    @staticmethod
    def section_chunk(text: str) -> Dict[str, str]:
        """
        Splits candidate content into distinct sections (Summary, Skills, Experience, Projects, Education).
        """
        headers = {
            "summary": re.compile(r'^\s*(summary|professional\s+summary|profile|about\s+me)\s*$', re.IGNORECASE),
            "skills": re.compile(r'^\s*(skills|technical\s+skills|core\s+competencies|technologies)\s*$', re.IGNORECASE),
            "experience": re.compile(r'^\s*(experience|work\s+experience|professional\s+experience|employment\s+history)\s*$', re.IGNORECASE),
            "projects": re.compile(r'^\s*(projects|personal\s+projects|academic\s+projects)\s*$', re.IGNORECASE),
            "education": re.compile(r'^\s*(education|academic\s+background)\s*$', re.IGNORECASE)
        }
        
        lines = text.split('\n')
        sections = {"header": []}
        current_section = "header"
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
                
            matched = False
            for sec_name, pattern in headers.items():
                if pattern.match(stripped):
                    current_section = sec_name
                    sections[current_section] = []
                    matched = True
                    break
            if not matched:
                sections[current_section].append(line)
                
        return {sec: "\n".join(lines).strip() for sec, lines in sections.items() if lines}

    @classmethod
    def parent_child_chunk(cls, text: str, child_size: int = 300, child_overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Splits text into Parent-Child chunks.
        Parent -> Full section text
        Child -> Smaller chunks containing a parent_id reference
        """
        sections = cls.section_chunk(text)
        results = []
        
        parent_counter = 1
        child_counter = 1
        
        for sec_name, sec_text in sections.items():
            parent_id = f"p{parent_counter}"
            parent_counter += 1
            
            # Slice the parent section into smaller children
            children = cls.recursive_chunk(sec_text, chunk_size=child_size, overlap=child_overlap)
            
            for child_text in children:
                child_id = f"c{child_counter}"
                child_counter += 1
                results.append({
                    "chunk_id": child_id,
                    "parent_id": parent_id,
                    "child_text": child_text,
                    "parent_text": sec_text,
                    "section": sec_name
                })
        return results

    def split_document(self, text: str, strategy: str = "parent-child") -> List[Dict[str, Any]]:
        """
        Main entry point for splitting document text into structured chunks.
        Supports: 'recursive', 'section', and 'parent-child'.
        """
        strategy = strategy.lower()
        if strategy == "recursive":
            chunks = self.recursive_chunk(text)
            return [{"chunk_id": f"rec_{i}", "content": chunk, "section": "general"} for i, chunk in enumerate(chunks)]
        elif strategy == "section":
            sections = self.section_chunk(text)
            return [{"chunk_id": f"sec_{sec}", "content": txt, "section": sec} for sec, txt in sections.items()]
        else:
            # Default to parent-child
            pc_chunks = self.parent_child_chunk(text)
            # Reformat to match database formats
            return [
                {
                    "chunk_id": item["chunk_id"],
                    "content": item["child_text"],
                    "section": item["section"],
                    "metadata": {
                        "parent_id": item["parent_id"],
                        "parent_text": item["parent_text"]
                    }
                }
                for item in pc_chunks
            ]
