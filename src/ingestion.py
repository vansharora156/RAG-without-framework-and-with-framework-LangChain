import os
import pypdf
from typing import List, Dict, Any
from .config import Config

class DataIngestion:
    
    @staticmethod
    def load_pdf(file_path: str) -> List[Dict[str, Any]]:
        """
        Reads a PDF and returns a list of dictionaries, one per page.
        Each dict has 'text', 'source', 'page_number'.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        print(f"Loading PDF: {file_path}")
        documents = []
        
        try:
            reader = pypdf.PdfReader(file_path)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():  # Skip empty pages
                    documents.append({
                        "text": text,
                        "metadata": {
                            "source": os.path.basename(file_path),
                            "page": page_num + 1
                        }
                    })
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
        return documents

    @staticmethod
    def load_docx(file_path: str) -> List[Dict[str, Any]]:
        """
        Reads a .docx file and returns a list of dictionaries.
        Since .docx doesn't look like pages the same way PDF does, returns as one document or paragraphs.
        """
        try:
            import docx
        except ImportError:
            print("python-docx not installed. Skipping .docx file.")
            return []

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"Loading DOCX: {file_path}")
        documents = []
        try:
            doc = docx.Document(file_path)
            full_text = []
            for para in doc.paragraphs:
                full_text.append(para.text)
            
            text = "\n".join(full_text)
            if text and text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "page": 1 # Treat docx as single page for simplicity
                    }
                })
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
        return documents

    @staticmethod
    def load_image(file_path: str) -> List[Dict[str, Any]]:
        """
        Reads an image file and extracts text using OCR (Tesseract).
        """
        try:
            from PIL import Image
            import pytesseract
        except ImportError:
            print("Pillow or pytesseract not installed. Skipping image.")
            return []

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"Loading Image (OCR): {file_path}")
        documents = []
        try:
            # Check if tesseract is in path or set command
            # For windows, sometimes need: pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
            # We assume it's in PATH for now or user configured it.
            
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            
            if text and text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "page": 1
                    }
                })
            else:
                print(f"No text found in image: {file_path}")
                
        except Exception as e:
            if "tesseract is not installed" in str(e).lower() or "not found" in str(e).lower():
                 print(f"Error: Tesseract OCR is likely not installed or not in PATH. Cannot process {file_path}")
                 print("Please install Tesseract OCR: https://github.com/tesseract-ocr/tesseract")
            else:
                print(f"Error reading {file_path}: {e}")
            
        return documents

    @staticmethod
    def load_csv(file_path: str) -> List[Dict[str, Any]]:
        """
        Reads a CSV file and returns it as a single text document.
        """
        try:
            import pandas as pd
        except ImportError:
            print("pandas not installed. Skipping .csv file.")
            return []

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"Loading CSV: {file_path}")
        documents = []
        try:
            df = pd.read_csv(file_path)
            # Convert dataframe to a string representation
            text = df.to_string(index=False)
            
            if text and text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "page": 1
                    }
                })
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
        return documents

    @staticmethod
    def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Splits text into overlapping chunks.
        Simple character-based sliding window.
        """
        if not text:
            return []
            
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            # Move sliding window
            start += (chunk_size - overlap)
            
        return chunks

    def process_document(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Takes a document (page) and splits it into chunks with metadata.
        """
        raw_text = doc["text"]
        metadata = doc["metadata"]
        
        chunks = self.split_text(raw_text, Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
        
        chunked_docs = []
        for i, chunk in enumerate(chunks):
            chunked_docs.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_id": i
                }
            })
        return chunked_docs

    def load_directory(self, directory: str) -> List[Dict[str, Any]]:
        """
        Loads PDFs, TXT, DOCX, CSV, and Images from a directory.
        """
        all_chunks = []
        supported_exts = ('.pdf', '.txt', '.docx', '.png', '.jpg', '.jpeg', '.csv')
        files = [f for f in os.listdir(directory) if f.lower().endswith(supported_exts)]
        
        if not files:
            print("No supported files found in directory.")
            return []
            
        for file in files:
            path = os.path.join(directory, file)
            pages = []
            
            ext = os.path.splitext(file)[1].lower()
            
            if ext == '.pdf':
                pages = self.load_pdf(path)
            elif ext == '.docx':
                pages = self.load_docx(path)
            elif ext == '.csv':
                pages = self.load_csv(path)
            elif ext in ['.png', '.jpg', '.jpeg']:
                pages = self.load_image(path)
            elif ext == '.txt':
                # Load text file
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    pages = [{
                        "text": text,
                        "metadata": {
                            "source": file,
                            "page": 1
                        }
                    }]
                except Exception as e:
                    print(f"Error reading {file}: {e}")
                    continue
            
            for page in pages:
                # Add source filename to metadata if not present (handled in loaders usually)
                # But ensure metadata structure is correct
                if "metadata" not in page:
                     page["metadata"] = {"source": file, "page": 1}
                     
                chunks = self.process_document(page)
                all_chunks.extend(chunks)
                
        print(f"Processed {len(files)} files into {len(all_chunks)} chunks.")
        return all_chunks
