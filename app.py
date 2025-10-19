"""
Document Summarizer & Q&A system - Enhanced with DOCX Support
Filename: app.py

This app uses Groq API (free) with open-source LLMs fine tuning
Supports PDF, TXT, and DOCX files
Compatible with Hugging Face Spaces deployment
"""

import gradio as gr
import os
from groq import Groq, APIError
from dotenv import load_dotenv
import PyPDF2
from docx import Document
from io import BytesIO
from typing import List, Tuple
import time
import logging

# Monkey-patch for Gradio bug in gradio_client.utils.get_type (handles bool schema)
try:
    from gradio_client import utils
    original_get_type = utils.get_type

    def patched_get_type(schema):
        if isinstance(schema, bool):
            return "bool"
        return original_get_type(schema)

    utils.get_type = patched_get_type
    logging.info("Applied monkey-patch to gradio_client.utils.get_type to fix bool schema bug")
except ImportError:
    logging.warning("gradio_client not found; skipping monkey-patch")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class DocumentQABot:
    def __init__(self, api_key: str):
        """Initialize the bot with Groq API"""
        logger.info("Initializing DocumentQABot")
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"
        self.document_text = ""
        self.document_name = ""
        self.chat_history = []

    def extract_text_from_pdf(self, file_path) -> str:
        """Extract text from uploaded PDF file"""
        try:
            with open(file_path, 'rb') as file_obj:
                pdf_reader = PyPDF2.PdfReader(file_obj)
                text = ""
                for page in pdf_reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
                return text.strip() or "No text could be extracted from the PDF."
        except Exception as e:
            logger.error(f"Error reading PDF: {str(e)}")
            return f"Error reading PDF: {str(e)}"

    def extract_text_from_docx(self, file_path) -> str:
        """Extract text from uploaded DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            return text.strip() or "No text could be extracted from the DOCX."
        except Exception as e:
            logger.error(f"Error reading DOCX: {str(e)}")
            return f"Error reading DOCX: {str(e)}"

    def extract_text_from_txt(self, file_path) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file_obj:
                return file_obj.read()
        except Exception as e:
            logger.error(f"Error reading TXT: {str(e)}")
            return f"Error reading TXT: {str(e)}"

    def load_document(self, file) -> Tuple[str, str]:
        """Load document from uploaded file"""
        if file is None:
            logger.info("No file uploaded")
            return "Please upload a document first.", ""
        
        try:
            file_path = file.name if hasattr(file, 'name') else file
            file_name = os.path.basename(file_path)
            
            self.document_name = file_name
            logger.info(f"Processing file: {self.document_name}")

            extension = os.path.splitext(self.document_name)[1].lower()
            logger.info(f"Detected file extension: {extension}")

            if extension == '.pdf':
                self.document_text = self.extract_text_from_pdf(file_path)
            elif extension == '.docx':
                self.document_text = self.extract_text_from_docx(file_path)
            elif extension == '.txt':
                self.document_text = self.extract_text_from_txt(file_path)
            else:
                logger.error(f"Unsupported file extension: {extension}")
                return "❌ Unsupported file format. Please upload PDF, DOCX, or TXT file.", ""
            
            if self.document_text.startswith("Error"):
                logger.error(f"Failed to extract text: {self.document_text}")
                return self.document_text, ""
            
            word_count = len(self.document_text.split())
            char_count = len(self.document_text)
            paragraph_count = len([p for p in self.document_text.split('\n\n') if p.strip()])
            logger.info(f"Loaded document: {self.document_name}, Words: {word_count}")
            
            return (
                f"✅ **Document Loaded Successfully**\n\n"
                f"📄 **{self.document_name}**\n\n"
                f"📊 **Statistics**\n"
                f"- **Words:** {word_count:,}\n"
                f"- **Characters:** {char_count:,}\n"
                f"- **Paragraphs:** {paragraph_count:,}",
                self.document_text[:1000] + "..." if len(self.document_text) > 1000 else self.document_text
            )
        except Exception as e:
            logger.error(f"Error loading document: {str(e)}")
            return f"❌ Error loading document: {str(e)}", ""

    def summarize_document(self, summary_length: str = "medium", focus: str = "general") -> str:
        """Generate a summary of the loaded document"""
        if not self.document_text:
            return "⚠️ Please upload a document first!"
        
        length_map = {
            "short": "100-150",
            "medium": "200-300",
            "long": "400-500"
        }
        word_target = length_map.get(summary_length, "200-300")
        
        focus_instructions = {
            "general": "Provide a comprehensive overview covering all main topics.",
            "key_points": "Focus on extracting and listing the most important key points and takeaways.",
            "technical": "Focus on technical details, methodologies, and specific data points.",
            "executive": "Provide an executive summary focused on strategic insights and conclusions."
        }
        focus_instruction = focus_instructions.get(focus, focus_instructions["general"])
        
        max_chars = 15000
        doc_text = self.document_text[:max_chars]
        truncation_warning = "\n\n⚠️ *Document was truncated to 15,000 characters for processing.*" if len(self.document_text) > max_chars else ""
        
        prompt = f"""You are an expert document analyzer. Please provide a summary of the following document.

Summary requirements:
- Length: {word_target} words
- Focus: {focus_instruction}
- Use clear, structured format with paragraphs or bullet points as appropriate
- Maintain objectivity and accuracy

Document:
{doc_text}

Please provide the summary now:"""
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are an expert at analyzing and summarizing documents clearly and concisely."},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=0.3,
                    max_tokens=1024
                )
                summary = response.choices[0].message.content
                logger.info(f"Generated summary: {summary_length}, {focus}")
                return f"## 📝 Summary\n**{summary_length.capitalize()} · {focus.replace('_', ' ').title()}**\n\n{summary}{truncation_warning}"
            except APIError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"API error on attempt {attempt + 1}: {str(e)}")
                    time.sleep(2 ** attempt)
                    continue
                logger.error(f"Error generating summary: {str(e)}")
                return f"❌ Error generating summary: {str(e)}"

    def get_key_insights(self) -> str:
        """Extract key insights and statistics from document"""
        if not self.document_text:
            return "⚠️ Please upload a document first!"
        
        doc_text = self.document_text[:15000]
        prompt = f"""Analyze this document and provide:
1. Top 5 key insights or findings
2. Main themes or topics
3. Important statistics or data points (if any)
4. Notable conclusions or recommendations

Document:
{doc_text}

Provide your analysis:"""
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are an expert at extracting key insights from documents."},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=0.2,
                    max_tokens=1024
                )
                logger.info("Generated key insights")
                return f"## 🔍 Key Insights\n\n{response.choices[0].message.content}"
            except APIError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"API error on attempt {attempt + 1}: {str(e)}")
                    time.sleep(2 ** attempt)
                    continue
                logger.error(f"Error generating insights: {str(e)}")
                return f"❌ Error: {str(e)}"

    def answer_question(self, question: str, history: List) -> Tuple[str, List]:
        """Answer questions about the document"""
        if not self.document_text:
            return "⚠️ Please upload a document first!", self.chat_history
        if not question.strip():
            return "Please enter a question.", self.chat_history
        
        max_chars = 15000
        doc_text = self.document_text[:max_chars]
        
        prompt = f"""You are a helpful AI assistant answering questions about a document.

Document:
{doc_text}

Question: {question}

Please provide a clear, accurate answer based on the document content. 
If the information is not in the document, say so clearly."""
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that answers questions accurately based on provided documents."},
                        {"role": "user", "content": prompt}
                    ],
                    model=self.model,
                    temperature=0.2,
                    max_tokens=1024
                )
                answer = response.choices[0].message.content
                self.chat_history.append((question, answer))
                logger.info(f"Answered question: {question}")
                return "", self.chat_history
            except APIError as e:
                if attempt < max_retries - 1:
                    logger.warning(f"API error on attempt {attempt + 1}: {str(e)}")
                    time.sleep(2 ** attempt)
                    continue
                logger.error(f"Error answering question: {str(e)}")
                self.chat_history.append((question, f"❌ Error: {str(e)}"))
                return "", self.chat_history

    def clear_history(self) -> List:
        """Clear chat history"""
        self.chat_history = []
        logger.info("Cleared chat history")
        return []

def create_bot():
    """Initialize bot with API key from .env"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        logger.error("GROQ_API_KEY not found in .env file")
        raise ValueError("⚠️ GROQ_API_KEY not found in .env file")
    return DocumentQABot(api_key)

def create_interface():
    bot = create_bot()
    
    # Custom CSS for dark, aesthetic theme
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    .gradio-container {
        font-family: 'Inter', sans-serif !important;
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%) !important;
        color: #e0e0e0 !important;
    }
    
    .contain {
        background: transparent !important;
    }
    
    /* Header styling */
    .header-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem !important;
        font-weight: 700 !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        color: #a0aec0 !important;
        text-align: center;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .card {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* Tab styling */
    .tab-nav button {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #a0aec0 !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
        border-radius: 8px !important;
        margin-right: 0.5rem !important;
    }
    
    .tab-nav button:hover {
        background: rgba(102, 126, 234, 0.2) !important;
        border-color: rgba(102, 126, 234, 0.5) !important;
        color: #ffffff !important;
    }
    
    .tab-nav button.selected {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    /* Button styling */
    .btn-primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 0.75rem 2rem !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    }
    
    .btn-primary:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
    }
    
    .btn-secondary {
        background: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        color: #e0e0e0 !important;
        font-weight: 500 !important;
        padding: 0.75rem 2rem !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
    }
    
    .btn-secondary:hover {
        background: rgba(255, 255, 255, 0.15) !important;
        border-color: rgba(255, 255, 255, 0.3) !important;
    }
    
    /* Input styling */
    .input-text, textarea, input {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #e0e0e0 !important;
        border-radius: 12px !important;
        padding: 0.75rem !important;
        transition: all 0.3s ease !important;
    }
    
    .input-text:focus, textarea:focus, input:focus {
        border-color: rgba(102, 126, 234, 0.5) !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
        outline: none !important;
    }
    
    /* File upload styling */
    .file-upload {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 2px dashed rgba(102, 126, 234, 0.5) !important;
        border-radius: 16px !important;
        padding: 2rem !important;
        transition: all 0.3s ease !important;
    }
    
    .file-upload:hover {
        border-color: rgba(102, 126, 234, 0.8) !important;
        background: rgba(102, 126, 234, 0.05) !important;
    }
    
    /* Radio button styling */
    .radio-group label {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        padding: 0.5rem 1rem !important;
        color: #a0aec0 !important;
        transition: all 0.3s ease !important;
    }
    
    .radio-group label:hover {
        background: rgba(102, 126, 234, 0.1) !important;
        border-color: rgba(102, 126, 234, 0.3) !important;
    }
    
    .radio-group input:checked + label {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
    }
    
    /* Chatbot styling */
    .message-user {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border-radius: 18px 18px 4px 18px !important;
        padding: 1rem !important;
        margin: 0.5rem 0 !important;
    }
    
    .message-bot {
        background: rgba(255, 255, 255, 0.05) !important;
        color: #e0e0e0 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 18px 18px 18px 4px !important;
        padding: 1rem !important;
        margin: 0.5rem 0 !important;
    }
    
    /* Markdown output styling */
    .markdown-text {
        color: #e0e0e0 !important;
        line-height: 1.7 !important;
    }
    
    .markdown-text h2 {
        color: #667eea !important;
        font-weight: 600 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    .markdown-text code {
        background: rgba(255, 255, 255, 0.1) !important;
        color: #667eea !important;
        padding: 0.2rem 0.5rem !important;
        border-radius: 6px !important;
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Label styling */
    label {
        color: #a0aec0 !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Info box styling */
    .info-box {
        background: rgba(102, 126, 234, 0.1) !important;
        border: 1px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        color: #b794f4 !important;
    }
    """
    
    try:
        with gr.Blocks(theme=gr.themes.Base(), css=custom_css, title="Document Q&A Bot") as app:
            
            gr.HTML("""
                <div style="text-align: center; margin-bottom: 2rem;">
                    <h1 class="header-title">📚 AI Document Analyzer</h1>
                    <p class="header-subtitle">
                        Upload • Analyze • Discover<br>
                        <span style="font-size: 0.9rem; color: #718096;"> *</span>
                    </p>
                </div>
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 Upload Document", elem_classes=["card"])
                    file_input = gr.File(
                        label="Drop your file here or click to browse",
                        file_types=[".pdf", ".docx", ".txt"],
                        type="filepath",
                        elem_classes=["file-upload"]
                    )
                    upload_status = gr.Markdown()
                    preview = gr.Textbox(
                        label="📄 Document Preview",
                        lines=10,
                        interactive=False,
                        placeholder="Upload a document to see preview..."
                    )
            
            with gr.Tabs():
                with gr.Tab("📝 Summarize", elem_classes=["card"]):
                    gr.Markdown("### Generate intelligent summaries tailored to your needs")
                    
                    with gr.Row():
                        summary_length = gr.Radio(
                            choices=["short", "medium", "long"],
                            value="medium",
                            label="📏 Summary Length",
                            elem_classes=["radio-group"]
                        )
                        summary_focus = gr.Radio(
                            choices=["general", "key_points", "technical", "executive"],
                            value="general",
                            label="🎯 Focus Area",
                            elem_classes=["radio-group"]
                        )
                    
                    summarize_btn = gr.Button("✨ Generate Summary", variant="primary", size="lg", elem_classes=["btn-primary"])
                    summary_output = gr.Markdown(elem_classes=["markdown-text"])
                
                with gr.Tab("🔍 Key Insights", elem_classes=["card"]):
                    gr.Markdown("### Extract critical insights and actionable intelligence")
                    insights_btn = gr.Button("💡 Extract Insights", variant="primary", size="lg", elem_classes=["btn-primary"])
                    insights_output = gr.Markdown(elem_classes=["markdown-text"])
                
                with gr.Tab("💬 Ask Questions", elem_classes=["card"]):
                    gr.Markdown("### Have an intelligent conversation with your document")
                    chatbot = gr.Chatbot(
                        height=450,
                        label="Conversation",
                        show_label=True,
                        avatar_images=(None, "🤖")
                    )
                    question_input = gr.Textbox(
                        label="💭 Your Question",
                        placeholder="What would you like to know about this document?",
                        lines=2
                    )
                    with gr.Row():
                        submit_btn = gr.Button("💬 Ask", variant="primary", elem_classes=["btn-primary"])
                        clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary", elem_classes=["btn-secondary"])
                    
                    gr.Markdown(
                        """
                        <div class="info-box">
                        <strong>💡 Try asking:</strong><br>
                        • What are the main conclusions?<br>
                        • Explain [specific concept] mentioned in the document<br>
                        • What statistics or data are provided?<br>
                        • Who are the key people or organizations mentioned?
                        </div>
                        """,
                        elem_classes=["info-box"]
                    )
            
            gr.Markdown(
                """
                ---
                <div style="text-align: center; color: #718096; font-size: 0.9rem; margin-top: 2rem;">
                    <p><strong>🚀 How It Works</strong></p>
                    <p>Upload → Analyze → Extract Insights → Ask Questions</p>
                    <p style="margin-top: 1rem; font-size: 0.85rem;">
                        Supports PDF, DOCX, and TXT files • Max 15,000 characters per analysis<br>
                    </p>
                </div>
                """
            )
            
            # Event handlers
            file_input.change(
                fn=lambda f: bot.load_document(f) if bot else ("⚠️ Bot not initialized. Check API key.", ""),
                inputs=[file_input],
                outputs=[upload_status, preview]
            )
            
            summarize_btn.click(
                fn=lambda l, f: bot.summarize_document(l, f) if bot else "⚠️ Bot not initialized. Check API key.",
                inputs=[summary_length, summary_focus],
                outputs=[summary_output]
            )
            
            insights_btn.click(
                fn=lambda: bot.get_key_insights() if bot else "⚠️ Bot not initialized. Check API key.",
                outputs=[insights_output]
            )
            
            submit_btn.click(
                fn=lambda q, h: bot.answer_question(q, h) if bot else ("", h),
                inputs=[question_input, chatbot],
                outputs=[question_input, chatbot]
            )
            
            question_input.submit(
                fn=lambda q, h: bot.answer_question(q, h) if bot else ("", h),
                inputs=[question_input, chatbot],
                outputs=[question_input, chatbot]
            )
            
            clear_btn.click(fn=lambda: bot.clear_history() if bot else [], outputs=[chatbot])
            
        return app
        
    except Exception as e:
        logger.error(f"Error creating interface: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        app = create_interface()
        logger.info("Launching Gradio app on 127.0.0.1:7860")
        app.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False
        )
    except Exception as e:
        logger.error(f"Failed to launch app: {str(e)}")
        print(f"Failed to launch app: {str(e)}")