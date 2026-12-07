from .BaseController import BaseController
from .ProjectController import ProjectController
import logging
import os
import re
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import ProcessingEnum

logger = logging.getLogger(__name__)

_LONE_BULLET = re.compile(r"(?m)^([•●▪◦])\n")  # PDF puts the bullet mark alone on its line
# a single newline that is just a PDF line wrap (not a blank line, not before a list item)
_LINE_WRAP = re.compile(r"(?<!\n)\n(?!\n)(?![•●▪◦*\-–]\s|\d+[.)]\s)")

# Recursive splitting tries these in order and only falls to the next one when a piece is still
# bigger than chunk_size: paragraph -> list item/line -> sentence (. ! ? ؟ … 。) -> word -> character.
_RECURSIVE_SEPARATORS = [r"\n\n", r"\n", r"(?<=[.!?؟…。])\s+", r"\s+", ""]


class ProcessController(BaseController):

    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self, file_id: str):

        file_ext = self.get_file_extension(file_id=file_id)
        file_path = os.path.join(self.project_path, file_id)

        if not os.path.exists(file_path):
            logger.warning("File %s is in the database but not on disk: %s", file_id, file_path)
            return None

        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")

        if file_ext == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)

        logger.warning("Unsupported file extension %r for %s", file_ext, file_id)
        return None

    def get_file_content(self, file_id: str):

        loader = self.get_file_loader(file_id=file_id)
        if loader is None:
            return None
        pages = loader.load()
        logger.debug("Loaded %s page(s) from %s", len(pages), file_id)
        return pages

    @staticmethod
    def normalize_text(text: str) -> str:
        """Undo PDF line wrapping so sentences are not cut at line ends:
        blank lines stay as paragraph breaks, list items stay one per line inside their
        paragraph, other single newlines become spaces."""
        text = text.replace("\r\n", "\n")
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)  # "evaluation. \n \nNext" -> blank line
        text = re.sub(r"-\n(?=[a-z])", "", text)  # hyphenated word split across lines
        text = _LONE_BULLET.sub(r"\1 ", text)
        text = _LINE_WRAP.sub(" ", text)
        text = re.sub(r"[ \t]+", " ", text)
        return re.sub(r"\n{2,}", "\n\n", text).strip()

    def process_file_content(
        self,
        file_content: list,
        chunk_size: int = None,
        overlap_size: int = None,
    ):
        """Recursive character text splitting. chunk_size / overlap_size are in characters
        (defaults: TEXT_CHUNK_SIZE / TEXT_CHUNK_OVERLAP in the settings).
        Each chunk keeps the metadata of the page it came from."""
        if chunk_size is None:
            chunk_size = self.app_settings.TEXT_CHUNK_SIZE
        if overlap_size is None:
            overlap_size = self.app_settings.TEXT_CHUNK_OVERLAP

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
            separators=_RECURSIVE_SEPARATORS,
            is_separator_regex=True,
        )

        return text_splitter.create_documents(
            [self.normalize_text(rec.page_content) for rec in file_content],
            metadatas=[rec.metadata for rec in file_content],
        )
