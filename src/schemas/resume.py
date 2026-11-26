from pydantic import BaseModel


class ResumeExtractionResponse(BaseModel):
    success: bool = True
    filename: str
    page_count: int
    character_count: int
    extracted_text: str
    status: str