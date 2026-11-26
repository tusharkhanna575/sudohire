
from pydantic import BaseModel, Field


class JobDescriptionRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="Job description text",
    )


class JobDescriptionResponse(BaseModel):
    success: bool = True
    character_count: int
    word_count: int
    cleaned_text: str
    status: str
