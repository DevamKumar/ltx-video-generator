from pydantic import BaseModel, Field

class VideoRequest(BaseModel):
    prompt: str = Field(
        ...,
        description="The text prompt to generate video from.",
        example="A cute alien using a grass cutting machine in a garden with a beautiful house in the background."
    )

class VideoResponse(BaseModel):
    status: str
    video_path: str
