from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.schemas import VideoRequest, VideoResponse
from backend.video_generator import generate_ltx_video

import asyncio

app = FastAPI(title="LTX Video Generator API", description="Local API for generating videos via LTX model")
generation_lock = asyncio.Lock()

@app.get("/")
async def root():
    return {"message": "LTX Video Generator API is running. Use POST /generate-video to create videos."}

@app.post("/generate-video", response_model=VideoResponse)
async def generate_video_endpoint(request: VideoRequest):
    async with generation_lock:
        try:
            # We pass the prompt to the synchronous video generator.
            # It handles the memory constraints and generation pipeline.
            video_path = generate_ltx_video(request.prompt)
            
            return VideoResponse(
                status="success",
                video_path=video_path
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))
