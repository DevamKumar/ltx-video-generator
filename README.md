# LTX Video Generator

A local, resource-optimized Fast API backend for generating 5-second videos from text prompts using the HuggingFace `Lightricks/LTX-Video` model. 

## Structure
- `backend/` -> The FastAPI Server (`main.py`, `schemas.py`) and diffuse generation logic (`video_generator.py`).
- `outputs/` -> Videos (.mp4) are saved here.
- `comfyui/` -> Fallback GUI (ComfyUI) installed alongside the app.
- `models/ltx` -> Locally cached weights for offline execution.

## Installation

1. Create virtual environment and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Download HuggingFace Model (Optional: this happens automatically via the Diffusers backend during first run). If you'd like to manually save to `models/ltx` for comfyui usage:
```bash
hf download Lightricks/LTX-Video --local-dir models/ltx/
```

## Running the Server

Start the API:
```bash
source venv/bin/activate
uvicorn backend.main:app --reload
```

## Generating Videos

Test the endpoint via cURL:
```bash
curl -X POST http://127.0.0.1:8000/generate-video \
-H "Content-Type: application/json" \
-d '{"prompt": "A cute green alien happily cutting grass using a lawn mower in a sunny garden, beautiful modern house in the background, cinematic lighting, animated style, playful mood"}'
```

The response will look like:
```json
{
  "status": "success",
  "video_path": "outputs/output_1a2b3c4d.mp4"
}
```

## Hardware Limitations

- **RAM Constraint (8GB)**: The system restricts the resolution to 256x256, frames to 17, and uses `bfloat16` to stay under CPU thresholds. 
- **Time Estimation**: Running on a Mac CPU can take anywhere from **5–15 minutes** for a 3-5 second video.
- **Sequential Offloading**: Diffusers implements CPU-based slice attention to constrain memory inside 8GB, freeing resources via Python's garbage collector.
