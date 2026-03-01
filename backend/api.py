import io
import os
import base64
import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
from PIL import Image
from model import ColorNet

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
app.mount("/static", StaticFiles(directory="../frontend"), name="static")

@app.get("/")
def home():
    return FileResponse("../frontend/index.html")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = ColorNet().to(device)

if os.path.exists("colorizer.pth"):
    model.load_state_dict(torch.load("colorizer.pth", map_location=device))
    print("Model loaded ✅")
else:
    print("Warning: colorizer.pth not found")

model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L")

    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)

    output_img = transforms.ToPILImage()(output.squeeze(0).cpu())

    buffered = io.BytesIO()
    output_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return {"image": img_str}