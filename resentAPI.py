from fastapi import FastAPI, File, UploadFile

from fastapi.responses import JSONResponse
import torch
from torchvision import models,transforms
from PIL import Image
import requests
import io
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
        "http://localhost:4200",
    ]

app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
)

model = models.resnet18(pretrained=True)
model.eval()  # Set to evaluation mode
preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # Imagenet mean
            std=[0.229, 0.224, 0.225]    # Imagenet std
        )
    ])

    # Load ImageNet labels
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
labels = requests.get(LABELS_URL).text.splitlines()
    # print(labels)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        input_tensor = preprocess(image).unsqueeze(0)  
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output[0], dim=0)
        top_prob, top_class = torch.max(probs, dim=0)
        return JSONResponse(content={"label": labels[top_class], "probability": top_prob.item()*100})