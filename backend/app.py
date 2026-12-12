from pydantic import BaseModel ,Field 
import torch 
import torch.nn as nn 
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from torchvision import models
from torchvision import  transforms
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI , HTTPException ,File,UploadFile,Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO
app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# creating the model

class alex_net_model(nn.Module):
    def __init__(self, num_of_feature, num_of_classes) :
        super().__init__()
        self.model = models.alexnet(weights=None)
        self.model.features = nn.Sequential(*list(self.model.features.children())[:8])
        
        self.model.features[0]=nn.Conv2d(num_of_feature, 64, kernel_size=5, stride=3, padding=2)
        self.model.features[1]=nn.ReLU()
        self.model.features[2]=nn.MaxPool2d(kernel_size=3, stride=2, dilation=1)
        
        self.model.features[3]=nn.Conv2d(64,192, kernel_size=4,stride=3, padding=2)
        self.model.features[4]=nn.ReLU()
        self.model.features[5]=nn.MaxPool2d(kernel_size=3, stride=2, dilation=1)
        
        self.model.features[6]=nn.Conv2d(192,284, kernel_size=4,stride=3, padding=2 )
        self.model.features[7]=nn.ReLU()
        
        
        self.model.avgpool=nn.AdaptiveAvgPool2d(output_size=(2,2))
        # fully connected layer portion
        self.model.classifier[0]=nn.Dropout(0.5)
        self.model.classifier[1]=nn.Linear(284*2*2, 128,bias=True)
        self.model.classifier[2]=nn.ReLU()
        self.model.classifier[3]=nn.Dropout(0.5)
        self.model.classifier[4]=nn.Linear(128, 128,bias=True )
        self.model.classifier[5]=nn.ReLU()
        self.model.classifier[6]=nn.Linear(128, num_of_classes)
        
    def forward(self,x):
        output=self.model(x)
        return output
    
# Loading the trained model

with open('class_names.json','r') as name:
    class_names=json.load(name)
    
model_pipeline=alex_net_model(3,len(class_names))
state_dict=torch.load('plant_disease_model.pth', map_location=device, weights_only=True)
model_pipeline.load_state_dict(state_dict)
model_pipeline=model_pipeline.to(device)

@app.get("/")
def home():
    return{
        "Message":"This model can predict different types Plant disease",
        "Supported Extensions": 'file type with (".jpg", ".jpeg", ".png", ".webp", ".bmp",".tiff", ".tif", ".avif", ".heic", ".heif") are accepted',
        "Endpoint": "Send post request to predict"
    }
    

@app.post("/predict")
async def upload_file(file: UploadFile =File (...)):
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp",
     ".tiff", ".tif", ".avif", ".heic", ".heif")):
        raise HTTPException(
            status_code=400,
            detail='please upload file with correct  extensions.'
        )
    else:
        try:
            content= await file.read()
            image=Image.open(BytesIO(content)).convert('RGB')
            
            transform=transforms.Compose([
                transforms.Resize((150,150)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            image_tensor=transform(image)
            image_tensor=image_tensor.unsqueeze(0).to(device)
            
            model_pipeline.eval()
            with torch.no_grad():
                output=model_pipeline(image_tensor)
                
                probability=torch.softmax(output, dim=1)
                
                predict_class=torch.argmax(probability, dim=1).item()
                
                confidence=probability[0][predict_class]*100
                
                
                
                
                return{
                    "Predicted Disease" : f"{class_names[predict_class]}",
                    "Confidence" : f"{confidence :.3f} %",
                    "status" : "Success"
                }
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Disease prediction failed , Try Again later.{str(e)}"
            )
                

@app.post("/batch_predict")
async def upload_batch_file(files: list[UploadFile] = File(...)):
    results = []

    allowed_ext = (".jpg", ".jpeg", ".png", ".webp", ".bmp",
                   ".tiff", ".tif", ".avif", ".heic", ".heif")

    # build once, not on every file
    transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    model_pipeline.eval()

    for file in files:
        if not file.filename.lower().endswith(allowed_ext):
            results.append({
                "filename": file.filename,
                "status": "Failed",
                "error": "Invalid image format"
            })
            continue

        try:
            content = await file.read()
            image = Image.open(BytesIO(content)).convert("RGB")

            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model_pipeline(image_tensor)
                probability = torch.softmax(output, dim=1)
                predict_class = torch.argmax(probability, dim=1).item()
                confidence = probability[0][predict_class].item() * 100

            results.append({
                "filename": file.filename,
                "predicted_disease": class_names[predict_class],
                "confidence": f"{confidence:.3f}%",
                "status": "Success"
            })

        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "Failed",
                "error": str(e)
            })

    return {
        "total_files": len(files),
        "results": results
    }



