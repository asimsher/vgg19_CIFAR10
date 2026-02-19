from fastapi import FastAPI, File, UploadFile, HTTPException
import uvicorn
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
import io


classes = ['airplane',
               'automobile',
               'bird',
               'cat',
               'deer',
               'dog',
               'frog',
               'horse',
               'ship',
               'truck']

class CIFAR_10(nn.Module):
  def __init__(self):
     super().__init__()
     self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.MaxPool2d(2),

        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.MaxPool2d(2),

        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.Conv2d(512, 512, kernel_size=3, padding=1),
        nn.Conv2d(512, 512, kernel_size=3, padding=1),
        nn.Conv2d(512, 512, kernel_size=3, padding=1),
        nn.MaxPool2d(2),
        nn.Dropout(0.5),
      )
     self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 1 * 1, 1024),
        nn.ReLU(),
        nn.Linear(1024, 10),
     )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image

device = torch.device( 'cuda' if torch.cuda.is_available() else 'cpu' )
model = CIFAR_10()
model.load_state_dict( torch.load('vgg_cifar10 (2).pth', map_location=device ) )
model.to( device )
model.eval()

cifar_app = FastAPI()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

@cifar_app.post('/predict/')
async def predict(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='File not found')
        img = Image.open( io.BytesIO(image_data))
        img_tensor = transform( img ).unsqueeze( 0 ).to( device )

        with torch.no_grad():
            pred = model( img_tensor )
            result = pred.argmax( dim=1 ).item()

            return{'index:': result,
                    'class': classes[result]}

    except Exception as e:
        raise HTTPException( status_code=500, detail=f"Error: {e}" )


if __name__ == '__main__':
    uvicorn.run( cifar_app, host='127.0.0.1', port=8001 )