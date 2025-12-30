import torch
from torch.utils.data import Dataset
from torchvision import datasets
import os
from torchvision import transforms
import glob
from natsort import natsorted
from PIL import Image



device = "cuda" if torch.cuda.is_available() else "cpu"


class ChristmasImages(Dataset):
    
    def __init__(self, path, training=True):
        super().__init__()
        self.training = training
        self.path = path
        
                    
        print(f"Checking path: {self.path}")
        print(f"Path exists: {os.path.exists(self.path)}")
        print(f"Files in directory: {os.listdir(self.path) if os.path.exists(self.path) else 'Path not found!'}")
        
        self.transform = transforms.Compose([
                        transforms.Resize((224, 224)), 
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),

])
        
        # If training == True, path contains subfolders
        # containing images of the corresponding classes
        if(self.training):

            
            self.images_path = natsorted(glob.glob(os.path.join(self.path, "**", "*.png"), recursive=True))

            self.labels = []
            for image_path in self.images_path:
                directory = os.path.split(os.path.split(image_path)[0])[1]
                self.labels.append(os.listdir(path).index(directory))
                      
            
        # If training == False, path directly contains
        # the test images for testing the classifier
        else:
            self.images_path = natsorted(glob.glob(os.path.join(self.path, "**", "*.png"), recursive=True))
            
            
        if len(self.images_path) == 0:
            raise ValueError(f"ERROR: inside of  `{self.path}` no image has been found")


            
            
    def __len__(self):
        return len(self.images_path)

     
        
    def __getitem__(self, index):
        # If self.training == False, output (image, )
        # where image will be used as input for your model
        
        if(self.training):
            image = self.transform(Image.open(self.images_path[index]).convert('RGB'))
            label = self.labels[index]
            return (image, label) 

        
        else:
            image = self.transform(Image.open(self.images_path[index]).convert('RGB')) 
            
            return (image, )  
            
        return image