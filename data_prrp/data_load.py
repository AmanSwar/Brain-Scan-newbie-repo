import os
from typing import Any
import random

import torch
from torch.utils.data import Dataset , DataLoader

from PIL import Image

from data_prrp.data_aug import train_transforms , val_transforms

class BrainDataset(Dataset):

  def __init__(self , transformes : bool = True):

    self.img_dir = "data/Brain_Data_Organised"
    self.imagesFilePath : list = []
    self.labels : list = []
    self.transformesBool = transformes

    self._loadFiles()
    self._randomize()
    
  def _loadFiles(self):
    for dirName in os.listdir(self.img_dir):
      dirPath = os.path.join(self.img_dir , dirName)

      for filesName in os.listdir(dirPath):
        self.imagesFilePath.append(os.path.join(dirPath , filesName))
        self.labels.append(dirName)

  def _randomize(self):
    img_path_label_index_triple = list(zip(self.imagesFilePath, self.labels))
    random.shuffle(img_path_label_index_triple)
    random.shuffle(img_path_label_index_triple)
    self.imagesFilePath, self.labels = map(list, zip(*img_path_label_index_triple))


  def __len__(self):

    return len(self.imagesFilePath)
  
  def __getitem__(self, index) -> Any:

    imgPath , label = self.imagesFilePath[index] , self.labels[index]

    imgOpen = Image.open(imgPath)
    # if imgOpen.mode != 'RGB':
    imgOpen = imgOpen.convert('RGB')


    if self.transformesBool:
      imgOpen = train_transforms(imgOpen)

    # print(imgOpen.shape)
    return imgOpen , label


class BrainDataloader(DataLoader):

  def __init__(self , batchSize: int , numWorkers : int  , transforms : bool = True):

    self.bs = batchSize
    self.nw = numWorkers

    self.dataset = BrainDataset(transforms)

    self.dataloader = DataLoader(
      dataset=self.dataset,
      batch_size=self.bs,
      pin_memory=True,
      num_workers=self.nw
    )

  def getLoader(self):
    return self.dataloader




if __name__ == "__main__":

  data_loader = BrainDataloader(batchSize=32 , numWorkers=4).getLoader()

  for img , lab in data_loader:
    print(img , lab)



