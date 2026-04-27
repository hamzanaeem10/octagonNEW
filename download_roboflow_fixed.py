from roboflow import Roboflow
import os

rf = Roboflow(api_key='l3l1YgL4ayk90nzkmBDY')
project = rf.workspace('georgebrown').project('kick-and-punch-object-detection')
version = project.version(1)
dataset = version.download('yolov8', location='./roboflow_data/roboflow_fixed')
