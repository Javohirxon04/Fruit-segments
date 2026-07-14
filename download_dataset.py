import os
os.chdir(r"c:\Users\user\Desktop\fruit_segmentation")

from roboflow import Roboflow
rf = Roboflow(api_key="gERPcxr77XGfeWcFm50r")
project = rf.workspace("javohirxons-workspace").project("tut-sanash")
version = project.version(1)
dataset = version.download("yolov8")

