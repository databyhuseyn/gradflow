import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from gradflow import Tensor
import gradflow.nn as nn

class FeatureExtractor(nn.Module):
    """
    A simple neural network for feature extraction from visual data.
    Simulates a CNN backbone.
    """
    def __init__(self, input_dim=3*64*64, hidden_dim=256, feature_dim=64):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, feature_dim)
        
    def forward(self, x):
        # Flatten input: (Batch, C, H, W) -> (Batch, Features)
        # Assuming x is already flattened or we reshape
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
            
        x = self.layer1(x)
        x = self.act(x)
        x = self.layer2(x)
        return x

class ObjectDetector(nn.Module):
    """
    Simulates an object detection head (e.g. YOLO/SSD).
    """
    def __init__(self, feature_dim=64, num_classes=10):
        super().__init__()
        self.extractor = FeatureExtractor(feature_dim=feature_dim) # Reuse or different
        self.classifier = nn.Linear(feature_dim, num_classes)
        self.regressor = nn.Linear(feature_dim, 4) # BBox x,y,w,h
        
    def forward(self, x):
        feat = self.extractor(x)
        logits = self.classifier(feat)
        bbox = self.regressor(feat)
        return logits, bbox
