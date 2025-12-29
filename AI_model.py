import torch
import torch.nn as nn
import cv2
import numpy as np
import torchvision.transforms.functional as F
import os

class ConvLayer(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding):
        super(ConvLayer, self).__init__()
        # Padding, then Convolution, then Normalization, then Activation
        self.pad = nn.ReflectionPad2d(padding)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding=0)
        self.gn = nn.GroupNorm(1, out_ch)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.pad(x)
        x = self.conv(x)
        x = self.gn(x)
        x = self.relu(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.res1 = ConvLayer(channels, channels, 3, 1, 1)
        self.res2 = ConvLayer(channels, channels, 3, 1, 1)

    def forward(self, x):
        # Residual connection: add the input back to the output
        return x + self.res2(self.res1(x))

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        
        # Part 1: Downsampling
        self.block_a = nn.Sequential(
            ConvLayer(3, 32, 7, 1, 3), 
            ConvLayer(32, 64, 3, 2, 1), 
            ConvLayer(64, 64, 3, 1, 1)
        )
        
        # Part 2: More Downsampling
        self.block_b = nn.Sequential(
            ConvLayer(64, 128, 3, 2, 1), 
            ConvLayer(128, 128, 3, 1, 1)
        )
        
        # Part 3: Residual Blocks (The core processing)
        self.block_c_list = [ConvLayer(128, 128, 3, 1, 1)]
        for i in range(8):
            self.block_c_list.append(ResBlock(128))
        self.block_c_list.append(ConvLayer(128, 128, 3, 1, 1))
        self.block_c = nn.Sequential(*self.block_c_list)
        
        # Part 4: Upsampling back to normal size
        self.block_d = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), 
            ConvLayer(128, 64, 3, 1, 1), 
            ConvLayer(64, 64, 3, 1, 1)
        )
        
        # Part 5: Final output layers
        self.block_e = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), 
            ConvLayer(64, 32, 3, 1, 1), 
            ConvLayer(32, 32, 3, 1, 1),
            nn.ReflectionPad2d(3), 
            nn.Conv2d(32, 3, 7, 1), 
            nn.Tanh()
        )

    def forward(self, x):
        x = self.block_a(x)
        x = self.block_b(x)
        x = self.block_c(x)
        x = self.block_d(x)
        x = self.block_e(x)
        return x

def flat_toon_processor(frame):
    # 1. K-Means Color Quantization (Simplifying the colors)
    # We flatten the image into a list of pixels for the algorithm
    pixel_data = frame.reshape((-1, 3))
    pixel_data = np.float32(pixel_data)
    
    # Define criteria and number of colors (K)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    num_colors = 12 
    
    ret, label, center = cv2.kmeans(pixel_data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # Convert back to 8-bit values and rebuild the image
    center = np.uint8(center)
    res = center[label.flatten()]
    flat_img = res.reshape((frame.shape))

    # 2. Bilateral Filtering (Smoothing the surfaces like skin)
    smooth_img = cv2.bilateralFilter(flat_img, d=9, sigmaColor=200, sigmaSpace=200)

    # 3. Create Cartoon Outlines
    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.medianBlur(img_gray, 5)
    # Finding edges using adaptive threshold
    cartoon_edges = cv2.adaptiveThreshold(img_blur, 255, 
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 9, 3)
    
    # Combine the smooth colors with the black edges
    final_output = cv2.bitwise_and(smooth_img, smooth_img, mask=cartoon_edges)
    
    return final_output

WEIGHTS_PATH = r"C:\Users\wael7\Documents\CV_Project\paprika.pt"
MY_IMAGE_PATH = r"C:\Users\wael7\Documents\CV_Project\mounir.jpg"

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print("Loading the model...")
model = Generator().to(device)
model.eval()

# Load the saved weights manually
checkpoint = torch.load(WEIGHTS_PATH, map_location='cpu')
current_model_dict = model.state_dict()
new_state_dict = {}

# Match keys from the saved file to our model
for key in checkpoint.keys():
    if key in current_model_dict:
        if checkpoint[key].shape == current_model_dict[key].shape:
            new_state_dict[key] = checkpoint[key]

model.load_state_dict(new_state_dict, strict=False)
print("Model loaded successfully!")

# Read the input image
img_original = cv2.imread(MY_IMAGE_PATH)

if img_original is not None:
    print("Processing image...")
    
    # AI step: We resize to a multiple of 32 because GANs require it
    height, width = img_original.shape[:2]
    new_h = (height // 32) * 32
    new_w = (width // 32) * 32
    img_input = cv2.resize(img_original, (new_w, new_h))
    
    # Convert to Tensor for PyTorch
    img_rgb = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
    img_tensor = F.to_tensor(img_rgb).unsqueeze(0).to(device)
    img_tensor = img_tensor * 2 - 1  # Normalize to [-1, 1]
    
    # Run through the neural network
    with torch.no_grad():
        prediction = model(img_tensor)
        prediction = (prediction.squeeze(0).cpu() + 1) / 2
        
    # Apply the classical CV flat processing
    final_result = flat_toon_processor(img_original)
    
    print("Displaying results...")
    cv2.imshow("Original", img_original)
    cv2.imshow("Cartoon Version", final_result)
    cv2.imwrite("final_student_output.jpg", final_result)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Error: Could not find the image file.")