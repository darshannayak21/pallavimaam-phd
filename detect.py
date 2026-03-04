import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, precision_score, recall_score

# --- Model Definitions ---
class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.avg_pool(x)
        ca = self.fc(ca)
        x_out = x * ca
        max_out, _ = torch.max(x_out, dim=1, keepdim=True)
        avg_out = torch.mean(x_out, dim=1, keepdim=True)
        sa = torch.cat([max_out, avg_out], dim=1)
        sa = self.spatial(sa)
        final_out = x_out * sa
        return final_out

class UNetAttentionGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(UNetAttentionGenerator, self).__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True))
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True))
        self.attn = AttentionBlock(256)
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(256, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(128, out_channels, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e3_attn = self.attn(e3)
        d3 = self.dec3(e3_attn)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        out = self.dec1(d2)
        return out

def load_inpainting_model(model_path, device):
    model = UNetAttentionGenerator().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def inpaint_image(model, image_path, transform, device):
    image = Image.open(image_path).convert('RGB')
    orig_size = image.size
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    output_img = output.squeeze(0).cpu().numpy()
    output_img = (output_img * 0.5 + 0.5).transpose(1,2,0)
    output_img = (output_img * 255).astype(np.uint8)
    output_img = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
    output_img = cv2.resize(output_img, orig_size)
    return output_img

def draw_boxes(original_image_path, yolo_results):
    img = cv2.imread(original_image_path)
    for result in yolo_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = f"{result.names[cls_id]}: {conf:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    return img

if __name__ == '__main__':
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    INPAINT_MODEL_PATH = "generator.pth"
    TEST_IMG_DIR = "dataset/testing/"
    OUTPUT_DIR = "dataset/output/"
    IMAGE_SIZE = 256

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    inpainting_model = load_inpainting_model(INPAINT_MODEL_PATH, DEVICE)
    detection_model = YOLO("yolov8n.pt")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
    ])

    test_images = [f for f in os.listdir(TEST_IMG_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Found {len(test_images)} images for testing.")

    real_folder = "dataset/real/"
    eval_precisions = []
    eval_recalls = []

    for img_name in test_images:
        original_path = os.path.join(TEST_IMG_DIR, img_name)
        output_path = os.path.join(OUTPUT_DIR, img_name)

        print(f"Processing: {img_name}")
        inpainted_img = inpaint_image(inpainting_model, original_path, transform, DEVICE)
        results = detection_model(inpainted_img, classes=[0], verbose=False)
        final_img = draw_boxes(original_path, results)
        cv2.imwrite(output_path, final_img)
        print(f"Saved: {output_path}")

        # Evaluation: pixel-wise Confusion Matrix, Precision, Recall
        real_path = os.path.join(real_folder, img_name)
        if os.path.exists(real_path):
            gt_img = Image.open(real_path).convert('L').resize((IMAGE_SIZE, IMAGE_SIZE))
            out_img = Image.open(output_path).convert('L').resize((IMAGE_SIZE, IMAGE_SIZE))
            gt_arr = np.array(gt_img).flatten()
            out_arr = np.array(out_img).flatten()
            gt_bin = (gt_arr > 128).astype(int)
            out_bin = (out_arr > 128).astype(int)

            cm = confusion_matrix(gt_bin, out_bin, labels=[0,1])
            prec = precision_score(gt_bin, out_bin, zero_division=0)
            rec = recall_score(gt_bin, out_bin, zero_division=0)
            eval_precisions.append(prec)
            eval_recalls.append(rec)
            print(f"Confusion matrix for {img_name}:\n{cm}\nPrecision: {prec:.3f}\tRecall: {rec:.3f}")

    if eval_precisions:
        print(f"\nAverage Precision: {np.mean(eval_precisions):.3f}")
        print(f"Average Recall: {np.mean(eval_recalls):.3f}")
    else:
        print("No ground-truth images found for evaluation.")

    print("All done! Check your detected images in dataset/output/")
