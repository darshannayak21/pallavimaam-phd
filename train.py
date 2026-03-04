import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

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

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=6):
        super(PatchGANDiscriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.model(x)

class ImageDataset(Dataset):
    def __init__(self, root_dir, image_size=256):
        self.real_path = os.path.join(root_dir, "real")
        self.occluded_path = os.path.join(root_dir, "occluded")
        self.image_files = sorted(os.listdir(self.real_path))
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        real_path = os.path.join(self.real_path, img_name)
        occluded_path = os.path.join(self.occluded_path, img_name)
        real_img = Image.open(real_path).convert("RGB")
        occluded_img = Image.open(occluded_path).convert("RGB")
        return self.transform(occluded_img), self.transform(real_img)

if __name__ == '__main__':
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 256
    EPOCHS = 200
    BATCH_SIZE = 4
    L1_LAMBDA = 100
    LR = 2e-4

    dataset = ImageDataset(root_dir="dataset/", image_size=IMAGE_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    generator = UNetAttentionGenerator().to(DEVICE)
    discriminator = PatchGANDiscriminator().to(DEVICE)
    opt_G = torch.optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))
    bce_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    for epoch in range(EPOCHS):
        for batch in dataloader:
            occ, real = [b.to(DEVICE) for b in batch]
            # Discriminator
            opt_D.zero_grad()
            fake = generator(occ)
            real_pair = torch.cat([occ, real], 1)
            fake_pair = torch.cat([occ, fake.detach()], 1)
            d_loss = (bce_loss(discriminator(real_pair), torch.ones_like(discriminator(real_pair)))
                    + bce_loss(discriminator(fake_pair), torch.zeros_like(discriminator(fake_pair)))) / 2
            d_loss.backward()
            opt_D.step()
            # Generator
            opt_G.zero_grad()
            gen_pair = torch.cat([occ, fake], 1)
            g_gan = bce_loss(discriminator(gen_pair), torch.ones_like(discriminator(gen_pair)))
            g_l1 = l1_loss(fake, real) * L1_LAMBDA
            g_loss = g_gan + g_l1
            g_loss.backward()
            opt_G.step()
        print(f"Epoch {epoch+1}/{EPOCHS} | D: {d_loss.item():.4f} | G: {g_loss.item():.4f}")
        torch.save(generator.state_dict(), "generator.pth")
    print("Training complete! Saved model as generator.pth.")
