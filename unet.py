from torch import nn
from torch import cat, sigmoid

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_convb1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.enc_pool1  = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_convb2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True)
        )
        
        self.enc_pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_convb3 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(48), 
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
         
        self.enc_pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_convb4 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True)
        )

        self.enc_pool4 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.enc_convb5 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True)
        )

        self.dec_up4 = nn.Upsample(scale_factor=2)

        self.dec_convb4 =nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True)
        )
         
        self.dec_up3 = nn.Upsample(scale_factor=2)

        self.dec_convb3 = nn.Sequential(
            nn.Conv2d(64 + 48, 48, kernel_size=3, padding=1, stride=1), 
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
         
        self.dec_up2 = nn.Upsample(scale_factor=2)

        self.dec_convb2 = nn.Sequential(
            nn.Conv2d(48 + 32, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=1), 
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True),
        )
         
        self.dec_up1 = nn.Upsample(scale_factor=2)

        self.dec_convb1 = nn.Sequential(
            nn.Conv2d(32 + 16, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16), 
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(16), 
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, padding=0)
        )

    def forward(self, x):
        #Encoder
        enc1 = self.enc_convb1(x)
        encp1 = self.enc_pool1(enc1)
        enc2 = self.enc_convb2(encp1)
        encp2 = self.enc_pool2(enc2)
        enc3 = self.enc_convb3(encp2)
        encp3 = self.enc_pool3(enc3)
        enc4 = self.enc_convb4(encp3)
        encp4 = self.enc_pool4(enc4)
        enc5 = self.enc_convb5(encp4)

        #Decoder
        dec4 = self.dec_up4(enc5)
        dec4 = cat((dec4, enc4), dim=1)
        dec4 = self.dec_convb4(dec4)
        dec3= self.dec_up3(dec4)
        dec3 = cat((dec3, enc3), dim=1)
        dec3 = self.dec_convb3(dec3)
        dec2 = self.dec_up2(dec3)
        dec2 = cat((dec2, enc2), dim=1)
        dec2 = self.dec_convb2(dec2)
        dec1 = self.dec_up1(dec2)
        dec1 = cat((dec1, enc1), dim=1)
        dec1 = self.dec_convb1(dec1)

        return dec1