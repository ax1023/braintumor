import matplotlib.pyplot as plt
import torch

class Plot:
    def __init__(self, model, dataset, device):
        self.model = model
        self.dataset = dataset
        self.device = device

    def plot_single_pred(self, index):
        image, mask = self.dataset[index]

        with torch.no_grad():
            pred = torch.sigmoid(self.model(image.unsqueeze(0).to(self.device)))
            pred = (pred > 0.5).float().squeeze().cpu().numpy()

        mask_np = mask.squeeze().cpu().numpy()

        plt.subplot(1, 2, 1)
        plt.imshow(mask_np, cmap="gray")
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(pred, cmap="gray")
        plt.title("Prediction")
        plt.axis("off")

        plt.show()
        

    def plot_multiple_preds(self, indices):
        self.model.eval()
        n = len(indices)
        plt.figure(figsize=(10, 5 * n))

        for i, index in enumerate(indices):
            image, mask = self.dataset[index]
            with torch.no_grad():
                pred = torch.sigmoid(self.model(image.unsqueeze(0).to(self.device)))
                pred = (pred > 0.5).float().squeeze().cpu().numpy()

            mask_np = mask.squeeze().cpu().numpy()

            plt.subplot(n, 2, 2 * i + 1)
            plt.imshow(mask_np, cmap="gray")
            plt.title(f"Ground Truth {index}")
            plt.axis("off")

            plt.subplot(n, 2, 2 * i + 2)
            plt.imshow(pred, cmap="gray")
            plt.title(f"Prediction {index}")
            plt.axis("off")

        plt.show()